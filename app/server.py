"""Flask 网页服务：上传、预览、框选强制色、条带管理、换稿与下载。"""

from __future__ import annotations

import io
import os

from flask import Flask, jsonify, request, send_file, send_from_directory, abort
from PIL import Image

from . import dither as D
from . import imaging as IM
from . import session as S

MAX_SIDE = S.MAX_SIDE
SAMPLE_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), "sample", "sample.png")

app = Flask(__name__, static_folder="static", template_folder="templates")
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024  # 16 MB 上传上限


def _send_png(data: bytes, **kwargs):
    return send_file(io.BytesIO(data), mimetype="image/png", **kwargs)


def _load_gray_png(stream):
    try:
        return IM.load_gray_png(stream, MAX_SIDE)
    except ValueError as exc:
        raise S.ValidationError(str(exc)) from exc


# ---------------------------------------------------------------- 页面
@app.get("/")
def index():
    return send_from_directory(app.template_folder, "index.html")


@app.get("/healthz")
def healthz():
    return {"ok": True}


# ---------------------------------------------------------------- 上传/样图
@app.post("/api/upload")
def upload():
    file = request.files.get("image")
    if file is None:
        raise S.ValidationError("缺少 image 字段")
    gray = _load_gray_png(file.stream)
    sess = S.create_session(gray)
    return jsonify(_session_payload(sess))


@app.post("/api/sample")
def load_sample():
    if not os.path.exists(SAMPLE_PATH):
        abort(404, "样图不存在")
    with open(SAMPLE_PATH, "rb") as f:
        gray = _load_gray_png(f)
    sess = S.create_session(gray)
    return jsonify(_session_payload(sess))


# ---------------------------------------------------------------- 会话信息
def _session_payload(sess: S.Session) -> dict:
    with sess.lock:
        h, w = sess.gray.shape
        rev = S.current_revision(sess)
        pending = _pending_payload(sess)
        return {
            "session_id": sess.session_id,
            "width": w,
            "height": h,
            "buffer_budget": {
                "checkpoint_rows": D.cache_slots(h),
                "workspace_rows": 2,
                "physical_rows": D.cache_slots(h) + 2,
                "block": D.BLOCK,
                "max_rollback": D.ROLLBACK,
            },
            "strips": [
                {"index": i, "top": s.top, "bottom": s.bottom,
                 "top_line": s.top + 1, "bottom_line": s.bottom, "label": s.label}
                for i, s in enumerate(sess.strips)
            ],
            "revisions": [
                {
                    "revision_id": r.revision_id,
                    "note": r.note,
                    "force": S.force_summary(r.force),
                    "resume_start": r.resume_start,
                    "changed_rows": r.changed_rows,
                    "buffer_stats": r.err.stats().__dict__,
                }
                for r in sess.revisions
            ],
            "current_revision_id": rev.revision_id,
            "pending": pending,
        }


def _pending_payload(sess: S.Session) -> dict | None:
    p = sess.pending
    if p is None:
        return None
    return {
        "token": p.token,
        "violations": p.violations,
        "resume_start": p.resume_start,
        "checked_rows": p.checked_rows,
        "changed_rows": p.changed_rows,
        "mode": p.mode,
        "rect": p.rect,
        "note": p.note,
        "preview": {
            "status": p.preview_status,
            "error": p.preview_error,
        },
    }


@app.get("/api/session/<sid>")
def session_info(sid: str):
    sess = S.get_session(sid)
    return jsonify(_session_payload(sess))


# ---------------------------------------------------------------- 图片
@app.get("/api/session/<sid>/image/gray")
def image_gray(sid: str):
    sess = S.get_session(sid)
    with sess.lock:
        data = IM.encode_png(Image.fromarray(sess.gray, mode="L"))
    return _send_png(data)


@app.get("/api/session/<sid>/image/out")
def image_out(sid: str):
    sess = S.get_session(sid)
    with sess.lock:
        data = IM.binary_png(S.current_revision(sess).out)
    return _send_png(data)


@app.get("/api/session/<sid>/image/force")
def image_force(sid: str):
    sess = S.get_session(sid)
    with sess.lock:
        rev = S.current_revision(sess)
        data = IM.force_overlay_png(rev.force, rev.out)
    return _send_png(data)


# ------------------------------------------- 被拒候选稿：按需整图差异预览
@app.post("/api/session/<sid>/pending/preview")
def start_pending_preview(sid: str):
    """点开“被拒候选稿”时调用：按需启动后台整图预览（幂等）。"""

    sess = S.get_session(sid)
    p = S.request_pending_preview(sess)
    if p is None:
        return jsonify({"error": "没有待处理的候选稿"}), 404
    return jsonify({"token": p.token, "status": p.preview_status})


@app.get("/api/session/<sid>/pending/preview")
def pending_preview_status(sid: str):
    sess = S.get_session(sid)
    payload = S.pending_preview_payload(sess)
    if payload is None:
        return jsonify({"error": "没有待处理的候选稿"}), 404
    return jsonify(payload)


@app.get("/api/session/<sid>/pending/image")
def pending_image(sid: str):
    """被拒绝候选稿的整图差异叠加（绿=全部变色点，橙十字=条带首个变色点）。

    预览尚未生成时返回 409，提示先调用 ``POST .../pending/preview``。
    比较基准固定为该次改稿前的成稿，因此后续改稿不会改变本图。

    可带 ``?token=<预览令牌>``：若客户端拿的是旧候选的令牌（期间已有新结果），
    返回 409 而不是把新候选的图误当成旧候选。前端另用 epoch 二次校验。
    """

    sess = S.get_session(sid)
    ready = S.pending_preview_image(sess)
    if ready is None:
        status = S.pending_preview_payload(sess)
        if status is None:
            abort(404, "没有待处理的候选稿")
        return jsonify({"error": "预览尚未生成", "status": status["status"]}), 409
    token, base, candidate, points = ready
    requested = request.args.get("token", type=int)
    if requested is not None and requested != token:
        return jsonify({"error": "预览已过期（已有新的候选稿）"}), 409
    data = IM.diff_overlay_png(base, candidate, points)
    return _send_png(data)


@app.get("/api/session/<sid>/download")
def download(sid: str):
    sess = S.get_session(sid)
    with sess.lock:
        rev = S.current_revision(sess)
        data = IM.binary_png(rev.out)
        name = f"halftone_{sid[:8]}_{rev.revision_id[:8]}.png"
    return _send_png(data, as_attachment=True, download_name=name)


# ---------------------------------------------------------------- 强制色/条带
@app.post("/api/session/<sid>/force")
def apply_force(sid: str):
    sess = S.get_session(sid)
    data = request.get_json(force=True)
    try:
        x0 = int(data["x0"]); y0 = int(data["y0"])
        x1 = int(data["x1"]); y1 = int(data["y1"])
        mode = str(data["mode"])
    except (KeyError, TypeError, ValueError) as exc:
        raise S.ValidationError(f"参数缺失或非法：{exc}") from exc
    result = S.evaluate_candidate(sess, x0, y0, x1, y1, mode)
    return jsonify({"result": result, "session": _session_payload(sess)})


@app.post("/api/session/<sid>/strips")
def add_strip(sid: str):
    sess = S.get_session(sid)
    data = request.get_json(force=True)
    try:
        # 网页使用 1 基行号：[top_line, bottom_line]
        top_line = int(data["top_line"])
        bottom_line = int(data["bottom_line"])
        label = str(data.get("label", ""))
    except (KeyError, TypeError, ValueError) as exc:
        raise S.ValidationError(f"参数缺失或非法：{exc}") from exc
    S.add_strip(sess, top_line - 1, bottom_line, label)
    return jsonify(_session_payload(sess))


@app.delete("/api/session/<sid>/strips/<int:index>")
def delete_strip(sid: str, index: int):
    sess = S.get_session(sid)
    S.remove_strip(sess, index)
    return jsonify(_session_payload(sess))


# ---------------------------------------------------------------- 错误处理
@app.errorhandler(S.ValidationError)
def _on_validation_error(err):
    return jsonify({"error": str(err)}), 400


@app.errorhandler(404)
def _on_404(err):
    return jsonify({"error": getattr(err, "description", "not found")}), 404


if __name__ == "__main__":
    app.run(
        host="0.0.0.0",
        port=int(os.environ.get("PORT", "8000")),
        threaded=True,  # 后台预览不阻塞改稿请求
    )
