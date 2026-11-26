"""API 端到端测试：通过 Flask test client 走完整业务流程。

运行：python -I tests/test_api.py
"""

from __future__ import annotations

import io
import os
import sys
import time

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.server import app  # noqa: E402
from app import session as S  # noqa: E402
from app import dither as D  # noqa: E402
from tests.test_engine import reference_dither  # noqa: E402

client = app.test_client()
PASS = 0
FAIL = 0


def check(name: str, cond: bool) -> None:
    global PASS, FAIL
    if cond:
        PASS += 1
        print(f"  [PASS] {name}")
    else:
        FAIL += 1
        print(f"  [FAIL] {name}")
        raise AssertionError(name)


def png_upload_bytes(arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr, mode="L").save(buf, format="PNG")
    return buf.getvalue()


def test_upload_validation() -> None:
    print("test_upload_validation")
    # 非 PNG
    r = client.post("/api/upload", data={"image": (io.BytesIO(b"not png"), "x.txt")},
                    content_type="multipart/form-data")
    check("非 PNG 被拒（400）", r.status_code == 400)

    # RGB 图被拒
    rgb = np.zeros((8, 8, 3), dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(rgb, mode="RGB").save(buf, format="PNG")
    r = client.post("/api/upload", data={"image": (io.BytesIO(buf.getvalue()), "rgb.png")},
                    content_type="multipart/form-data")
    check("RGB PNG 被拒", r.status_code == 400 and "灰度" in r.get_json()["error"])

    # 超限尺寸被拒
    big = np.zeros((2049, 8), dtype=np.uint8)
    r = client.post("/api/upload",
                    data={"image": (io.BytesIO(png_upload_bytes(big)), "big.png")},
                    content_type="multipart/form-data")
    check("超 2048 尺寸被拒", r.status_code == 400 and "2048" in r.get_json()["error"])

    # 合法灰度上传
    g = np.full((64, 64), 128, dtype=np.uint8)
    r = client.post("/api/upload",
                    data={"image": (io.BytesIO(png_upload_bytes(g)), "ok.png")},
                    content_type="multipart/form-data")
    check("合法灰度上传 200", r.status_code == 200)
    payload = r.get_json()
    check("返回会话与尺寸", payload["width"] == 64 and payload["height"] == 64)
    check("预算=ceil(64/32)+2=4 物理行",
          payload["buffer_budget"]["physical_rows"] == 4)
    check("初始只有第0稿", len(payload["revisions"]) == 1)


def test_full_workflow() -> None:
    print("test_full_workflow")
    rng = np.random.default_rng(11)
    h = w = 128
    gray = np.clip(
        rng.integers(40, 220, (h, w)) + 30 * np.sin(np.arange(w)[None, :] / 5.0),
        0, 255,
    ).astype(np.uint8)

    r = client.post("/api/upload",
                    data={"image": (io.BytesIO(png_upload_bytes(gray)), "g.png")},
                    content_type="multipart/form-data")
    sid = r.get_json()["session_id"]

    # 第 0 稿输出必须与参考实现一致
    out_resp = client.get(f"/api/session/{sid}/image/out")
    out0 = np.array(Image.open(io.BytesIO(out_resp.data)).convert("L"))
    ref0 = reference_dither(gray, None)
    check("第0稿与独立参考实现逐像素一致", np.array_equal(out0, ref0))
    check("输出仅含 0/255", set(np.unique(out0)).issubset({0, 255}))

    # 登记条带：第 1–40 行（覆盖 0 基 0..39）
    r = client.post(f"/api/session/{sid}/strips",
                    json={"top_line": 1, "bottom_line": 40, "label": "首条"})
    check("登记条带 200", r.status_code == 200 and len(r.get_json()["strips"]) == 1)

    # 找一个条带内、当前落白的像素强制落黑 → 必然在条带内产生变色 → 拒绝
    white_in_strip = np.argwhere(out0[:40] == 255)
    pr, pc = white_in_strip[len(white_in_strip) // 2]
    r = client.post(f"/api/session/{sid}/force",
                    json={"x0": int(pc), "y0": int(pr), "x1": int(pc) + 1,
                          "y1": int(pr) + 1, "mode": "black"})
    data = r.get_json()
    check("条带内改色被拒绝", r.status_code == 200 and data["result"]["accepted"] is False)
    viol = data["result"]["violations"]
    check("给出首个变色点且在条带内",
          len(viol) == 1 and viol[0]["first_point"][0] < 40)
    check("拒绝时检查只算到最靠下条带末行 40",
          data["result"]["checked_rows"] == 40)
    check("拒绝后仍只有第0稿（旧稿保留）",
          len(data["session"]["revisions"]) == 1)
    # 旧稿强制色仍为空
    check("旧稿强制色保留（仍为0个）",
          data["session"]["revisions"][0]["force"]["total"] == 0)
    # 未点开预览前不会生成整图差异图
    check("被拒候选稿预览按需生成（初始 idle）",
          data["session"]["pending"]["preview"]["status"] == "idle")
    r = client.get(f"/api/session/{sid}/pending/image")
    check("未请求预览时差异图返回 409", r.status_code == 409)
    # 点开“被拒候选稿” → 生成整图预览（轮询直到就绪）
    r = client.post(f"/api/session/{sid}/pending/preview")
    check("请求预览 200/202", r.status_code == 200)
    deadline = time.time() + 20
    status = None
    while time.time() < deadline:
        status = client.get(f"/api/session/{sid}/pending/preview").get_json()
        if status["status"] in ("ready", "error"):
            break
        time.sleep(0.02)
    check("预览最终就绪", status is not None and status["status"] == "ready")
    pr_resp = client.get(f"/api/session/{sid}/pending/image")
    check("被拒候选稿预览可下载", pr_resp.status_code == 200)
    img = np.array(Image.open(io.BytesIO(pr_resp.data)).convert("RGBA"))
    check("预览图标出全部变色网点（含绿色）",
          int(((img[:, :, 0] < 60) & (img[:, :, 1] > 180)).sum()) > 0)

    # 缓存可回退验证：再做一次安全区改色，续算结果仍须等于从头重算
    # 安全区：第 90 行附近（条带之外），且挑一个实际翻转的像素
    # 先模拟候选 force 计算从头结果以挑选安全点
    test_force = np.zeros((h, w), np.uint8)
    # 选第 95 行第一个白点强制黑
    row_white = np.nonzero(out0[95] == 255)[0]
    pc2 = int(row_white[0])
    test_force[95, pc2] = 1
    expect = reference_dither(gray, test_force)
    # 确认该改动不波及条带 [0,40)
    check("安全区改动不影响已打样条带",
          np.array_equal(expect[:40], out0[:40]))

    r = client.post(f"/api/session/{sid}/force",
                    json={"x0": pc2, "y0": 95, "x1": pc2 + 1, "y1": 96,
                          "mode": "black"})
    data = r.get_json()
    check("安全区改色被接受", data["result"]["accepted"] is True)
    check("接受后产生第1稿", len(data["session"]["revisions"]) == 2)
    check("续算起点为检查点 floor32(95)=64", data["result"]["resume_start"] == 64)
    check("回退距离 95-64=31 ≤ 31", 95 - data["result"]["resume_start"] <= 31)

    out_resp = client.get(f"/api/session/{sid}/image/out")
    out1 = np.array(Image.open(io.BytesIO(out_resp.data)).convert("L"))
    check("接受稿与从头重算逐像素一致", np.array_equal(out1, expect))

    # 强制白与清除模式
    r = client.post(f"/api/session/{sid}/force",
                    json={"x0": 100, "y0": 100, "x1": 104, "y1": 104,
                          "mode": "white"})
    check("强制白请求 200", r.status_code == 200)
    r = client.post(f"/api/session/{sid}/force",
                    json={"x0": 100, "y0": 100, "x1": 104, "y1": 104,
                          "mode": "clear"})
    check("清除强制色请求 200", r.status_code == 200)

    # 多轮续算后仍与从头一致
    sess = S.get_session(sid)
    latest = S.current_revision(sess)
    full_again, _ = __import__("app.dither", fromlist=["dither_full"]).dither_full(
        gray, latest.force
    )
    check("多轮改稿后当前稿仍等于同 force 从头重算",
          np.array_equal(full_again, latest.out))

    # 下载
    dl = client.get(f"/api/session/{sid}/download")
    check("下载 PNG 200 且为合法灰度图",
          dl.status_code == 200 and
          Image.open(io.BytesIO(dl.data)).mode == "L")

    # 删除条带
    r = client.delete(f"/api/session/{sid}/strips/0")
    check("删除条带 200", r.status_code == 200 and r.get_json()["strips"] == [])


def test_multi_strip_and_preview_rules() -> None:
    """多条带首个变色点、按需预览、迟到预览不覆盖新结果。"""

    print("test_multi_strip_and_preview_rules")
    h = w = 128
    gray = np.full((h, w), 128, dtype=np.uint8)
    r = client.post("/api/upload",
                    data={"image": (io.BytesIO(png_upload_bytes(gray)), "g.png")},
                    content_type="multipart/form-data")
    sid = r.get_json()["session_id"]

    # 两条已打样条带：第 1–32 行、第 65–96 行
    client.post(f"/api/session/{sid}/strips",
                json={"top_line": 1, "bottom_line": 32, "label": "上段"})
    client.post(f"/api/session/{sid}/strips",
                json={"top_line": 65, "bottom_line": 96, "label": "下段"})

    # 在条带内部（第 70 行）强制黑：误差向下扩散，下段必然变色，上段不受影响
    r = client.post(f"/api/session/{sid}/force",
                    json={"x0": 10, "y0": 70, "x1": 11, "y1": 71, "mode": "black"})
    data = r.get_json()
    check("条带内改色被拒绝", data["result"]["accepted"] is False)
    check("检查只算到最靠下条带末行 96", data["result"]["checked_rows"] == 96)
    violations = data["result"]["violations"]
    check("只报告受影响的条带（下段）", len(violations) == 1)
    check("受影响条带为下段", violations[0]["label"] == "下段")
    check("首个变色点落在下段内",
          65 <= violations[0]["first_point"][0] < 96)
    check("拒绝后旧稿保留（仅第0稿）", len(data["session"]["revisions"]) == 1)
    check("预览尚未生成（idle）",
          data["session"]["pending"]["preview"]["status"] == "idle")
    pending_a = S.get_session(sid).pending
    token_a = pending_a.token

    # 后续改稿（条带之外、且起算点在条带之下）→ 接受，清除旧 pending
    r = client.post(f"/api/session/{sid}/force",
                    json={"x0": 5, "y0": 120, "x1": 6, "y1": 121, "mode": "black"})
    data2 = r.get_json()
    check("后一次改稿被接受", data2["result"]["accepted"] is True)
    check("接受时候选稿算完整（computed_rows=图高）",
          data2["result"]["computed_rows"] == h)
    check("后续改稿后旧 pending 被清除", data2["session"]["pending"] is None)
    current_after = S.current_revision(S.get_session(sid))
    expect, _ = D.dither_full(gray, current_after.force)
    check("接受稿与从头扩散逐像素一致", np.array_equal(expect, current_after.out))

    # 迟到的预览任务此时才跑完：不得把旧候选写回，也不得改变当前稿
    S._run_pending_preview(S.get_session(sid), pending_a, token_a)
    check("迟到的预览被丢弃（pending 仍为空）", S.get_session(sid).pending is None)
    r = client.get(f"/api/session/{sid}/pending/image")
    check("迟到的预览不提供图片（404）", r.status_code == 404)
    check("迟到的预览未改动当前稿",
          S.current_revision(S.get_session(sid)) is current_after)

    # 再制造一次被拒候选，验证预览基准是“该次改稿前”的成稿
    r = client.post(f"/api/session/{sid}/force",
                    json={"x0": 10, "y0": 74, "x1": 11, "y1": 75, "mode": "black"})
    check("条带内改色再次被拒绝", r.get_json()["result"]["accepted"] is False)
    sess = S.get_session(sid)
    base_before = S.current_revision(sess).out.copy()
    pending_b = sess.pending
    check("记录第二次被拒候选", pending_b is not None)
    S.request_pending_preview(sess)
    pending_b.preview_thread.join(timeout=30)
    ready = S.pending_preview_image(sess)
    check("预览可用", ready is not None)
    if ready is not None:
        token, preview_base, candidate, points = ready
        check("预览令牌与候选一致", token == pending_b.token)
        check("预览基准=该次改稿前成稿", np.array_equal(preview_base, base_before))
        check("预览候选与从头扩散一致",
              np.array_equal(candidate, D.dither_full(gray, pending_b.new_force)[0]))
        check("预览标出全部变色网点（不只条带内）",
              int((preview_base != candidate).sum()) > 0)
        check("首个变色点数量=受影响条带数", len(points) == len(pending_b.violations))
        r = client.get(f"/api/session/{sid}/pending/image?token={token}")
        check("带正确令牌可取预览图", r.status_code == 200)
        r = client.get(f"/api/session/{sid}/pending/image?token={token - 1}")
        check("带过期令牌被拒（409）", r.status_code == 409)

    # 后续改稿被拒绝时产生新候选：新候选的预览不得被旧预览顶替
    token_b = pending_b.token
    r = client.post(f"/api/session/{sid}/force",
                    json={"x0": 12, "y0": 80, "x1": 13, "y1": 81, "mode": "black"})
    check("新候选改色被拒绝", r.get_json()["result"]["accepted"] is False)
    pending_c = S.get_session(sid).pending
    check("pending 已替换为新候选", pending_c is not None and pending_c.token != token_b)
    S._run_pending_preview(S.get_session(sid), pending_b, token_b)
    check("旧候选的迟到预览未覆盖新候选",
          S.get_session(sid).pending is pending_c)
    check("新候选预览状态未被旧预览改写",
          pending_c.preview_status == "idle")


def test_each_affected_strip_reports_first_point() -> None:
    """误差向下扩散波及两段条带时，每段都报出各自的首个变色点。"""

    print("test_each_affected_strip_reports_first_point")
    h = w = 128
    gray = np.full((h, w), 128, dtype=np.uint8)
    r = client.post("/api/upload",
                    data={"image": (io.BytesIO(png_upload_bytes(gray)), "g.png")},
                    content_type="multipart/form-data")
    sid = r.get_json()["session_id"]
    client.post(f"/api/session/{sid}/strips",
                json={"top_line": 1, "bottom_line": 32, "label": "上段"})
    client.post(f"/api/session/{sid}/strips",
                json={"top_line": 65, "bottom_line": 96, "label": "下段"})

    # 第 5 行强制白会把误差一路向下传，两段条带都会变色
    r = client.post(f"/api/session/{sid}/force",
                    json={"x0": 10, "y0": 5, "x1": 11, "y1": 6, "mode": "white"})
    res = r.get_json()["result"]
    check("两段条带均被报告",
          res["accepted"] is False and len(res["violations"]) == 2)
    by_label = {v["label"]: v for v in res["violations"]}
    check("上段首个变色点在上段内",
          0 <= by_label["上段"]["first_point"][0] < 32)
    check("下段首个变色点在下段内",
          64 <= by_label["下段"]["first_point"][0] < 96)
    check("检查只算到最靠下条带末行 96", res["checked_rows"] == 96)

    # 首个变色点确为该段行优先扫描的第一个变色像素
    sess = S.get_session(sid)
    base = S.current_revision(sess).out
    cand = D.dither_full(gray, sess.pending.new_force)[0]
    for v in res["violations"]:
        top, bottom = v["top"], v["bottom"]
        r0, c0 = v["first_point"]
        expect = None
        for rr in range(top, bottom):
            cols = np.nonzero(base[rr] != cand[rr])[0]
            if cols.size:
                expect = (rr, int(cols[0]))
                break
        check(f"{v['label']} 首个变色点=行优先第一个差异像素",
              expect == (r0, c0))
        check(f"{v['label']} 首个变色点位于该条带内", top <= r0 < bottom)


def test_preview_does_not_block_edits() -> None:
    """生成整图预览时，后续改稿请求无需等预览算完。"""

    print("test_preview_does_not_block_edits")
    h, w = 1024, 1024
    rng = np.random.default_rng(5)
    gray = np.clip(
        rng.integers(40, 220, (h, w)) + 30 * np.sin(np.arange(w)[None, :] / 5.0),
        0, 255,
    ).astype(np.uint8)
    r = client.post("/api/upload",
                    data={"image": (io.BytesIO(png_upload_bytes(gray)), "big.png")},
                    content_type="multipart/form-data")
    sid = r.get_json()["session_id"]
    client.post(f"/api/session/{sid}/strips",
                json={"top_line": 1, "bottom_line": 64, "label": "首条"})

    # 条带内改色 → 拒绝，得到 pending
    r = client.post(f"/api/session/{sid}/force",
                    json={"x0": 100, "y0": 30, "x1": 101, "y1": 31, "mode": "black"})
    check("大图条带内改色被拒绝", r.get_json()["result"]["accepted"] is False)
    check("大图拒绝只算到第 64 行", r.get_json()["result"]["checked_rows"] == 64)

    sess = S.get_session(sid)
    # 让预览每段停一下，确保它不会瞬间跑完
    S._preview_step_hook = lambda _sess, _p: time.sleep(0.05)
    try:
        S.request_pending_preview(sess)
        pending = sess.pending
        check("预览进入运行状态",
              pending.preview_status in ("queued", "running"))
        steps = len(range(pending.resume_start, h, S.preview_step_rows(w)))
        # 立即发起后续改稿（无条带区域），测它是否要等预览
        t0 = time.perf_counter()
        r = client.post(f"/api/session/{sid}/force",
                        json={"x0": 900, "y0": 1000, "x1": 901, "y1": 1001,
                              "mode": "black"})
        elapsed = time.perf_counter() - t0
        dt_preview = steps * 0.05
        check("后续改稿成功返回", r.status_code == 200)
        check(f"后续改稿无需等预览算完（{elapsed:.2f}s < 预览约 {dt_preview:.1f}s）",
              elapsed < dt_preview)
        # 改稿结果到达时预览不可能已经算完（它被作废，状态不会是 ready）
        check("改稿返回时整图预览尚未完成",
              pending.preview_status != "ready")
        check("新结果已生效且旧预览不再挂起",
              S.get_session(sid).pending is None)
    finally:
        S._preview_step_hook = None
        # 预览线程会在下一段发现 pending 已变而自行退出
        if pending.preview_thread is not None:
            pending.preview_thread.join(timeout=10)


def test_sample_endpoint() -> None:
    print("test_sample_endpoint")
    r = client.post("/api/sample")
    check("样图载入 200", r.status_code == 200)
    sid = r.get_json()["session_id"]
    check("样图尺寸 256x256", r.get_json()["width"] == 256)
    img = client.get(f"/api/session/{sid}/image/gray")
    check("样图灰度可访问", img.status_code == 200)


def test_bad_session() -> None:
    print("test_bad_session")
    r = client.get("/api/session/nope/image/out")
    check("未知会话 400", r.status_code == 400)


if __name__ == "__main__":
    test_upload_validation()
    test_full_workflow()
    test_multi_strip_and_preview_rules()
    test_each_affected_strip_reports_first_point()
    test_preview_does_not_block_edits()
    test_sample_endpoint()
    test_bad_session()
    print(f"\nAPI 测试完成：{PASS} 通过，{FAIL} 失败")
    sys.exit(1 if FAIL else 0)
