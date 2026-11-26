"""会话与稿件管理。

业务流程：
- 上传灰度 PNG 后创建会话，生成第 0 稿（无强制色，从头抖动）。
- 制版员可在预览上框选区域设置强制黑/白或清除强制色，产生“候选新稿”：
  系统用滚动缓存续算，结果与从头重算逐像素一致（引擎测试保证）。
- 可按行号标记一段“已打样条带” [top, bottom)。对候选稿逐条带比对：
  * 条带内有网点变色 → 标出每个受影响条带的首个变色点，拒绝换稿，
    当前稿及其强制色保留；
  * 所有已打样条带内均无变色 → 候选稿继续算到图底后才接受换稿，
    保证正式稿与从头扩散逐像素一致。
- 换稿检查只算到最靠下已打样条带的末行；整图差异预览（相对该次改稿前
  的成稿、标出全部变色网点）只在制版员点开“被拒候选稿”时于后台生成，
  改稿请求不等待预览；过期预览（新改稿已产生结果）一律丢弃。
- 每个稿件独立持有一份 ⌈H/32⌉+2 行的误差缓存。
"""

from __future__ import annotations

import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from . import dither as D

MAX_SIDE = 2048

# 后台预览每算这么多行检查一次是否已过期、并释放一次锁；
# 分段调用 dither_range 不影响续算一致性。
PREVIEW_STEP_ROWS = 32

# 每段预览后主动睡眠的秒数：dither 热循环是纯 Python，长时间占住 GIL 会让
# 交互式改稿慢一个数量级。短暂让出 CPU 后，改稿请求即使与预览并发也能接近
# 全速完成（代价只是预览本身稍慢，符合“后续改稿无需等预览”的要求）。
PREVIEW_YIELD_SECONDS = 0.001

# 单段目标像素数：宽图按此缩短步长，使每段占用 GIL 的时间大致恒定
# （约 4~8 ms），交互式请求最多等这么一小段就能拿到解释器。
PREVIEW_STEP_PIXELS = 4 * 1024


def preview_step_rows(width: int) -> int:
    """预览单段行数：约 ``PREVIEW_STEP_PIXELS`` 像素，至少 1 行、至多 32 行。"""

    return max(1, min(PREVIEW_STEP_ROWS, PREVIEW_STEP_PIXELS // max(1, width)))


# 预览线程每算完一段调用一次；生产环境为 None，测试可注入以观测/放慢。
_preview_step_hook: Callable[["Session", "PendingCandidate"], None] | None = None


class ValidationError(ValueError):
    pass


@dataclass
class Strip:
    """已打样条带（行区间 [top, bottom)，1 基行号在 API 层转换）。"""

    top: int
    bottom: int
    label: str = ""


@dataclass
class Revision:
    revision_id: str
    force: np.ndarray                 # 0 无 / 1 强制黑 / 2 强制白
    out: np.ndarray                   # 二值结果 0/255
    err: D.RollingErrorBuffer
    note: str = ""
    # 本稿相对上一稿的元信息（接受换稿时填写）
    resume_start: int | None = None
    changed_rows: list[int] = field(default_factory=list)


@dataclass
class PendingCandidate:
    """最近一次被拒绝的候选稿（不纳入正式稿件链）。

    ``base_revision`` 指向改稿前的成稿：整图差异预览始终与它比较，
    因此后续改稿即使被接受，也不会改变本次拒绝的基准。
    """

    token: int
    base_revision: Revision
    new_force: np.ndarray
    changed_rows: list[int]
    resume_start: int
    checked_rows: int                 # 换稿检查实际算到的行（闭开区间端点）
    violations: list[dict]
    mode: str
    rect: list[int]
    note: str = ""
    preview_status: str = "idle"      # idle / queued / running / ready / error
    preview_out: np.ndarray | None = None
    preview_error: str | None = None
    preview_thread: threading.Thread | None = None


@dataclass
class Session:
    session_id: str
    gray: np.ndarray                  # 8 位灰度原图
    revisions: list[Revision]
    strips: list[Strip]
    lock: threading.Lock
    pending: PendingCandidate | None = None
    _pending_token: int = 0


# 进程内会话表（演示规模足够；键为 session_id）
_SESSIONS: dict[str, Session] = {}
_GUARD = threading.Lock()


def create_session(gray: np.ndarray) -> Session:
    if gray.ndim != 2:
        raise ValidationError("只接受单通道 8 位灰度 PNG")
    if gray.dtype != np.uint8:
        raise ValidationError("只接受 8 位灰度 PNG")
    h, w = gray.shape
    if not (1 <= h <= MAX_SIDE and 1 <= w <= MAX_SIDE):
        raise ValidationError(f"宽高须在 1..{MAX_SIDE} 像素之间，实际 {w}x{h}")
    sid = uuid.uuid4().hex
    out, err = D.dither_full(gray, None)
    rev = Revision(
        revision_id=uuid.uuid4().hex,
        force=np.zeros((h, w), dtype=np.uint8),
        out=out,
        err=err,
        note="第0稿（无强制色，从头抖动）",
    )
    sess = Session(
        session_id=sid,
        gray=gray,
        revisions=[rev],
        strips=[],
        lock=threading.Lock(),
    )
    with _GUARD:
        _SESSIONS[sid] = sess
    return sess


def get_session(sid: str) -> Session:
    with _GUARD:
        sess = _SESSIONS.get(sid)
    if sess is None:
        raise ValidationError("会话不存在或已过期")
    return sess


def current_revision(sess: Session) -> Revision:
    return sess.revisions[-1]


def check_stop_row(sess: Session, height: int) -> int:
    """换稿检查的停算行：最靠下已打样条带的末行（闭开端点）。

    没有条带时返回图高——既然没有需要保护的已打样区域，直接算完整。
    """

    return D.check_row_for_strips(
        [(s.top, s.bottom) for s in sess.strips], height
    )


def apply_force_rect(
    force: np.ndarray, x0: int, y0: int, x1: int, y1: int, mode: str
) -> tuple[np.ndarray, set[int]]:
    """在框选矩形上应用强制色，返回 (新 force 数组, 真实改动行集合)。

    mode: "black" 强制黑 / "white" 强制白 / "clear" 清除强制色。
    只统计值真正发生变化的像素所在行。
    """

    h, w = force.shape
    xa, xb = sorted((max(0, x0), min(w, x1)))
    ya, yb = sorted((max(0, y0), min(h, y1)))
    if xa >= xb or ya >= yb:
        raise ValidationError("框选区域为空或越界")
    code = {"black": 1, "white": 2, "clear": 0}.get(mode)
    if code is None:
        raise ValidationError("mode 必须是 black / white / clear")
    new_force = force.copy()
    region = new_force[ya:yb, xa:xb]
    diff_mask = region != code
    changed_rows = set()
    if diff_mask.any():
        local_rows = np.nonzero(diff_mask)[0]
        changed_rows = {int(ya + r) for r in np.unique(local_rows)}
        region[diff_mask] = code
    return new_force, changed_rows


def evaluate_candidate(
    sess: Session, x0: int, y0: int, x1: int, y1: int, mode: str
) -> dict:
    """应用框选强制色并续算，按已打样条带决定接受/拒绝。

    拒绝时误差扩散只算到最靠下已打样条带的末行（早停），逐条带报出
    首个变色点；接受时把候选稿继续算到图底后才换稿。

    返回结构：
    {
      accepted: bool,
      resume_start: int,
      checked_rows: int,          # 换稿检查实际算到的行（闭开端点）
      computed_rows: int,         # 候选稿最终算到的行（接受时=图高）
      changed_rows: [...],
      violations: [{top,bottom,label,first_point:[r,c]}, ...],
      candidate_revision_id: str (仅 accepted 时有意义),
      buffer_stats: {...},
    }
    """

    with sess.lock:
        rev = current_revision(sess)
        new_force, changed_rows = apply_force_rect(
            rev.force, x0, y0, x1, y1, mode
        )
        result: dict = {
            "accepted": False,
            "changed_rows": sorted(changed_rows),
            "violations": [],
        }
        if not changed_rows:
            result["note"] = "框选内强制色无实际变化，未产生新稿"
            return result

        height = sess.gray.shape[0]
        start = D.resume_checkpoint(changed_rows)
        stop_row = check_stop_row(sess, height)
        computed = D.computed_end(height, start, stop_row)

        # 在当前稿缓存的深拷贝上续算：原缓存保持不动，
        # 接受则新稿持有工作缓存、旧稿保留自己的缓存；拒绝则直接丢弃拷贝。
        working_err = _clone_buffer(rev.err)
        candidate_out = rev.out.copy()
        D.dither_resume(
            sess.gray, new_force, changed_rows, working_err, candidate_out,
            stop_row=stop_row,
        )

        # 逐已打样条带检查；只扫描实际算到的行
        violations = []
        for strip in sess.strips:
            pt = D.strip_first_change(
                rev.out, candidate_out, strip.top, strip.bottom, computed
            )
            if pt is not None:
                violations.append(
                    {
                        "top": strip.top,
                        "bottom": strip.bottom,
                        "label": strip.label,
                        "first_point": [pt[0], pt[1]],
                    }
                )

        result.update(
            resume_start=start,
            checked_rows=computed,
            computed_rows=computed,
            buffer_stats=working_err.stats().__dict__,
        )

        if violations:
            # 拒绝：旧稿（含其缓存与强制色）从未被修改，原样保留。
            # 候选稿的整图结果不在这里算——只登记预览请求的基准信息。
            sess._pending_token += 1
            sess.pending = PendingCandidate(
                token=sess._pending_token,
                base_revision=rev,
                new_force=new_force,
                changed_rows=sorted(changed_rows),
                resume_start=start,
                checked_rows=computed,
                violations=violations,
                mode=mode,
                rect=[x0, y0, x1, y1],
            )
            result["violations"] = violations
            return result

        # 所有条带均无变色：候选稿必须算完整才换稿。
        if computed < height:
            D.dither_continue(
                sess.gray, new_force, working_err, candidate_out, computed
            )

        new_rev = Revision(
            revision_id=uuid.uuid4().hex,
            force=new_force,
            out=candidate_out,
            err=working_err,
            note=f"强制色 {mode} 区域 ({x0},{y0})-({x1},{y1})",
            resume_start=start,
            changed_rows=sorted(changed_rows),
        )
        sess.revisions.append(new_rev)
        sess.pending = None
        result.update(
            accepted=True,
            computed_rows=height,
            buffer_stats=working_err.stats().__dict__,
            candidate_revision_id=new_rev.revision_id,
        )
        return result


def _clone_buffer(buf: D.RollingErrorBuffer) -> D.RollingErrorBuffer:
    clone = D.RollingErrorBuffer(buf.width, buf.height)
    clone._buf = buf._buf.copy()
    clone._ws = dict(buf._ws)
    clone._ws_order = list(buf._ws_order)
    return clone


# ------------------------------------------------------------ 被拒候选稿预览
def request_pending_preview(sess: Session) -> PendingCandidate | None:
    """按需启动被拒候选稿的整图差异预览（幂等，后台线程）。"""

    with sess.lock:
        p = sess.pending
        if p is None:
            return None
        if p.preview_status in ("queued", "running", "ready"):
            return p
        p.preview_status = "queued"
        p.preview_error = None
        thread = threading.Thread(
            target=_run_pending_preview,
            args=(sess, p, p.token),
            name=f"pending-preview-{sess.session_id[:8]}-{p.token}",
            daemon=True,
        )
        p.preview_thread = thread
        thread.start()
        return p


def _run_pending_preview(
    sess: Session, pending: PendingCandidate, token: int
) -> None:
    """后台算完整图：以改稿前成稿为基准，从续算检查点算到图底。

    计算过程不持有 ``sess.lock``（仅分段取锁检查是否过期），因此后续
    改稿请求无需等待本预览算完。任何时点发现 ``sess.pending`` 已不是
    本次候选（新改稿被拒或已被接受），立即放弃，结果绝不覆盖新结果。
    """

    def stale() -> bool:
        return sess.pending is not pending or pending.token != token

    with sess.lock:
        if stale():
            return
        pending.preview_status = "running"
        base_out = pending.base_revision.out
        base_err = _clone_buffer(pending.base_revision.err)
        gray = sess.gray
        force = pending.new_force
        start = pending.resume_start
        height = gray.shape[0]

    out = base_out.copy()
    try:
        # 候选稿由同一 base 缓存从检查点续算而来；这里独立重算到图底。
        base_err.clear_all_after(keep_row=start)
        row = start
        step = preview_step_rows(gray.shape[1])
        while row < height:
            if stale():
                return
            end = min(height, row + step)
            D.dither_range(gray, force, base_err, row, end, out)
            row = end
            # 主动让出 GIL（sleep 释放解释器锁），避免拖慢交互式改稿
            time.sleep(PREVIEW_YIELD_SECONDS)
            hook = _preview_step_hook
            if hook is not None:
                hook(sess, pending)
    except Exception as exc:  # noqa: BLE001 - 预览失败不影响正式稿
        with sess.lock:
            if not stale():
                pending.preview_status = "error"
                pending.preview_error = str(exc)
        return

    with sess.lock:
        if stale():
            return
        pending.preview_out = out
        pending.preview_status = "ready"


def pending_preview_payload(sess: Session) -> dict | None:
    """预览状态（供前端轮询）；不含整图数组。"""

    with sess.lock:
        p = sess.pending
        if p is None:
            return None
        return {
            "token": p.token,
            "status": p.preview_status,
            "error": p.preview_error,
            "checked_rows": p.checked_rows,
        }


def pending_preview_image(
    sess: Session,
) -> tuple[int, np.ndarray, np.ndarray, list] | None:
    """预览就绪时返回 (预览令牌, 改稿前成稿, 候选整图, 首个变色点列表)。

    未就绪返回 None。比较基准固定为 ``pending.base_revision.out``——即该次
    改稿前的成稿，与当前稿是否已因后续改稿而变化无关。
    """

    with sess.lock:
        p = sess.pending
        if p is None or p.preview_status != "ready" or p.preview_out is None:
            return None
        base = p.base_revision.out
        points = [tuple(v["first_point"]) for v in p.violations]
        return p.token, base, p.preview_out, points


# ------------------------------------------------------------------- 条带管理
def add_strip(sess: Session, top: int, bottom: int, label: str = "") -> Strip:
    """登记已打样条带，行号为 0 基闭开区间（API 层负责 1 基转换）。"""

    h = sess.gray.shape[0]
    if not (0 <= top < bottom <= h):
        raise ValidationError(f"条带行号非法：top={top}, bottom={bottom}, 图高={h}")
    with sess.lock:
        strip = Strip(top=top, bottom=bottom, label=label or f"条带{len(sess.strips) + 1}")
        sess.strips.append(strip)
        return strip


def remove_strip(sess: Session, index: int) -> None:
    with sess.lock:
        if not (0 <= index < len(sess.strips)):
            raise ValidationError("条带序号不存在")
        sess.strips.pop(index)


def force_summary(force: np.ndarray) -> dict:
    black = int(np.count_nonzero(force == 1))
    white = int(np.count_nonzero(force == 2))
    return {"black": black, "white": white, "total": black + white}
