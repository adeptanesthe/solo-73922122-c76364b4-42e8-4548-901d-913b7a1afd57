"""PNG 编解码与叠加图渲染。

拆成独立模块，供 Web 层（上传/下载）与预览后台任务（整图差异叠加）
共用，避免 ``server`` 与 ``session`` 相互导入。
"""

from __future__ import annotations

import io

import numpy as np
from PIL import Image

# 叠加图配色（与前端图例一致）
CHANGED_RGBA = (0, 220, 90, 200)     # 候选稿相对旧稿的变色网点（绿）
FIRST_POINT_RGBA = (255, 170, 0, 255)  # 条带内首个变色点（橙十字）
FORCE_BLACK_RGBA = (64, 128, 255, 220)  # 强制黑（蓝）
FORCE_WHITE_RGBA = (255, 80, 80, 220)   # 强制白（红）


def encode_png(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=False)
    return buf.getvalue()


def binary_png(arr: np.ndarray) -> bytes:
    """把 0/255 的二值数组编码成 8 位灰度 PNG。"""

    return encode_png(Image.fromarray(arr, mode="L"))


def force_overlay_png(force: np.ndarray, base: np.ndarray) -> bytes:
    """强制色叠加图：强制黑=蓝，强制白=红，半透明覆盖在二值稿上。"""

    rgba = np.zeros((force.shape[0], force.shape[1], 4), dtype=np.uint8)
    rgba[:, :, :3] = np.repeat(base[:, :, None], 3, axis=2)
    rgba[:, :, 3] = 255
    rgba[force == 1] = FORCE_BLACK_RGBA
    rgba[force == 2] = FORCE_WHITE_RGBA
    return encode_png(Image.fromarray(rgba, mode="RGBA"))


def diff_overlay_png(
    base_old: np.ndarray,
    base_new: np.ndarray,
    points: list[tuple[int, int]],
) -> bytes:
    """候选稿叠加图：全部变色网点用绿色标出，指定点再用橙色十字标记。"""

    rgba = np.zeros((base_new.shape[0], base_new.shape[1], 4), dtype=np.uint8)
    rgba[:, :, :3] = np.repeat(base_new[:, :, None], 3, axis=2)
    rgba[:, :, 3] = 255
    changed = base_old != base_new
    rgba[changed] = CHANGED_RGBA
    height, width = rgba.shape[:2]
    for r, c in points:
        for dr in range(-3, 4):
            rr = r + dr
            if 0 <= rr < height:
                rgba[rr, c] = FIRST_POINT_RGBA
        for dc in range(-3, 4):
            cc = c + dc
            if 0 <= cc < width:
                rgba[r, cc] = FIRST_POINT_RGBA
    return encode_png(Image.fromarray(rgba, mode="RGBA"))


def load_gray_png(stream, max_side: int) -> np.ndarray:
    """读取并校验收上传的 8 位灰度 PNG。"""

    try:
        img = Image.open(stream)
        img.load()
    except Exception as exc:  # noqa: BLE001
        raise ValueError(f"无法解析 PNG：{exc}") from exc
    if img.format != "PNG":
        raise ValueError("只接受 PNG 文件")
    if img.mode != "L":
        raise ValueError(
            f"只接受 8 位灰度 PNG（PIL mode=L），当前 mode={img.mode}，"
            "请先转换为灰度再上传"
        )
    w, h = img.size
    if w > max_side or h > max_side:
        raise ValueError(f"宽高各至多 {max_side} 像素，当前 {w}x{h}")
    return np.array(img, dtype=np.uint8)
