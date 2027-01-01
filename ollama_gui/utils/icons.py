"""Pure Pillow supersampled vector icon engine for Ollama GUI."""

from __future__ import annotations

import math
import tkinter as tk
from typing import Callable
import weakref

import customtkinter as ctk
from PIL import Image, ImageDraw

from ollama_gui.utils import theme

_CANVAS_SIZE = 128
_MASTER_SIZE = 64
_STROKE = 11  # ~2px equivalent stroke on a 24-unit grid scaled to 128x128

_TONE_MAP: dict[str, tuple[str, str]] = {
    "default": theme.TEXT,
    "dim": theme.TEXT_DIM,
    "on_accent": ("#ffffff", "#ffffff"),
    "blue": theme.BLUE,
    "green": theme.GREEN,
    "amber": theme.AMBER,
    "red": theme.RED,
    "purple": theme.PURPLE,
}

_PIL_CACHE: dict[tuple[str, str], tuple[Image.Image, Image.Image]] = {}
_ICON_CACHE: dict[tuple[str, int, str], ctk.CTkImage] = {}
_CACHED_ROOT_REF: weakref.ReferenceType[tk.Misc] | None = None


def _sc(val: float) -> float:
    """Scale a 0..24 viewBox coordinate onto the 128x128 supersampled canvas."""
    return val * (_CANVAS_SIZE / 24.0)


def _pt(x: float, y: float) -> tuple[float, float]:
    return (_sc(x), _sc(y))


def _box(x0: float, y0: float, x1: float, y1: float) -> tuple[float, float, float, float]:
    return (_sc(x0), _sc(y0), _sc(x1), _sc(y1))


def _cap(draw: ImageDraw.ImageDraw, x: float, y: float, color: str, w: int = _STROKE) -> None:
    r = (w - 1) / 2.0
    cx, cy = _sc(x), _sc(y)
    draw.ellipse((cx - r, cy - r, cx + r, cy + r), fill=color)


def _line(
    draw: ImageDraw.ImageDraw,
    points: list[tuple[float, float]],
    color: str,
    w: int = _STROKE,
    closed: bool = False,
) -> None:
    scaled = [_pt(x, y) for x, y in points]
    if closed and len(scaled) >= 3:
        scaled = scaled + [scaled[0]]
    draw.line(scaled, fill=color, width=w, joint="curve")
    if not closed:
        _cap(draw, points[0][0], points[0][1], color, w)
        _cap(draw, points[-1][0], points[-1][1], color, w)
    else:
        for px, py in points:
            _cap(draw, px, py, color, w)


def _round_rect(
    draw: ImageDraw.ImageDraw,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    radius: float,
    color: str,
    w: int = _STROKE,
    fill: bool = False,
) -> None:
    box = _box(x0, y0, x1, y1)
    rad = _sc(radius)
    if fill:
        draw.rounded_rectangle(box, radius=rad, fill=color)
    else:
        draw.rounded_rectangle(box, radius=rad, outline=color, width=w)


def _circle(
    draw: ImageDraw.ImageDraw,
    cx: float,
    cy: float,
    r: float,
    color: str,
    w: int = _STROKE,
    fill: bool = False,
) -> None:
    box = _box(cx - r, cy - r, cx + r, cy + r)
    if fill:
        draw.ellipse(box, fill=color)
    else:
        draw.ellipse(box, outline=color, width=w)


def _draw_dashboard(d: ImageDraw.ImageDraw, c: str) -> None:
    _round_rect(d, 3, 3, 10, 11, 1.5, c)
    _round_rect(d, 14, 3, 21, 8, 1.5, c)
    _round_rect(d, 14, 11, 21, 21, 1.5, c)
    _round_rect(d, 3, 14, 10, 21, 1.5, c)


def _draw_models(d: ImageDraw.ImageDraw, c: str) -> None:
    # Isometric cube
    _line(d, [(12, 2.5), (20.5, 7), (20.5, 17), (12, 21.5), (3.5, 17), (3.5, 7)], c, closed=True)
    _line(d, [(3.5, 7), (12, 11.5), (20.5, 7)], c)
    _line(d, [(12, 11.5), (12, 21.5)], c)


def _draw_running(d: ImageDraw.ImageDraw, c: str) -> None:
    # Activity pulse line
    _line(d, [(2.5, 12), (6.5, 12), (9.5, 4.5), (14.5, 19.5), (17.5, 12), (21.5, 12)], c)


def _draw_chat(d: ImageDraw.ImageDraw, c: str) -> None:
    _line(
        d,
        [(4, 4.5), (20, 4.5), (20, 16.5), (9, 16.5), (4.5, 20.5), (4.5, 16.5), (4, 16.5)],
        c,
        closed=True,
    )
    _line(d, [(8, 9.5), (16, 9.5)], c)
    _line(d, [(8, 13), (13.5, 13)], c)


def _draw_brainstorm(d: ImageDraw.ImageDraw, c: str) -> None:
    # Lightbulb / spark
    _circle(d, 12, 9.5, 5.2, c)
    _line(d, [(9.5, 14.2), (9.5, 17.5), (14.5, 17.5), (14.5, 14.2)], c)
    _line(d, [(10, 20.5), (14, 20.5)], c)
    _line(d, [(12, 1.5), (12, 2.5)], c)
    _line(d, [(4, 9.5), (5, 9.5)], c)
    _line(d, [(19, 9.5), (20, 9.5)], c)


def _draw_mcp(d: ImageDraw.ImageDraw, c: str) -> None:
    # Plug / connector nodes
    _line(d, [(9, 3), (9, 7.5)], c)
    _line(d, [(15, 3), (15, 7.5)], c)
    _round_rect(d, 6.5, 7.5, 17.5, 14.5, 2.5, c)
    _line(d, [(12, 14.5), (12, 21)], c)


def _draw_automations(d: ImageDraw.ImageDraw, c: str) -> None:
    # Lightning bolt
    _line(d, [(13.5, 2.5), (5, 13.5), (11.5, 13.5), (10.5, 21.5), (19, 10.5), (12.5, 10.5)], c, closed=True)


def _draw_benchmark(d: ImageDraw.ImageDraw, c: str) -> None:
    # Bar chart
    _line(d, [(3, 20.5), (21, 20.5)], c)
    _round_rect(d, 5, 12, 8.5, 20.5, 1, c)
    _round_rect(d, 10.25, 5, 13.75, 20.5, 1, c)
    _round_rect(d, 15.5, 9, 19, 20.5, 1, c)


def _draw_remote(d: ImageDraw.ImageDraw, c: str) -> None:
    # Globe / network
    _circle(d, 12, 12, 9, c)
    _line(d, [(3.5, 12), (20.5, 12)], c)
    d.arc(_box(7.5, 3, 16.5, 21), start=90, end=270, fill=c, width=_STROKE)
    d.arc(_box(7.5, 3, 16.5, 21), start=270, end=90, fill=c, width=_STROKE)


def _draw_settings(d: ImageDraw.ImageDraw, c: str) -> None:
    # Sliders (3 horizontal tracks with knobs)
    for y, kx in ((6, 8.5), (12, 15.5), (18, 10)):
        _line(d, [(3.5, y), (kx - 2.2, y)], c)
        _line(d, [(kx + 2.2, y), (20.5, y)], c)
        _circle(d, kx, y, 2.2, c)


def _draw_panel_left(d: ImageDraw.ImageDraw, c: str) -> None:
    _round_rect(d, 3, 4, 21, 20, 2, c)
    _line(d, [(9, 4), (9, 20)], c)


def _draw_panel_right(d: ImageDraw.ImageDraw, c: str) -> None:
    _round_rect(d, 3, 4, 21, 20, 2, c)
    _line(d, [(15, 4), (15, 20)], c)


def _draw_folder(d: ImageDraw.ImageDraw, c: str) -> None:
    _line(d, [(3, 5.5), (9.5, 5.5), (11.5, 8), (21, 8), (21, 19), (3, 19)], c, closed=True)


def _draw_folder_open(d: ImageDraw.ImageDraw, c: str) -> None:
    _line(d, [(3, 19), (3, 5.5), (9.5, 5.5), (11.5, 8), (19.5, 8), (19.5, 11)], c)
    _line(d, [(3, 19), (6, 11.5), (21.5, 11.5), (18.5, 19)], c, closed=True)


def _draw_file(d: ImageDraw.ImageDraw, c: str) -> None:
    _line(d, [(6, 3), (14.5, 3), (18.5, 7), (18.5, 21), (6, 21)], c, closed=True)
    _line(d, [(14, 3), (14, 7.5), (18.5, 7.5)], c)


def _draw_image(d: ImageDraw.ImageDraw, c: str) -> None:
    _round_rect(d, 3.5, 4, 20.5, 20, 2, c)
    _circle(d, 8.5, 9, 1.5, c, fill=True)
    _line(d, [(4.5, 18.5), (10, 13), (13.5, 16.5), (16, 14), (20, 18.5)], c)


def _draw_pin(d: ImageDraw.ImageDraw, c: str) -> None:
    _line(d, [(8, 4.5), (16, 4.5)], c)
    _line(d, [(9.5, 4.5), (8.5, 11), (6, 13.5), (18, 13.5), (15.5, 11), (14.5, 4.5)], c)
    _line(d, [(12, 13.5), (12, 21)], c)


def _draw_pin_filled(d: ImageDraw.ImageDraw, c: str) -> None:
    _line(d, [(8, 4.5), (16, 4.5)], c)
    draw_pts = [_pt(x, y) for x, y in [(9.5, 4.5), (14.5, 4.5), (15.5, 11), (18, 13.5), (6, 13.5), (8.5, 11)]]
    d.polygon(draw_pts, fill=c, outline=c)
    _line(d, [(12, 13.5), (12, 21)], c)


def _draw_eye(d: ImageDraw.ImageDraw, c: str) -> None:
    d.arc(_box(2.5, 5.5, 21.5, 18.5), start=200, end=340, fill=c, width=_STROKE)
    d.arc(_box(2.5, 5.5, 21.5, 18.5), start=20, end=160, fill=c, width=_STROKE)
    _circle(d, 12, 12, 2.8, c)


def _draw_search(d: ImageDraw.ImageDraw, c: str) -> None:
    _circle(d, 10.5, 10.5, 6.5, c)
    _line(d, [(15.2, 15.2), (20.5, 20.5)], c)


def _draw_plus(d: ImageDraw.ImageDraw, c: str) -> None:
    _line(d, [(12, 4.5), (12, 19.5)], c)
    _line(d, [(4.5, 12), (19.5, 12)], c)


def _draw_refresh(d: ImageDraw.ImageDraw, c: str) -> None:
    d.arc(_box(4, 4, 20, 20), start=35, end=325, fill=c, width=_STROKE)
    _line(d, [(15.5, 4.5), (19.5, 5), (19, 9)], c)


def _draw_close(d: ImageDraw.ImageDraw, c: str) -> None:
    _line(d, [(5.5, 5.5), (18.5, 18.5)], c)
    _line(d, [(18.5, 5.5), (5.5, 18.5)], c)


def _draw_chevron_up(d: ImageDraw.ImageDraw, c: str) -> None:
    _line(d, [(5.5, 15), (12, 8.5), (18.5, 15)], c)


def _draw_chevron_down(d: ImageDraw.ImageDraw, c: str) -> None:
    _line(d, [(5.5, 9), (12, 15.5), (18.5, 9)], c)


def _draw_chevron_left(d: ImageDraw.ImageDraw, c: str) -> None:
    _line(d, [(15, 5.5), (8.5, 12), (15, 18.5)], c)


def _draw_chevron_right(d: ImageDraw.ImageDraw, c: str) -> None:
    _line(d, [(9, 5.5), (15.5, 12), (9, 18.5)], c)


def _draw_play(d: ImageDraw.ImageDraw, c: str) -> None:
    pts = [_pt(7, 4.5), _pt(19.5, 12), _pt(7, 19.5)]
    d.polygon(pts, fill=c)


def _draw_stop(d: ImageDraw.ImageDraw, c: str) -> None:
    _round_rect(d, 5.5, 5.5, 18.5, 18.5, 2, c, fill=True)


def _draw_send(d: ImageDraw.ImageDraw, c: str) -> None:
    _line(d, [(20.5, 3.5), (10.5, 13.5)], c)
    _line(d, [(20.5, 3.5), (14, 20.5), (10.5, 13.5), (3.5, 10)], c, closed=True)


def _draw_mic(d: ImageDraw.ImageDraw, c: str) -> None:
    _round_rect(d, 9, 3, 15, 13.5, 3, c)
    d.arc(_box(6, 7.5, 18, 17), start=0, end=180, fill=c, width=_STROKE)
    _line(d, [(12, 17), (12, 21)], c)
    _line(d, [(8.5, 21), (15.5, 21)], c)


def _draw_mic_off(d: ImageDraw.ImageDraw, c: str) -> None:
    _draw_mic(d, c)
    _line(d, [(4, 4), (20, 20)], c)


def _draw_phone(d: ImageDraw.ImageDraw, c: str) -> None:
    _line(
        d,
        [(5.5, 4), (9.5, 4), (11, 8.5), (8.5, 10.5), (13.5, 15.5), (15.5, 13), (20, 14.5), (20, 18.5), (17.5, 20.5), (11, 18), (6, 13), (3.5, 6.5)],
        c,
        closed=True,
    )


def _draw_camera(d: ImageDraw.ImageDraw, c: str) -> None:
    _line(d, [(3.5, 7.5), (7.5, 7.5), (9.5, 5), (14.5, 5), (16.5, 7.5), (20.5, 7.5), (20.5, 19), (3.5, 19)], c, closed=True)
    _circle(d, 12, 13, 3.2, c)


def _draw_paperclip(d: ImageDraw.ImageDraw, c: str) -> None:
    _line(
        d,
        [(18.5, 11), (11, 18.5), (7, 19), (4.5, 16.5), (5, 12.5), (13.5, 4), (16.5, 4), (18, 5.5), (18, 8.5), (10.5, 16), (8.5, 16), (8, 14.5), (14.5, 8)],
        c,
    )


def _draw_copy(d: ImageDraw.ImageDraw, c: str) -> None:
    _round_rect(d, 8.5, 8.5, 19.5, 19.5, 2, c)
    _line(d, [(5, 15.5), (4.5, 15.5), (4.5, 5.5), (14.5, 5.5), (14.5, 6)], c)


def _draw_check(d: ImageDraw.ImageDraw, c: str) -> None:
    _line(d, [(4.5, 12.5), (9.5, 17.5), (19.5, 6.5)], c)


def _draw_edit(d: ImageDraw.ImageDraw, c: str) -> None:
    _line(d, [(4, 20), (5, 15.5), (16.5, 4), (20, 7.5), (8.5, 19)], c, closed=True)
    _line(d, [(14, 6.5), (17.5, 10)], c)


def _draw_trash(d: ImageDraw.ImageDraw, c: str) -> None:
    _line(d, [(4, 6.5), (20, 6.5)], c)
    _line(d, [(9, 6.5), (9, 4), (15, 4), (15, 6.5)], c)
    _line(d, [(6, 6.5), (7, 20), (17, 20), (18, 6.5)], c)
    _line(d, [(10, 10.5), (10, 16.5)], c)
    _line(d, [(14, 10.5), (14, 16.5)], c)


def _draw_undo(d: ImageDraw.ImageDraw, c: str) -> None:
    _line(d, [(9, 6.5), (4.5, 11), (9, 15.5)], c)
    d.arc(_box(5, 11, 19.5, 20.5), start=180, end=360, fill=c, width=_STROKE)
    _line(d, [(4.5, 11), (14, 11)], c)


def _draw_compress(d: ImageDraw.ImageDraw, c: str) -> None:
    # Two inward-pointing arrows
    _line(d, [(4, 4), (10, 10)], c)
    _line(d, [(6, 10), (10, 10), (10, 6)], c)
    _line(d, [(20, 20), (14, 14)], c)
    _line(d, [(18, 14), (14, 14), (14, 18)], c)


def _draw_download(d: ImageDraw.ImageDraw, c: str) -> None:
    _line(d, [(12, 3.5), (12, 15.5)], c)
    _line(d, [(7.5, 11.5), (12, 16), (16.5, 11.5)], c)
    _line(d, [(4.5, 17.5), (4.5, 20), (19.5, 20), (19.5, 17.5)], c)


def _draw_variant(d: ImageDraw.ImageDraw, c: str) -> None:
    # Branching fork icon
    _circle(d, 6.5, 5.5, 2.2, c)
    _circle(d, 17.5, 5.5, 2.2, c)
    _circle(d, 6.5, 18.5, 2.2, c)
    _line(d, [(6.5, 7.7), (6.5, 16.3)], c)
    _line(d, [(17.5, 7.7), (17.5, 11.5), (6.5, 13.5)], c)


def _star_points(cx: float = 12.0, cy: float = 12.0, r_out: float = 9.0, r_in: float = 4.0) -> list[tuple[float, float]]:
    pts: list[tuple[float, float]] = []
    for i in range(10):
        ang = math.radians(-90 + i * 36)
        r = r_out if i % 2 == 0 else r_in
        pts.append((cx + r * math.cos(ang), cy + r * math.sin(ang)))
    return pts


def _draw_star(d: ImageDraw.ImageDraw, c: str) -> None:
    _line(d, _star_points(), c, closed=True)


def _draw_star_filled(d: ImageDraw.ImageDraw, c: str) -> None:
    pts = [_pt(x, y) for x, y in _star_points()]
    d.polygon(pts, fill=c, outline=c)


def _draw_shield(d: ImageDraw.ImageDraw, c: str) -> None:
    _line(d, [(12, 3), (19.5, 6), (19.5, 12.5), (12, 21), (4.5, 12.5), (4.5, 6)], c, closed=True)
    _line(d, [(9, 12), (11.2, 14.2), (15.5, 9.8)], c)


def _draw_lock(d: ImageDraw.ImageDraw, c: str) -> None:
    _round_rect(d, 5, 11, 19, 20.5, 2, c)
    d.arc(_box(8, 4, 16, 14), start=180, end=360, fill=c, width=_STROKE)
    _line(d, [(8, 9), (8, 11)], c)
    _line(d, [(16, 9), (16, 11)], c)


def _draw_code(d: ImageDraw.ImageDraw, c: str) -> None:
    _line(d, [(8, 7.5), (3.5, 12), (8, 16.5)], c)
    _line(d, [(16, 7.5), (20.5, 12), (16, 16.5)], c)
    _line(d, [(13.5, 5.5), (10.5, 18.5)], c)


def _draw_speaker(d: ImageDraw.ImageDraw, c: str) -> None:
    _line(d, [(3.5, 9.5), (7.5, 9.5), (12.5, 5), (12.5, 19), (7.5, 14.5), (3.5, 14.5)], c, closed=True)
    d.arc(_box(13, 8, 17.5, 16), start=300, end=60, fill=c, width=_STROKE)
    d.arc(_box(15, 5.5, 21, 18.5), start=305, end=55, fill=c, width=_STROKE)


_DRAWERS: dict[str, Callable[[ImageDraw.ImageDraw, str], None]] = {
    "dashboard": _draw_dashboard,
    "models": _draw_models,
    "running": _draw_running,
    "chat": _draw_chat,
    "brainstorm": _draw_brainstorm,
    "mcp": _draw_mcp,
    "automations": _draw_automations,
    "benchmark": _draw_benchmark,
    "remote": _draw_remote,
    "settings": _draw_settings,
    "panel_left": _draw_panel_left,
    "panel_right": _draw_panel_right,
    "folder": _draw_folder,
    "folder_open": _draw_folder_open,
    "file": _draw_file,
    "image": _draw_image,
    "pin": _draw_pin,
    "pin_filled": _draw_pin_filled,
    "eye": _draw_eye,
    "search": _draw_search,
    "plus": _draw_plus,
    "refresh": _draw_refresh,
    "close": _draw_close,
    "chevron_up": _draw_chevron_up,
    "chevron_down": _draw_chevron_down,
    "chevron_left": _draw_chevron_left,
    "chevron_right": _draw_chevron_right,
    "play": _draw_play,
    "stop": _draw_stop,
    "send": _draw_send,
    "mic": _draw_mic,
    "mic_off": _draw_mic_off,
    "phone": _draw_phone,
    "camera": _draw_camera,
    "paperclip": _draw_paperclip,
    "copy": _draw_copy,
    "check": _draw_check,
    "edit": _draw_edit,
    "trash": _draw_trash,
    "undo": _draw_undo,
    "compress": _draw_compress,
    "download": _draw_download,
    "variant": _draw_variant,
    "star": _draw_star,
    "star_filled": _draw_star_filled,
    "shield": _draw_shield,
    "lock": _draw_lock,
    "code": _draw_code,
    "speaker": _draw_speaker,
}

ICON_NAMES: tuple[str, ...] = tuple(_DRAWERS.keys())


def _render_master(drawer: Callable[[ImageDraw.ImageDraw, str], None], color: str) -> Image.Image:
    canvas = Image.new("RGBA", (_CANVAS_SIZE, _CANVAS_SIZE), (0, 0, 0, 0))
    draw = ImageDraw.Draw(canvas)
    drawer(draw, color)
    return canvas.resize((_MASTER_SIZE, _MASTER_SIZE), Image.Resampling.LANCZOS)


def _sync_cache_root() -> None:
    """Drop cached ``CTkImage`` objects when the active Tk root interpreter changes."""
    global _CACHED_ROOT_REF
    root = getattr(tk, "_default_root", None)
    cached_root = _CACHED_ROOT_REF() if _CACHED_ROOT_REF is not None else None
    if root is not cached_root:
        _ICON_CACHE.clear()
        if root is not None:
            try:
                _CACHED_ROOT_REF = weakref.ref(root)
            except TypeError:
                _CACHED_ROOT_REF = None
        else:
            _CACHED_ROOT_REF = None


def get_icon(name: str, size: int = 16, tone: str = "default") -> ctk.CTkImage:
    """Return a cached light/dark ``CTkImage`` for *name* at *size* px and *tone*."""
    if name not in _DRAWERS:
        raise ValueError(f"Unknown icon name: {name!r}")
    if tone not in _TONE_MAP:
        raise ValueError(f"Unknown icon tone: {tone!r}")

    _sync_cache_root()
    key = (name, int(size), tone)
    cached = _ICON_CACHE.get(key)
    if cached is not None:
        return cached

    pil_key = (name, tone)
    pair = _PIL_CACHE.get(pil_key)
    if pair is None:
        light_hex, dark_hex = _TONE_MAP[tone]
        drawer = _DRAWERS[name]
        light_img = _render_master(drawer, light_hex)
        dark_img = light_img if light_hex == dark_hex else _render_master(drawer, dark_hex)
        pair = (light_img, dark_img)
        _PIL_CACHE[pil_key] = pair
    light_img, dark_img = pair

    icon = ctk.CTkImage(light_image=light_img, dark_image=dark_img, size=(int(size), int(size)))
    _ICON_CACHE[key] = icon
    return icon


def clear_cache() -> None:
    """Clear the cached ``CTkImage`` instances."""
    global _CACHED_ROOT_REF
    _ICON_CACHE.clear()
    _CACHED_ROOT_REF = None
