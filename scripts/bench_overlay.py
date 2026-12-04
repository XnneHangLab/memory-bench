"""Catime-inspired pure-Python transparent desktop companion overlay for long benchmark runs.

Features (Windows Win32 UpdateLayeredWindow + Pillow per-pixel RGBA rendering):
  - Always-on-top over normal windows & borderless-fullscreen apps/games without stealing focus
  - 5 Switchable Styles: cat, hourglass, capsule, text, ring (+ optional custom --gif/--webp)
  - 3 Layouts: standard, compact, badge (auto-expands on hover when unlocked)
  - 5 Color Themes: cream_cheese, matcha, sakura, cyber_dark, minimal_light
  - Rich Interactions: Left-drag positioning, Mouse-wheel scaling (0.6x-2.5x), Right-click menu,
    System tray icon, Click-Through Lock toggle (menu / tray / Alt+Shift+B hotkey), JSON config persistence
  - Watchdog: Detects completion/failure + parent PID liveness so crashes never leave zombie progress bars

Usage:
  uv run python scripts/bench_overlay.py --demo
  uv run python scripts/bench_overlay.py --watch ~/.cache/memory_bench/progress.json
  uv run python scripts/bench_overlay.py --preview-grid overlay_preview.png
"""

from __future__ import annotations

import argparse
import ctypes
import ctypes.wintypes as wintypes
import json
import math
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont, ImageSequence

try:
    from eval_progress import DEFAULT_PROGRESS_FILE, format_duration_short, read_progress_snapshot
except ImportError:  # pragma: no cover
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from eval_progress import DEFAULT_PROGRESS_FILE, format_duration_short, read_progress_snapshot

DEFAULT_CONFIG_PATH = Path.home() / ".config" / "memory_bench" / "overlay.json"

STYLES = ("cat", "hourglass", "capsule", "text", "ring")
STYLE_LABELS = {
    "cat": "猫猫伴侣 (Cat)",
    "hourglass": "流沙沙漏 (Hourglass)",
    "capsule": "灵动进度条 (Capsule)",
    "text": "极简悬浮字 (Text)",
    "ring": "发光圆环 (Ring)",
}

LAYOUTS = ("standard", "compact", "badge")
LAYOUT_LABELS = {
    "standard": "标准全信息 (Standard)",
    "compact": "超窄胶囊 (Compact)",
    "badge": "迷你角标 (Badge)",
}

THEMES: dict[str, dict[str, Any]] = {
    "cream_cheese": {
        "label": "奶油奶酪 (Cream Cheese)",
        "bg": (255, 249, 238, 232),
        "border": (232, 206, 170, 225),
        "text": (78, 52, 34, 255),
        "muted": (146, 114, 88, 235),
        "track": (239, 224, 202, 210),
        "accent": (244, 152, 66, 255),
        "accent_alt": (255, 198, 108, 255),
        "cat_coat": (248, 179, 98, 255),
        "cat_belly": (255, 245, 230, 255),
        "cat_ear": (252, 146, 148, 230),
        "done": (72, 176, 108, 255),
        "error": (222, 82, 76, 255),
        "float_text": (255, 245, 224, 255),
        "halo": (36, 20, 10, 235),
    },
    "matcha": {
        "label": "抹茶苏打 (Matcha Soda)",
        "bg": (238, 249, 240, 228),
        "border": (167, 216, 180, 225),
        "text": (32, 68, 46, 255),
        "muted": (86, 128, 98, 235),
        "track": (210, 235, 216, 210),
        "accent": (74, 182, 114, 255),
        "accent_alt": (142, 224, 156, 255),
        "cat_coat": (246, 248, 242, 255),
        "cat_belly": (255, 255, 252, 255),
        "cat_ear": (152, 214, 166, 235),
        "done": (46, 168, 96, 255),
        "error": (216, 78, 72, 255),
        "float_text": (224, 255, 234, 255),
        "halo": (14, 34, 22, 235),
    },
    "sakura": {
        "label": "樱花莓果 (Sakura Berry)",
        "bg": (255, 241, 246, 230),
        "border": (242, 186, 206, 225),
        "text": (92, 38, 60, 255),
        "muted": (158, 96, 120, 235),
        "track": (246, 216, 228, 210),
        "accent": (240, 108, 154, 255),
        "accent_alt": (255, 174, 202, 255),
        "cat_coat": (255, 222, 234, 255),
        "cat_belly": (255, 248, 251, 255),
        "cat_ear": (245, 134, 170, 235),
        "done": (76, 184, 128, 255),
        "error": (224, 72, 86, 255),
        "float_text": (255, 226, 240, 255),
        "halo": (48, 16, 30, 235),
    },
    "cyber_dark": {
        "label": "暗夜赛博 (Cyber Dark)",
        "bg": (18, 22, 34, 218),
        "border": (78, 196, 255, 190),
        "text": (238, 246, 255, 255),
        "muted": (152, 178, 208, 235),
        "track": (40, 50, 74, 220),
        "accent": (56, 214, 255, 255),
        "accent_alt": (164, 118, 255, 255),
        "cat_coat": (58, 68, 98, 255),
        "cat_belly": (214, 232, 252, 255),
        "cat_ear": (96, 222, 255, 230),
        "done": (64, 232, 152, 255),
        "error": (255, 88, 106, 255),
        "float_text": (238, 246, 255, 255),
        "halo": (8, 10, 18, 235),
    },
    "minimal_light": {
        "label": "极简雪白 (Minimal Light)",
        "bg": (250, 252, 255, 228),
        "border": (208, 218, 232, 225),
        "text": (28, 36, 48, 255),
        "muted": (106, 120, 140, 235),
        "track": (224, 232, 244, 215),
        "accent": (64, 144, 255, 255),
        "accent_alt": (128, 186, 255, 255),
        "cat_coat": (242, 245, 250, 255),
        "cat_belly": (255, 255, 255, 255),
        "cat_ear": (132, 184, 255, 225),
        "done": (44, 178, 114, 255),
        "error": (228, 74, 80, 255),
        "float_text": (252, 254, 255, 255),
        "halo": (16, 22, 34, 235),
    },
}


@dataclass
class OverlayConfig:
    style: str = "cat"
    layout: str = "standard"
    theme: str = "cyber_dark"
    scale: float = 1.0
    opacity: float = 0.96
    click_through: bool = False
    sound_on_done: bool = True
    x: int | None = None
    y: int | None = None

    @classmethod
    def load(cls, path: Path = DEFAULT_CONFIG_PATH) -> OverlayConfig:
        cfg = cls()
        if path.is_file():
            try:
                raw = json.loads(path.read_text(encoding="utf-8"))
                if raw.get("style") in STYLES:
                    cfg.style = raw["style"]
                if raw.get("layout") in LAYOUTS:
                    cfg.layout = raw["layout"]
                if raw.get("theme") in THEMES:
                    cfg.theme = raw["theme"]
                if isinstance(raw.get("scale"), (int, float)):
                    cfg.scale = max(0.6, min(2.5, float(raw["scale"])))
                if isinstance(raw.get("opacity"), (int, float)):
                    cfg.opacity = max(0.35, min(1.0, float(raw["opacity"])))
                if isinstance(raw.get("click_through"), bool):
                    cfg.click_through = raw["click_through"]
                if isinstance(raw.get("sound_on_done"), bool):
                    cfg.sound_on_done = raw["sound_on_done"]
                if isinstance(raw.get("x"), int):
                    cfg.x = raw["x"]
                if isinstance(raw.get("y"), int):
                    cfg.y = raw["y"]
            except (OSError, json.JSONDecodeError):
                pass
        return cfg

    def save(self, path: Path = DEFAULT_CONFIG_PATH) -> None:
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            data = {
                "style": self.style,
                "layout": self.layout,
                "theme": self.theme,
                "scale": round(self.scale, 2),
                "opacity": round(self.opacity, 2),
                "click_through": self.click_through,
                "sound_on_done": self.sound_on_done,
                "x": self.x,
                "y": self.y,
            }
            path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        except OSError:
            pass


_FONT_CACHE: dict[tuple[int, bool], ImageFont.FreeTypeFont | ImageFont.ImageFont] = {}


def _load_font(size_px: int, *, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    key = (max(8, int(size_px)), bold)
    if key in _FONT_CACHE:
        return _FONT_CACHE[key]
    candidates = (
        [
            r"C:\Windows\Fonts\msyhbd.ttc",
            r"C:\Windows\Fonts\seguisb.ttf",
            r"C:\Windows\Fonts\msyh.ttc",
            r"C:\Windows\Fonts\arialbd.ttf",
        ]
        if bold
        else [
            r"C:\Windows\Fonts\msyh.ttc",
            r"C:\Windows\Fonts\segoeui.ttf",
            r"C:\Windows\Fonts\arial.ttf",
        ]
    )
    if os.name != "nt":
        candidates = [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        ]
    for fp in candidates:
        if Path(fp).is_file():
            try:
                f = ImageFont.truetype(fp, key[0])
                _FONT_CACHE[key] = f
                return f
            except OSError:
                continue
    f = ImageFont.load_default()
    _FONT_CACHE[key] = f
    return f


def _lerp_color(c1: tuple[int, int, int, int], c2: tuple[int, int, int, int], t: float) -> tuple[int, int, int, int]:
    t = max(0.0, min(1.0, t))
    return (
        int(c1[0] + (c2[0] - c1[0]) * t),
        int(c1[1] + (c2[1] - c1[1]) * t),
        int(c1[2] + (c2[2] - c1[2]) * t),
        int(c1[3] + (c2[3] - c1[3]) * t),
    )


def _truncate_to_width(
    draw: ImageDraw.ImageDraw,
    text: str,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    max_width: float,
) -> str:
    if max_width <= 8:
        return ""
    if draw.textlength(text, font=font) <= max_width:
        return text
    ell = "…"
    lo, hi = 0, len(text)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if draw.textlength(text[:mid] + ell, font=font) <= max_width:
            lo = mid
        else:
            hi = mid - 1
    return (text[:lo] + ell) if lo > 0 else ""


def _with_alpha(c: tuple[int, int, int, int], a: int) -> tuple[int, int, int, int]:
    return (c[0], c[1], c[2], max(0, min(255, int(a))))


def _load_gif_frames(gif_path: Path | None) -> list[tuple[Image.Image, float]]:
    if gif_path is None or not gif_path.is_file():
        return []
    frames: list[tuple[Image.Image, float]] = []
    try:
        im = Image.open(gif_path)
        for frame in ImageSequence.Iterator(im):
            dur = float(frame.info.get("duration", 90) or 90) / 1000.0
            frames.append((frame.convert("RGBA"), max(0.03, dur)))
    except Exception:
        return []
    return frames


def _pick_gif_frame(frames: list[tuple[Image.Image, float]], anim_t: float) -> Image.Image | None:
    if not frames:
        return None
    total_d = sum(d for _, d in frames) or 1.0
    pos = anim_t % total_d
    acc = 0.0
    for img, dur in frames:
        acc += dur
        if pos <= acc:
            return img
    return frames[-1][0]


def _draw_cute_cat(
    draw: ImageDraw.ImageDraw,
    cx: float,
    cy: float,
    radius: float,
    theme: dict[str, Any],
    *,
    status: str,
    anim_t: float,
    pct: float,
) -> None:
    """Draw procedural anti-aliased kawaii kitty with mood-driven eyes, ears & wagging tail."""
    coat = theme["cat_coat"]
    belly = theme["cat_belly"]
    ear_pink = theme["cat_ear"]
    ink = theme["text"]
    accent = theme["done"] if status == "done" else (theme["error"] if status in ("failed", "interrupted") else theme["accent"])

    # Gentle bounce when running; stretching lift when done
    bob = math.sin(anim_t * (7.5 if status == "running" else 2.8)) * radius * (0.09 if status == "running" else 0.04)
    cy = cy + bob

    # Wagging curved tail behind body
    wag = math.sin(anim_t * (8.0 if status == "running" else 3.2)) * radius * 0.25
    tail_pts = [
        (cx + radius * 0.55, cy + radius * 0.38),
        (cx + radius * 0.92, cy + radius * 0.15 + wag * 0.5),
        (cx + radius * 0.88, cy - radius * 0.25 + wag),
    ]
    draw.line(tail_pts, fill=coat, width=max(2, int(radius * 0.22)), joint="curve")
    draw.ellipse(
        [
            tail_pts[-1][0] - radius * 0.11,
            tail_pts[-1][1] - radius * 0.11,
            tail_pts[-1][0] + radius * 0.11,
            tail_pts[-1][1] + radius * 0.11,
        ],
        fill=accent,
    )

    # Ears
    ear_w = radius * 0.42
    ear_h = radius * 0.48
    left_ear = [(cx - radius * 0.68, cy - radius * 0.12), (cx - radius * 0.62, cy - radius * 0.96), (cx - radius * 0.14, cy - radius * 0.55)]
    right_ear = [(cx + radius * 0.68, cy - radius * 0.12), (cx + radius * 0.62, cy - radius * 0.96), (cx + radius * 0.14, cy - radius * 0.55)]
    draw.polygon(left_ear, fill=coat, outline=ink)
    draw.polygon(right_ear, fill=coat, outline=ink)
    # Inner pink ears
    draw.polygon(
        [(cx - radius * 0.58, cy - radius * 0.22), (cx - radius * 0.56, cy - radius * 0.78), (cx - radius * 0.24, cy - radius * 0.50)],
        fill=ear_pink,
    )
    draw.polygon(
        [(cx + radius * 0.58, cy - radius * 0.22), (cx + radius * 0.56, cy - radius * 0.78), (cx + radius * 0.24, cy - radius * 0.50)],
        fill=ear_pink,
    )

    # Head + chubby cheeks oval
    hx0, hy0 = cx - radius * 0.78, cy - radius * 0.62
    hx1, hy1 = cx + radius * 0.78, cy + radius * 0.68
    draw.ellipse([hx0, hy0, hx1, hy1], fill=coat, outline=ink, width=max(1, int(radius * 0.08)))
    # Cream muzzle / cheek patch
    draw.ellipse(
        [cx - radius * 0.48, cy + radius * 0.05, cx + radius * 0.48, cy + radius * 0.60],
        fill=belly,
    )

    # Forehead stripes / cute accent badge
    for dx in (-0.16, 0.0, 0.16):
        draw.line(
            [(cx + dx * radius, hy0 + radius * 0.06), (cx + dx * radius, hy0 + radius * 0.22)],
            fill=accent,
            width=max(1, int(radius * 0.08)),
        )

    # Rosy blush
    blush_r = radius * 0.13
    for side in (-1, 1):
        bx = cx + side * radius * 0.42
        by = cy + radius * 0.18
        draw.ellipse([bx - blush_r, by - blush_r * 0.65, bx + blush_r, by + blush_r * 0.65], fill=ear_pink)

    # Eyes (blink cycle every 3.4s while running; happy arcs on done; X on failed)
    ey = cy - radius * 0.04
    eye_dx = radius * 0.30
    eye_r = radius * 0.11
    blink = (anim_t % 3.4) > 3.24

    if status == "done":
        for side in (-1, 1):
            ex = cx + side * eye_dx
            draw.arc(
                [ex - eye_r * 1.2, ey - eye_r, ex + eye_r * 1.2, ey + eye_r * 1.1],
                start=190,
                end=350,
                fill=ink,
                width=max(2, int(radius * 0.09)),
            )
    elif status in ("failed", "interrupted"):
        for side in (-1, 1):
            ex = cx + side * eye_dx
            r = eye_r * 0.9
            w = max(2, int(radius * 0.08))
            draw.line([(ex - r, ey - r), (ex + r, ey + r)], fill=theme["error"], width=w)
            draw.line([(ex - r, ey + r), (ex + r, ey - r)], fill=theme["error"], width=w)
    elif blink:
        for side in (-1, 1):
            ex = cx + side * eye_dx
            draw.line([(ex - eye_r, ey), (ex + eye_r, ey)], fill=ink, width=max(2, int(radius * 0.08)))
    else:
        for side in (-1, 1):
            ex = cx + side * eye_dx
            draw.ellipse([ex - eye_r, ey - eye_r * 1.1, ex + eye_r, ey + eye_r * 1.1], fill=ink)
            # Glossy sparkle
            sr = eye_r * 0.38
            draw.ellipse([ex - eye_r * 0.45, ey - eye_r * 0.65, ex - eye_r * 0.45 + sr, ey - eye_r * 0.65 + sr], fill=(255, 255, 255, 245))

    # Tiny nose + 'w' mouth
    ny = cy + radius * 0.12
    draw.polygon([(cx - radius * 0.07, ny - radius * 0.04), (cx + radius * 0.07, ny - radius * 0.04), (cx, ny + radius * 0.05)], fill=ear_pink)
    mw = max(1, int(radius * 0.07))
    draw.arc([cx - radius * 0.16, ny, cx, ny + radius * 0.16], start=15, end=170, fill=ink, width=mw)
    draw.arc([cx, ny, cx + radius * 0.16, ny + radius * 0.16], start=10, end=165, fill=ink, width=mw)

    # Celebratory sparkles when done!
    if status == "done":
        for idx in range(3):
            ang = anim_t * 2.2 + idx * 2.1
            sx = cx + math.cos(ang) * radius * 0.98
            sy = cy - radius * 0.45 + math.sin(ang * 1.3) * radius * 0.38
            sr = radius * 0.10
            draw.line([(sx - sr, sy), (sx + sr, sy)], fill=accent, width=max(1, int(sr * 0.9)))
            draw.line([(sx, sy - sr), (sx, sy + sr)], fill=accent, width=max(1, int(sr * 0.9)))


def _draw_hourglass(
    draw: ImageDraw.ImageDraw,
    cx: float,
    cy: float,
    half_h: float,
    theme: dict[str, Any],
    *,
    status: str,
    anim_t: float,
    pct: float,
) -> None:
    """Draw cute translucent glass hourglass with live sand depletion, falling stream & done glow."""
    half_w = half_h * 0.70
    ink = theme["text"]
    sand_col = theme["done"] if status == "done" else (theme["error"] if status in ("failed", "interrupted") else theme["accent"])
    sand_top_col = _lerp_color(sand_col, theme["accent_alt"], 0.45)
    cap_col = theme["border"]

    # Outer subtle glass fill
    top_y = cy - half_h * 0.84
    bot_y = cy + half_h * 0.84
    neck_w = half_w * 0.14
    glass_poly = [
        (cx - half_w * 0.84, top_y),
        (cx + half_w * 0.84, top_y),
        (cx + neck_w, cy),
        (cx + half_w * 0.84, bot_y),
        (cx - half_w * 0.84, bot_y),
        (cx - neck_w, cy),
    ]
    draw.polygon(glass_poly, fill=_with_alpha(theme["track"], 95))

    p = 1.0 if status == "done" else max(0.0, min(1.0, pct))
    # Upper sand (shrinks cleanly toward neck)
    rem = max(0.0, 1.0 - p)
    if rem > 0.02:
        h_rem = (cy - top_y) * (rem ** 0.58)
        y_surf = cy - h_rem
        w_surf = neck_w + (half_w * 0.74 - neck_w) * (h_rem / max(1.0, (cy - top_y)))
        draw.polygon(
            [(cx - w_surf, y_surf), (cx + w_surf, y_surf), (cx + neck_w * 0.8, cy), (cx - neck_w * 0.8, cy)],
            fill=sand_top_col,
        )

    # Lower sand mound (grows from bottom up)
    if p > 0.01:
        h_fill = (bot_y - cy) * (p ** 0.62) * 0.88
        y_peak = bot_y - h_fill
        draw.polygon(
            [
                (cx - half_w * 0.76, bot_y - 1),
                (cx + half_w * 0.76, bot_y - 1),
                (cx + half_w * 0.16, y_peak + h_fill * 0.12),
                (cx, y_peak),
                (cx - half_w * 0.16, y_peak + h_fill * 0.12),
            ],
            fill=sand_col,
        )

    # Falling sand stream + animated grains while running
    if status == "running" and p < 0.995:
        stream_end = bot_y - (bot_y - cy) * (p ** 0.62) * 0.82
        draw.line([(cx, cy), (cx, stream_end)], fill=sand_top_col, width=max(1, int(half_h * 0.06)))
        for g in range(3):
            frac = ((anim_t * 1.9 + g * 0.33) % 1.0)
            gy = cy + frac * max(4.0, stream_end - cy)
            gr = max(1.0, half_h * 0.05)
            draw.ellipse([cx - gr, gy - gr, cx + gr, gy + gr], fill=sand_top_col)

    # Glass contour & caps
    draw.polygon(glass_poly, outline=ink, width=max(1, int(half_h * 0.07)))
    cap_h = max(3.0, half_h * 0.15)
    draw.rounded_rectangle(
        [cx - half_w, top_y - cap_h, cx + half_w, top_y + 1],
        radius=max(2, int(cap_h * 0.5)),
        fill=cap_col,
        outline=ink,
        width=max(1, int(half_h * 0.06)),
    )
    draw.rounded_rectangle(
        [cx - half_w, bot_y - 1, cx + half_w, bot_y + cap_h],
        radius=max(2, int(cap_h * 0.5)),
        fill=cap_col,
        outline=ink,
        width=max(1, int(half_h * 0.06)),
    )
    # Crisp glass highlight stroke
    draw.line(
        [(cx - half_w * 0.58, top_y + cap_h * 0.8), (cx - neck_w * 1.35, cy - half_h * 0.12)],
        fill=(255, 255, 255, 185),
        width=max(1, int(half_h * 0.05)),
    )


def _draw_ring_gauge(
    draw: ImageDraw.ImageDraw,
    cx: float,
    cy: float,
    radius: float,
    theme: dict[str, Any],
    *,
    status: str,
    anim_t: float,
    pct: float,
) -> None:
    """Draw circular glowing progress dial with comet tip & center %, optional mini pulse."""
    w = max(3, int(radius * 0.22))
    box = [cx - radius, cy - radius, cx + radius, cy + radius]
    draw.arc(box, start=0, end=360, fill=theme["track"], width=w)

    col = theme["done"] if status == "done" else (theme["error"] if status in ("failed", "interrupted") else theme["accent"])
    p = 1.0 if status == "done" else max(0.0, min(1.0, pct))
    span = max(8.0, 360.0 * p) if status == "running" or p > 0 else 0.0
    if span > 0:
        start_deg = -90.0 + ((anim_t * 24.0) if (status == "running" and p < 0.03) else 0.0)
        draw.arc(box, start=start_deg, end=start_deg + span, fill=col, width=w)
        if status == "running":
            tip_rad = math.radians(start_deg + span)
            tx = cx + math.cos(tip_rad) * radius
            ty = cy + math.sin(tip_rad) * radius
            dot_r = w * 0.62
            draw.ellipse([tx - dot_r, ty - dot_r, tx + dot_r, ty + dot_r], fill=theme["accent_alt"])

    pct_txt = "OK" if status == "done" else ("ERR" if status in ("failed", "interrupted") else f"{int(round(p * 100))}%")
    f = _load_font(int(radius * 0.58), bold=True)
    draw.text((cx, cy), pct_txt, font=f, fill=theme["text"], anchor="mm")


def render_overlay_frame(
    state: dict[str, Any] | None,
    config: OverlayConfig,
    *,
    anim_t: float = 0.0,
    hovered: bool = False,
    gif_frames: list[tuple[Image.Image, float]] | None = None,
) -> Image.Image:
    """Render one crisp 32-bit RGBA bitmap according to Style x Layout x Theme x Scale."""
    theme = THEMES.get(config.theme, THEMES["cyber_dark"])
    style = config.style if config.style in STYLES else "cat"
    layout = config.layout if config.layout in LAYOUTS else "standard"
    scale = max(0.6, min(2.5, float(config.scale)))
    opacity = max(0.35, min(1.0, float(config.opacity)))

    st = dict(state or {})
    status = str(st.get("status") or "waiting")
    pct = max(0.0, min(1.0, float(st.get("overall_pct") or 0.0) / 100.0))
    if status == "done":
        pct = 1.0
    adapter = str(st.get("adapter") or "bench")
    a_idx = int(st.get("adapter_idx") or 0)
    a_tot = int(st.get("adapter_total") or 0)
    stage = str(st.get("stage") or "")
    _short_stages = {
        "starting": "准备",
        "memorize": "写入",
        "whitebox": "N1审计",
        "probes": "评测",
        "neg_retrieve": "N3反问",
        "coding_balance": "Coding",
        "reporting": "出榜",
    }
    stage_label = _short_stages.get(stage) or str(st.get("stage_label") or stage or "等待任务")
    cur = int(st.get("current") or 0)
    tot = int(st.get("total") or 0)
    eta_s = st.get("eta_s")
    elapsed_s = st.get("elapsed_s")
    detail = str(st.get("detail") or "")
    summary = str(st.get("summary") or "")
    error = str(st.get("error") or "")

    # Auto-expand badge layout gently when unlocked & hovered
    effective_layout = "compact" if (layout == "badge" and hovered and not config.click_through) else layout

    # Logical dimensions at 1.0x
    if style == "text":
        if effective_layout == "badge":
            lw, lh = 148, 42
        elif effective_layout == "compact":
            lw, lh = 316, 44
        else:
            lw, lh = 368, 62
    else:
        if effective_layout == "badge":
            lw, lh = 96, 96
        elif effective_layout == "compact":
            lw, lh = 336, 64
        else:
            lw, lh = 366, 98

    w = max(48, int(round(lw * scale)))
    h = max(32, int(round(lh * scale)))
    # Render 2x supersampled and downsample with LANCZOS for ultra-clean curves & anti-aliased edges
    ss = 2
    img = Image.new("RGBA", (w * ss, h * ss), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img, "RGBA")
    sw, sh = w * ss, h * ss
    s = scale * ss

    bg_col = theme["bg"]
    border_col = (
        theme["done"]
        if status == "done"
        else (theme["error"] if status in ("failed", "interrupted") else theme["border"])
    )
    accent_col = (
        theme["done"]
        if status == "done"
        else (theme["error"] if status in ("failed", "interrupted") else theme["accent"])
    )

    # ---- TEXT-ONLY CATIME STYLE (Borderless transparent typography + halo) ----
    if style == "text":
        eta_str = format_duration_short(eta_s)
        el_str = format_duration_short(elapsed_s)
        if status == "done":
            main_line = f"DONE {el_str}" + (f" · {summary}" if summary and effective_layout == "standard" else "")
            sub_line = "点击关闭 · Memory Bench 完成"
        elif status in ("failed", "interrupted"):
            main_line = f"{status.upper()} · {adapter}"
            sub_line = error[:36] or "运行中断"
        elif status == "waiting":
            main_line = "Memory Bench · 等待开始"
            sub_line = "右键切换皮肤/款式 · 滚轮缩放"
        else:
            step_txt = f"{cur}/{tot}" if tot > 1 else ""
            pct_txt = f"{int(round(pct * 100))}%"
            if effective_layout == "badge":
                main_line = f"{pct_txt} {eta_str}"
                sub_line = ""
            else:
                main_line = f"{adapter} · {stage_label} {step_txt}".strip() + f" · {pct_txt}"
                sub_line = f"ETA {eta_str}  |  已跑 {el_str}" + (f"  ·  {detail}" if detail and effective_layout == "standard" else "")

        f_main = _load_font(int((15.5 if effective_layout != "badge" else 14.5) * s), bold=True)
        f_sub = _load_font(int(11.0 * s), bold=False)
        halo = theme["halo"]
        tx = 12 * s
        max_txt_w = sw - 24 * s
        main_line = _truncate_to_width(draw, main_line, f_main, max_txt_w)
        sub_line = _truncate_to_width(draw, sub_line, f_sub, max_txt_w) if sub_line else ""
        ty = (sh * 0.5) if not sub_line else (sh * 0.35)
        anchor = "lm"
        for ox, oy in ((-1.6, 0), (1.6, 0), (0, -1.6), (0, 1.6), (-1.1, -1.1), (1.1, 1.1)):
            draw.text((tx + ox * s, ty + oy * s), main_line, font=f_main, fill=halo, anchor=anchor)
        main_fill = border_col if status != "running" else theme["float_text"]
        draw.text((tx, ty), main_line, font=f_main, fill=main_fill, anchor=anchor)

        if sub_line:
            sy = sh * 0.72
            for ox, oy in ((-1.3, 0), (1.3, 0), (0, -1.3), (0, 1.3)):
                draw.text((tx + ox * s, sy + oy * s), sub_line, font=f_sub, fill=halo, anchor=anchor)
            draw.text((tx, sy), sub_line, font=f_sub, fill=_with_alpha(theme["float_text"], 215), anchor=anchor)

        if opacity < 0.99:
            r, g, b, a = img.split()
            a = a.point(lambda p: int(p * opacity))
            img = Image.merge("RGBA", (r, g, b, a))
        return img.resize((w, h), Image.Resampling.LANCZOS)

    # ---- CARD / BADGE BACKGROUND ----
    pad = 4 * s
    radius = (min(sw, sh) / 2 - pad) if (effective_layout == "badge" and style in ("ring", "cat")) else (min(22 * s, (sh - 2 * pad) * 0.45))
    draw.rounded_rectangle(
        [pad, pad, sw - pad, sh - pad],
        radius=radius,
        fill=bg_col,
        outline=border_col,
        width=max(2, int(1.6 * s)),
    )

    # Subtle completion/active pulse border glow when done
    if status == "done":
        glow_a = int(75 + 45 * math.sin(anim_t * 4.0))
        draw.rounded_rectangle(
            [pad + 2 * s, pad + 2 * s, sw - pad - 2 * s, sh - pad - 2 * s],
            radius=max(4.0, radius - 2 * s),
            outline=_with_alpha(theme["done"], glow_a),
            width=max(2, int(2.0 * s)),
        )

    # ---- BADGE LAYOUT (Icon / Visual + % only) ----
    if effective_layout == "badge":
        cx = sw / 2
        cy = sh * (0.43 if style in ("cat", "hourglass", "capsule") else 0.50)
        custom_img = _pick_gif_frame(gif_frames or [], anim_t)
        if custom_img is not None and style == "cat":
            ir = int(42 * s)
            icon_resized = custom_img.resize((ir, ir), Image.Resampling.LANCZOS)
            img.alpha_composite(icon_resized, (int(cx - ir / 2), int(cy - ir / 2)))
        elif style == "hourglass":
            _draw_hourglass(draw, cx, cy, 24 * s, theme, status=status, anim_t=anim_t, pct=pct)
        elif style == "ring":
            _draw_ring_gauge(draw, cx, cy, 31 * s, theme, status=status, anim_t=anim_t, pct=pct)
        elif style == "capsule":
            _draw_ring_gauge(draw, cx, cy, 22 * s, theme, status=status, anim_t=anim_t, pct=pct)
        else:
            _draw_cute_cat(draw, cx, cy, 19 * s, theme, status=status, anim_t=anim_t, pct=pct)

        if style != "ring":
            txt = "DONE" if status == "done" else ("ERR" if status in ("failed", "interrupted") else f"{int(round(pct * 100))}%")
            f_b = _load_font(int(12.5 * s), bold=True)
            draw.text((sw / 2, sh * 0.80), txt, font=f_b, fill=accent_col if status != "running" else theme["text"], anchor="mm")

        if opacity < 0.99:
            r, g, b, a = img.split()
            a = a.point(lambda p: int(p * opacity))
            img = Image.merge("RGBA", (r, g, b, a))
        return img.resize((w, h), Image.Resampling.LANCZOS)

    # ---- STANDARD & COMPACT LAYOUTS ----
    left_box_w = (44 * s) if effective_layout == "compact" else (72 * s)
    icon_cx = pad + 10 * s + (left_box_w - 10 * s) / 2
    icon_cy = sh / 2

    if style == "capsule":
        icon_cx = pad + 18 * s
        left_edge = pad + 16 * s
    else:
        custom_img = _pick_gif_frame(gif_frames or [], anim_t)
        if custom_img is not None and style == "cat":
            ir = int((34 if effective_layout == "compact" else 56) * s)
            icon_resized = custom_img.resize((ir, ir), Image.Resampling.LANCZOS)
            img.alpha_composite(icon_resized, (int(icon_cx - ir / 2), int(icon_cy - ir / 2)))
        elif style == "hourglass":
            _draw_hourglass(draw, icon_cx, icon_cy, (18 if effective_layout == "compact" else 29) * s, theme, status=status, anim_t=anim_t, pct=pct)
        elif style == "ring":
            _draw_ring_gauge(draw, icon_cx, icon_cy, (18 if effective_layout == "compact" else 28) * s, theme, status=status, anim_t=anim_t, pct=pct)
        else:
            _draw_cute_cat(draw, icon_cx, icon_cy, (15 if effective_layout == "compact" else 24) * s, theme, status=status, anim_t=anim_t, pct=pct)
        left_edge = pad + left_box_w + 6 * s

    right_edge = sw - pad - 14 * s
    text_w = max(40.0, right_edge - left_edge)

    # Compose headline & subline cleanly
    eta_str = format_duration_short(eta_s)
    el_str = format_duration_short(elapsed_s)
    pct_str = f"{int(round(pct * 100))}%"

    if status == "done":
        headline = f"完成! ({el_str})"
        subline = summary[:32] if summary else "可点击浮窗或右键关闭"
    elif status in ("failed", "interrupted"):
        headline = f"已中断 · {adapter}"
        subline = (error or "任务异常结束")[:34]
    elif status == "waiting":
        headline = "Memory Bench 就绪"
        subline = "拖拽移动 · 滚轮缩放 · 右键换肤"
    else:
        a_tag = f"[{a_idx}/{a_tot}] " if a_tot > 1 else ""
        step_tag = f" {cur}/{tot}" if tot > 1 else ""
        headline = f"{a_tag}{adapter} · {stage_label}{step_tag}"
        subline = f"ETA {eta_str}  ·  已用 {el_str}" + (f"  ·  {detail}" if detail and effective_layout == "standard" else "")

    f_title = _load_font(int((12.5 if effective_layout == "compact" else 13.5) * s), bold=True)
    f_sub = _load_font(int(10.8 * s), bold=False)
    f_pct = _load_font(int((12.0 if effective_layout == "compact" else 13.0) * s), bold=True)

    if effective_layout == "compact":
        title_y = sh * 0.34
        bar_y0, bar_y1 = sh * 0.64, sh * 0.78
        right_txt = "DONE" if status == "done" else f"{pct_str} · {eta_str}"
        right_w = draw.textlength(right_txt, font=f_pct)
        fit_head = _truncate_to_width(draw, headline, f_title, max(24.0, text_w - right_w - 10 * s))
        draw.text((left_edge, title_y), fit_head, font=f_title, fill=theme["text"], anchor="lm")
        draw.text((right_edge, title_y), right_txt, font=f_pct, fill=accent_col if status != "running" else theme["text"], anchor="rm")
    else:
        title_y = sh * 0.28
        sub_y = sh * 0.53
        bar_y0, bar_y1 = sh * 0.72, sh * 0.84
        right_txt = "DONE" if status == "done" else pct_str
        right_w = draw.textlength(right_txt, font=f_pct)
        fit_head = _truncate_to_width(draw, headline, f_title, max(24.0, text_w - right_w - 10 * s))
        fit_sub = _truncate_to_width(draw, subline, f_sub, text_w)
        draw.text((left_edge, title_y), fit_head, font=f_title, fill=theme["text"], anchor="lm")
        draw.text((right_edge, title_y), right_txt, font=f_pct, fill=accent_col if status != "running" else theme["text"], anchor="rm")
        draw.text((left_edge, sub_y), fit_sub, font=f_sub, fill=theme["muted"], anchor="lm")

    # Progress bar with animated shimmer highlight
    bar_r = (bar_y1 - bar_y0) / 2
    draw.rounded_rectangle([left_edge, bar_y0, right_edge, bar_y1], radius=bar_r, fill=theme["track"])
    fill_w = text_w * (1.0 if status == "done" else pct)
    if fill_w > 1.0:
        min_w = max(fill_w, bar_r * 2)
        fx1 = min(right_edge, left_edge + min_w)
        draw.rounded_rectangle([left_edge, bar_y0, fx1, bar_y1], radius=bar_r, fill=accent_col)
        # Moving highlight bead while running
        if status == "running" and fx1 - left_edge > 10 * s:
            sweep = ((anim_t * 0.85) % 1.0)
            hx = left_edge + (fx1 - left_edge) * sweep
            hw = min((fx1 - left_edge) * 0.35, 28 * s)
            draw.rounded_rectangle(
                [max(left_edge, hx - hw / 2), bar_y0, min(fx1, hx + hw / 2), bar_y1],
                radius=bar_r,
                fill=_with_alpha(theme["accent_alt"], 200),
            )

    # Tiny lock badge when click-through is enabled (visual reminder of Alt+Shift+B)
    if config.click_through:
        f_lock = _load_font(int(9.0 * s), bold=True)
        draw.text((right_edge, sh - pad - 5 * s), "穿透锁定", font=f_lock, fill=_with_alpha(theme["muted"], 165), anchor="rb")

    if opacity < 0.99:
        r, g, b, a = img.split()
        a = a.point(lambda p: int(p * opacity))
        img = Image.merge("RGBA", (r, g, b, a))
    return img.resize((w, h), Image.Resampling.LANCZOS)


def render_preview_grid(out_path: Path) -> Path:
    """Render all 5 styles x 5 themes (+ 3 layouts) into a verification PNG sheet."""
    cols = len(STYLES)
    rows = len(THEMES) + 1
    cell_w, cell_h = 392, 122
    sheet = Image.new("RGBA", (cols * cell_w + 40, rows * cell_h + 60), (24, 28, 38, 255))
    draw = ImageDraw.Draw(sheet, "RGBA")
    f_hdr = _load_font(15, bold=True)

    for c_idx, st_name in enumerate(STYLES):
        draw.text((20 + c_idx * cell_w + cell_w / 2, 24), STYLE_LABELS[st_name], font=f_hdr, fill=(235, 242, 255, 255), anchor="mm")

    sample_running = {
        "status": "running",
        "adapter": "memu",
        "adapter_idx": 2,
        "adapter_total": 4,
        "stage": "probes",
        "stage_label": "Probes 答题评测",
        "current": 19,
        "total": 33,
        "overall_pct": 64.5,
        "eta_s": 142.0,
        "elapsed_s": 318.0,
        "detail": "RS-I1 PASS",
    }
    sample_done = {
        "status": "done",
        "adapter": "memu",
        "adapter_idx": 4,
        "adapter_total": 4,
        "stage": "done",
        "stage_label": "完成",
        "overall_pct": 100.0,
        "eta_s": 0.0,
        "elapsed_s": 742.0,
        "summary": "memu:P=67.4 | oracle:P=95.8",
    }

    for r_idx, th_name in enumerate(THEMES):
        for c_idx, st_name in enumerate(STYLES):
            cfg = OverlayConfig(style=st_name, theme=th_name, layout="standard", scale=1.0)
            tile = render_overlay_frame(sample_running, cfg, anim_t=1.25)
            x = 20 + c_idx * cell_w + (cell_w - tile.width) // 2
            y = 44 + r_idx * cell_h + (cell_h - tile.height) // 2
            sheet.alpha_composite(tile, (x, y))

    # Bottom row: show done state + compact + badge variations
    bottom_configs = [
        ("cat", "standard", "cream_cheese", sample_done),
        ("hourglass", "standard", "matcha", sample_done),
        ("capsule", "compact", "cyber_dark", sample_running),
        ("ring", "badge", "sakura", sample_running),
        ("cat", "badge", "minimal_light", sample_done),
    ]
    for c_idx, (st_name, lay_name, th_name, payload) in enumerate(bottom_configs):
        cfg = OverlayConfig(style=st_name, theme=th_name, layout=lay_name, scale=1.0)
        tile = render_overlay_frame(payload, cfg, anim_t=0.6)
        x = 20 + c_idx * cell_w + (cell_w - tile.width) // 2
        y = 44 + len(THEMES) * cell_h + (cell_h - tile.height) // 2
        sheet.alpha_composite(tile, (x, y))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path)
    return out_path


class _DemoSimulator:
    """Cycles a simulated multi-stage benchmark run for immediate desktop testing."""

    def __init__(self) -> None:
        self.t0 = time.monotonic()

    def snapshot(self) -> dict[str, Any]:
        dt = time.monotonic() - self.t0
        # 28s cycle: 0-10 memorize, 10-12 whitebox, 12-22 probes, 22-25 neg_retrieve, 25-32 done
        cycle = 32.0
        pos = dt % cycle
        if pos < 10.0:
            frac = pos / 10.0
            cur = int(frac * 34)
            pct = frac * 52.0
            return {
                "status": "running",
                "adapter": "memu",
                "adapter_idx": 2,
                "adapter_total": 4,
                "stage": "memorize",
                "stage_label": "Memorize 写入",
                "current": cur,
                "total": 34,
                "overall_pct": round(pct, 1),
                "eta_s": max(1.0, 25.0 - pos),
                "elapsed_s": pos,
                "detail": f"batch {max(1, cur // 3)}/12",
            }
        if pos < 12.0:
            return {
                "status": "running",
                "adapter": "memu",
                "adapter_idx": 2,
                "adapter_total": 4,
                "stage": "whitebox",
                "stage_label": "White-Box N1 审计",
                "current": 0,
                "total": 1,
                "overall_pct": 55.0,
                "eta_s": max(1.0, 25.0 - pos),
                "elapsed_s": pos,
                "detail": "检查 18 个 recall files",
            }
        if pos < 22.0:
            frac = (pos - 12.0) / 10.0
            cur = max(1, int(frac * 33))
            return {
                "status": "running",
                "adapter": "memu",
                "adapter_idx": 2,
                "adapter_total": 4,
                "stage": "probes",
                "stage_label": "Probes 答题评测",
                "current": cur,
                "total": 33,
                "overall_pct": round(56.0 + frac * 34.0, 1),
                "eta_s": max(1.0, 25.0 - pos),
                "elapsed_s": pos,
                "detail": f"RS-E{min(3, (cur % 3) + 1)} PASS",
            }
        if pos < 25.0:
            frac = (pos - 22.0) / 3.0
            cur = max(1, int(frac * 24))
            return {
                "status": "running",
                "adapter": "memu",
                "adapter_idx": 2,
                "adapter_total": 4,
                "stage": "neg_retrieve",
                "stage_label": "Negative N3 反问",
                "current": cur,
                "total": 24,
                "overall_pct": round(90.0 + frac * 10.0, 1),
                "eta_s": max(0.5, 25.0 - pos),
                "elapsed_s": pos,
                "detail": "no-rubrics 排查",
            }
        return {
            "status": "done",
            "adapter": "memu",
            "adapter_idx": 4,
            "adapter_total": 4,
            "stage": "done",
            "stage_label": "完成",
            "current": 33,
            "total": 33,
            "overall_pct": 100.0,
            "eta_s": 0.0,
            "elapsed_s": 25.0,
            "summary": "Demo · memu:P=67.4 | oracle:P=100",
        }


def _pil_rgba_to_premultiplied_bgra(img: Image.Image) -> bytes:
    """Convert PIL RGBA to Windows UpdateLayeredWindow premultiplied BGRA byte buffer."""
    # PIL 'RGBa' applies premultiplied alpha natively in C!
    prem = img.convert("RGBa")
    r, g, b, a = prem.split()
    return Image.merge("RGBA", (b, g, r, a)).tobytes()


def _is_windows_pid_alive(pid: int | None) -> bool:
    if not pid or pid <= 0 or os.name != "nt":
        return True
    PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
    STILL_ACTIVE = 259
    kernel32 = ctypes.windll.kernel32
    kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    kernel32.OpenProcess.restype = wintypes.HANDLE
    kernel32.GetExitCodeProcess.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
    kernel32.GetExitCodeProcess.restype = wintypes.BOOL
    kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel32.CloseHandle.restype = wintypes.BOOL

    h = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid))
    if not h:
        err = int(ctypes.windll.kernel32.GetLastError())
        # ERROR_ACCESS_DENIED (5): process exists in another token/sandbox boundary -> treat as alive
        return err == 5
    try:
        code = wintypes.DWORD(0)
        if not kernel32.GetExitCodeProcess(h, ctypes.byref(code)):
            return False
        return code.value == STILL_ACTIVE
    finally:
        kernel32.CloseHandle(h)


_STARTUP_REG_PATH = r"Software\Microsoft\Windows\CurrentVersion\Run"
_STARTUP_VAL_NAME = "MemoryBenchOverlay"


def _startup_command(watch_file: Path, config_path: Path) -> str:
    repo_root = Path(__file__).resolve().parents[1]
    pyw = repo_root / ".venv" / "Scripts" / "pythonw.exe"
    exe = pyw if pyw.is_file() else Path(sys.executable)
    script = Path(__file__).resolve()
    return f'"{exe}" "{script}" --auto-hide --watch "{watch_file}" --config "{config_path}"'


def is_startup_enabled() -> bool:
    if os.name != "nt":
        return False
    import winreg

    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, _STARTUP_REG_PATH, 0, winreg.KEY_READ) as key:
            winreg.QueryValueEx(key, _STARTUP_VAL_NAME)
            return True
    except OSError:
        return False


def set_startup_enabled(enabled: bool, *, watch_file: Path = DEFAULT_PROGRESS_FILE, config_path: Path = DEFAULT_CONFIG_PATH) -> bool:
    if os.name != "nt":
        return False
    import winreg

    if enabled:
        with winreg.CreateKey(winreg.HKEY_CURRENT_USER, _STARTUP_REG_PATH) as key:
            winreg.SetValueEx(key, _STARTUP_VAL_NAME, 0, winreg.REG_SZ, _startup_command(watch_file, config_path))
        return True
    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, _STARTUP_REG_PATH, 0, winreg.KEY_SET_VALUE) as key:
            winreg.DeleteValue(key, _STARTUP_VAL_NAME)
    except FileNotFoundError:
        pass
    return False


def should_auto_hide_show(
    snap: dict[str, Any] | None,
    *,
    dismissed_key: Any = None,
    force_preview: bool = False,
    now_ts: float | None = None,
    stale_after_s: float = 1800.0,
) -> bool:
    """Decide whether `--auto-hide` resident overlay should be visible right now."""
    if force_preview:
        return True
    if not snap:
        return False
    status = str(snap.get("status") or "")
    if status == "waiting" or not status:
        return False
    updated = float(snap.get("updated_at") or 0.0)
    now = time.time() if now_ts is None else now_ts
    # Ignore stale leftovers from a previous day when just booting idle
    if status == "running" and updated > 0 and (now - updated) > 600.0:
        return False
    if status in ("done", "failed", "interrupted") and updated > 0 and (now - updated) > stale_after_s:
        return False
    run_key = (snap.get("started_at"), snap.get("pid"))
    if status in ("done", "failed", "interrupted") and dismissed_key == run_key:
        return False
    if status == "running" and dismissed_key == ("running", snap.get("started_at"), snap.get("pid")):
        return False
    return status in ("running", "done", "failed", "interrupted")


def run_windows_overlay(
    *,
    watch_file: Path | None,
    demo: bool,
    parent_pid: int | None,
    config: OverlayConfig,
    config_path: Path,
    gif_path: Path | None,
    duration_s: float | None = None,
    auto_hide: bool = False,
) -> None:
    """Create native Win32 Per-Pixel Alpha topmost overlay with tray, menu, drag, zoom & hotkey."""
    if os.name != "nt":
        raise RuntimeError("Interactive desktop overlay requires Windows (use --preview-grid on non-Windows).")

    # Enable Per-Monitor V2 DPI awareness cleanly when available
    user32 = ctypes.windll.user32
    gdi32 = ctypes.windll.gdi32
    kernel32 = ctypes.windll.kernel32
    shell32 = ctypes.windll.shell32

    try:
        user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))
    except Exception:
        pass

    LRESULT = ctypes.c_ssize_t
    WNDPROC = ctypes.WINFUNCTYPE(LRESULT, wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM)

    # Constants
    WS_POPUP = 0x80000000
    WS_EX_LAYERED = 0x00080000
    WS_EX_TOPMOST = 0x00000008
    WS_EX_TOOLWINDOW = 0x00000080
    WS_EX_NOACTIVATE = 0x08000000
    WS_EX_TRANSPARENT = 0x00000020
    GWL_EXSTYLE = -20
    HWND_TOPMOST = wintypes.HWND(-1)
    SWP_NOSIZE = 0x0001
    SWP_NOMOVE = 0x0002
    SWP_NOACTIVATE = 0x0010
    SWP_FRAMECHANGED = 0x0020
    SW_HIDE = 0
    SW_SHOWNOACTIVATE = 4

    WM_DESTROY = 0x0002
    WM_TIMER = 0x0113
    WM_LBUTTONDOWN = 0x0201
    WM_LBUTTONUP = 0x0202
    WM_LBUTTONDBLCLK = 0x0203
    WM_MOUSEMOVE = 0x0200
    WM_RBUTTONUP = 0x0205
    WM_MOUSEWHEEL = 0x020A
    WM_MOUSELEAVE = 0x02A3
    WM_COMMAND = 0x0111
    WM_HOTKEY = 0x0312
    WM_TRAYICON = 0x0400 + 42
    MOD_ALT = 0x0001
    MOD_SHIFT = 0x0004
    HOTKEY_CLICK_THROUGH = 1

    MF_STRING = 0x0000
    MF_POPUP = 0x0010
    MF_SEPARATOR = 0x0800
    MF_CHECKED = 0x0008
    TPM_RETURNCMD = 0x0100
    TPM_RIGHTBUTTON = 0x0002
    ULW_ALPHA = 0x00000002
    AC_SRC_OVER = 0x00
    AC_SRC_ALPHA = 0x01
    BI_RGB = 0
    DIB_RGB_COLORS = 0

    class WNDCLASSEXW(ctypes.Structure):
        _fields_ = [
            ("cbSize", wintypes.UINT),
            ("style", wintypes.UINT),
            ("lpfnWndProc", WNDPROC),
            ("cbClsExtra", ctypes.c_int),
            ("cbWndExtra", ctypes.c_int),
            ("hInstance", wintypes.HINSTANCE),
            ("hIcon", wintypes.HICON),
            ("hCursor", wintypes.HICON),
            ("hbrBackground", wintypes.HBRUSH),
            ("lpszMenuName", wintypes.LPCWSTR),
            ("lpszClassName", wintypes.LPCWSTR),
            ("hIconSm", wintypes.HICON),
        ]

    class BITMAPINFOHEADER(ctypes.Structure):
        _fields_ = [
            ("biSize", wintypes.DWORD),
            ("biWidth", wintypes.LONG),
            ("biHeight", wintypes.LONG),
            ("biPlanes", wintypes.WORD),
            ("biBitCount", wintypes.WORD),
            ("biCompression", wintypes.DWORD),
            ("biSizeImage", wintypes.DWORD),
            ("biXPelsPerMeter", wintypes.LONG),
            ("biYPelsPerMeter", wintypes.LONG),
            ("biClrUsed", wintypes.DWORD),
            ("biClrImportant", wintypes.DWORD),
        ]

    class BITMAPINFO(ctypes.Structure):
        _fields_ = [("bmiHeader", BITMAPINFOHEADER), ("bmiColors", wintypes.DWORD * 3)]

    class BLENDFUNCTION(ctypes.Structure):
        _fields_ = [
            ("BlendOp", ctypes.c_ubyte),
            ("BlendFlags", ctypes.c_ubyte),
            ("SourceConstantAlpha", ctypes.c_ubyte),
            ("AlphaFormat", ctypes.c_ubyte),
        ]

    class NOTIFYICONDATAW(ctypes.Structure):
        _fields_ = [
            ("cbSize", wintypes.DWORD),
            ("hWnd", wintypes.HWND),
            ("uID", wintypes.UINT),
            ("uFlags", wintypes.UINT),
            ("uCallbackMessage", wintypes.UINT),
            ("hIcon", wintypes.HICON),
            ("szTip", wintypes.WCHAR * 128),
            ("dwState", wintypes.DWORD),
            ("dwStateMask", wintypes.DWORD),
            ("szInfo", wintypes.WCHAR * 256),
            ("uVersion", wintypes.UINT),
            ("szInfoTitle", wintypes.WCHAR * 64),
            ("dwInfoFlags", wintypes.DWORD),
        ]

    class TRACKMOUSEEVENT(ctypes.Structure):
        _fields_ = [
            ("cbSize", wintypes.DWORD),
            ("dwFlags", wintypes.DWORD),
            ("hwndTrack", wintypes.HWND),
            ("dwHoverTime", wintypes.DWORD),
        ]

    # Bind critical Win32 64-bit signatures cleanly
    user32.DefWindowProcW.argtypes = [wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM]
    user32.DefWindowProcW.restype = LRESULT
    user32.RegisterClassExW.argtypes = [ctypes.POINTER(WNDCLASSEXW)]
    user32.RegisterClassExW.restype = wintypes.ATOM
    user32.CreateWindowExW.argtypes = [
        wintypes.DWORD, wintypes.LPCWSTR, wintypes.LPCWSTR, wintypes.DWORD,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        wintypes.HWND, wintypes.HMENU, wintypes.HINSTANCE, wintypes.LPVOID,
    ]
    user32.CreateWindowExW.restype = wintypes.HWND
    user32.UpdateLayeredWindow.argtypes = [
        wintypes.HWND, wintypes.HDC, ctypes.POINTER(wintypes.POINT), ctypes.POINTER(wintypes.SIZE),
        wintypes.HDC, ctypes.POINTER(wintypes.POINT), wintypes.COLORREF, ctypes.POINTER(BLENDFUNCTION), wintypes.DWORD,
    ]
    user32.UpdateLayeredWindow.restype = wintypes.BOOL
    user32.GetWindowLongPtrW.argtypes = [wintypes.HWND, ctypes.c_int]
    user32.GetWindowLongPtrW.restype = ctypes.c_ssize_t
    user32.SetWindowLongPtrW.argtypes = [wintypes.HWND, ctypes.c_int, ctypes.c_ssize_t]
    user32.SetWindowLongPtrW.restype = ctypes.c_ssize_t
    user32.SetWindowPos.argtypes = [wintypes.HWND, wintypes.HWND, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, wintypes.UINT]
    user32.SetWindowPos.restype = wintypes.BOOL
    user32.GetDC.argtypes = [wintypes.HWND]
    user32.GetDC.restype = wintypes.HDC
    user32.ReleaseDC.argtypes = [wintypes.HWND, wintypes.HDC]
    user32.ReleaseDC.restype = ctypes.c_int
    gdi32.CreateCompatibleDC.argtypes = [wintypes.HDC]
    gdi32.CreateCompatibleDC.restype = wintypes.HDC
    gdi32.DeleteDC.argtypes = [wintypes.HDC]
    gdi32.DeleteDC.restype = wintypes.BOOL
    gdi32.CreateDIBSection.argtypes = [
        wintypes.HDC, ctypes.POINTER(BITMAPINFO), wintypes.UINT, ctypes.POINTER(ctypes.c_void_p), wintypes.HANDLE, wintypes.DWORD
    ]
    gdi32.CreateDIBSection.restype = wintypes.HBITMAP
    gdi32.SelectObject.argtypes = [wintypes.HDC, wintypes.HGDIOBJ]
    gdi32.SelectObject.restype = wintypes.HGDIOBJ
    gdi32.DeleteObject.argtypes = [wintypes.HGDIOBJ]
    gdi32.DeleteObject.restype = wintypes.BOOL
    user32.CreatePopupMenu.restype = wintypes.HMENU
    user32.AppendMenuW.argtypes = [wintypes.HMENU, wintypes.UINT, ctypes.c_size_t, wintypes.LPCWSTR]
    user32.AppendMenuW.restype = wintypes.BOOL
    user32.TrackPopupMenu.argtypes = [wintypes.HMENU, wintypes.UINT, ctypes.c_int, ctypes.c_int, ctypes.c_int, wintypes.HWND, wintypes.LPVOID]
    user32.TrackPopupMenu.restype = ctypes.c_int
    user32.DestroyMenu.argtypes = [wintypes.HMENU]
    user32.DestroyMenu.restype = wintypes.BOOL
    user32.GetCursorPos.argtypes = [ctypes.POINTER(wintypes.POINT)]
    user32.GetCursorPos.restype = wintypes.BOOL
    user32.SetForegroundWindow.argtypes = [wintypes.HWND]
    user32.SetForegroundWindow.restype = wintypes.BOOL
    user32.SetCapture.argtypes = [wintypes.HWND]
    user32.SetCapture.restype = wintypes.HWND
    user32.ReleaseCapture.argtypes = []
    user32.ReleaseCapture.restype = wintypes.BOOL
    user32.TrackMouseEvent.argtypes = [ctypes.POINTER(TRACKMOUSEEVENT)]
    user32.TrackMouseEvent.restype = wintypes.BOOL
    user32.SetTimer.argtypes = [wintypes.HWND, ctypes.c_size_t, wintypes.UINT, ctypes.c_void_p]
    user32.SetTimer.restype = ctypes.c_size_t
    user32.ShowWindow.argtypes = [wintypes.HWND, ctypes.c_int]
    user32.ShowWindow.restype = wintypes.BOOL
    user32.RegisterHotKey.argtypes = [wintypes.HWND, ctypes.c_int, wintypes.UINT, wintypes.UINT]
    user32.RegisterHotKey.restype = wintypes.BOOL
    user32.UnregisterHotKey.argtypes = [wintypes.HWND, ctypes.c_int]
    user32.UnregisterHotKey.restype = wintypes.BOOL
    user32.LoadCursorW.argtypes = [wintypes.HINSTANCE, ctypes.c_void_p]
    user32.LoadCursorW.restype = wintypes.HICON
    user32.LoadIconW.argtypes = [wintypes.HINSTANCE, ctypes.c_void_p]
    user32.LoadIconW.restype = wintypes.HICON
    user32.GetMessageW.argtypes = [ctypes.POINTER(wintypes.MSG), wintypes.HWND, wintypes.UINT, wintypes.UINT]
    user32.GetMessageW.restype = ctypes.c_int
    user32.TranslateMessage.argtypes = [ctypes.POINTER(wintypes.MSG)]
    user32.TranslateMessage.restype = wintypes.BOOL
    user32.DispatchMessageW.argtypes = [ctypes.POINTER(wintypes.MSG)]
    user32.DispatchMessageW.restype = LRESULT
    user32.PostQuitMessage.argtypes = [ctypes.c_int]
    user32.PostQuitMessage.restype = None
    shell32.Shell_NotifyIconW.argtypes = [wintypes.DWORD, ctypes.POINTER(NOTIFYICONDATAW)]
    shell32.Shell_NotifyIconW.restype = wintypes.BOOL
    kernel32.GetModuleHandleW.argtypes = [wintypes.LPCWSTR]
    kernel32.GetModuleHandleW.restype = wintypes.HINSTANCE

    gif_frames = _load_gif_frames(gif_path)
    demo_sim = _DemoSimulator() if demo else None
    t_start = time.monotonic()

    runtime: dict[str, Any] = {
        "hwnd": None,
        "dragging": False,
        "drag_start_cursor": (0, 0),
        "drag_start_win": (0, 0),
        "hovered": False,
        "last_status": "",
        "done_chime_played": False,
        "last_state": None,
        "last_topmost_poke": 0.0,
        "last_tray_tip": "",
        "visible": not auto_hide,
        "dismissed_key": None,
        "force_preview": False,
        "timer_ms": 500 if auto_hide else 80,
    }

    def get_work_area() -> tuple[int, int, int, int]:
        rect = wintypes.RECT()
        user32.SystemParametersInfoW(0x0030, 0, ctypes.byref(rect), 0)  # SPI_GETWORKAREA
        return rect.left, rect.top, rect.right, rect.bottom

    def apply_click_through(hwnd: wintypes.HWND) -> None:
        ex = user32.GetWindowLongPtrW(hwnd, GWL_EXSTYLE)
        if config.click_through:
            ex |= WS_EX_TRANSPARENT
        else:
            ex &= ~WS_EX_TRANSPARENT
        user32.SetWindowLongPtrW(hwnd, GWL_EXSTYLE, ex)
        user32.SetWindowPos(hwnd, HWND_TOPMOST, 0, 0, 0, 0, SWP_NOMOVE | SWP_NOSIZE | SWP_NOACTIVATE | SWP_FRAMECHANGED)

    def update_tray_tooltip(hwnd: wintypes.HWND, tip_text: str) -> None:
        if tip_text == runtime["last_tray_tip"]:
            return
        runtime["last_tray_tip"] = tip_text
        nid = NOTIFYICONDATAW()
        nid.cbSize = ctypes.sizeof(NOTIFYICONDATAW)
        nid.hWnd = hwnd
        nid.uID = 1
        nid.uFlags = 0x00000004  # NIF_TIP
        nid.szTip = tip_text[:120]
        shell32.Shell_NotifyIconW(0x00000001, ctypes.byref(nid))  # NIM_MODIFY

    def poll_state() -> dict[str, Any]:
        if demo_sim is not None:
            return demo_sim.snapshot()
        snap = read_progress_snapshot(watch_file) if watch_file is not None else None
        if snap is None:
            if parent_pid and not _is_windows_pid_alive(parent_pid):
                return {"status": "interrupted", "adapter": "bench", "error": "评估进程已退出"}
            return {"status": "waiting", "adapter": "bench", "stage_label": "等待开始", "overall_pct": 0.0}
        # Watchdog: if script claims running but parent/target pid died cleanly without writing done
        snap_pid = snap.get("pid") or parent_pid
        if snap.get("status") == "running" and snap_pid and not _is_windows_pid_alive(int(snap_pid)):
            snap = dict(snap)
            snap["status"] = "interrupted"
            snap["error"] = "进程已意外终止"
        elif snap.get("status") == "running":
            # Secondary heartbeat staleness guard across sandboxes (60s without any heartbeat = stalled/dead)
            upd = float(snap.get("updated_at") or 0.0)
            if upd > 0 and (time.time() - upd) > 90.0:
                snap = dict(snap)
                snap["status"] = "interrupted"
                snap["error"] = "心跳超时 (进程可能已退出)"
        return snap

    def blit_frame(hwnd: wintypes.HWND, img: Image.Image) -> None:
        iw, ih = img.size
        # Anchor initial bottom-right corner cleanly inside work area
        if config.x is None or config.y is None:
            wl, wt, wr, wb = get_work_area()
            config.x = wr - iw - 22
            config.y = wb - ih - 22

        bmi = BITMAPINFO()
        bmi.bmiHeader.biSize = ctypes.sizeof(BITMAPINFOHEADER)
        bmi.bmiHeader.biWidth = iw
        bmi.bmiHeader.biHeight = -ih  # top-down DIB
        bmi.bmiHeader.biPlanes = 1
        bmi.bmiHeader.biBitCount = 32
        bmi.bmiHeader.biCompression = BI_RGB

        screen_dc = user32.GetDC(None)
        mem_dc = gdi32.CreateCompatibleDC(screen_dc)
        bits_ptr = ctypes.c_void_p()
        hbmp = gdi32.CreateDIBSection(screen_dc, ctypes.byref(bmi), DIB_RGB_COLORS, ctypes.byref(bits_ptr), None, 0)
        old_obj = gdi32.SelectObject(mem_dc, hbmp)
        try:
            raw = _pil_rgba_to_premultiplied_bgra(img)
            ctypes.memmove(bits_ptr, raw, len(raw))
            pt_dst = wintypes.POINT(int(config.x), int(config.y))
            pt_src = wintypes.POINT(0, 0)
            sz = wintypes.SIZE(iw, ih)
            blend = BLENDFUNCTION(AC_SRC_OVER, 0, 255, AC_SRC_ALPHA)
            user32.UpdateLayeredWindow(hwnd, screen_dc, ctypes.byref(pt_dst), ctypes.byref(sz), mem_dc, ctypes.byref(pt_src), 0, ctypes.byref(blend), ULW_ALPHA)
        finally:
            gdi32.SelectObject(mem_dc, old_obj)
            gdi32.DeleteObject(hbmp)
            gdi32.DeleteDC(mem_dc)
            user32.ReleaseDC(None, screen_dc)

    def _sync_visibility(hwnd: wintypes.HWND, should_show: bool) -> None:
        desired_timer = 80 if should_show else 500
        if desired_timer != runtime["timer_ms"]:
            runtime["timer_ms"] = desired_timer
            user32.SetTimer(hwnd, 1, desired_timer, None)
        if should_show and not runtime["visible"]:
            runtime["visible"] = True
            user32.ShowWindow(hwnd, SW_SHOWNOACTIVATE)
            user32.SetWindowPos(hwnd, HWND_TOPMOST, 0, 0, 0, 0, SWP_NOMOVE | SWP_NOSIZE | SWP_NOACTIVATE)
        elif not should_show and runtime["visible"]:
            runtime["visible"] = False
            user32.ShowWindow(hwnd, SW_HIDE)

    def repaint(hwnd: wintypes.HWND) -> None:
        st = poll_state()
        runtime["last_state"] = st
        status = st.get("status", "")
        if status == "running":
            # A brand-new run clears any old idle dismissal
            cur_run = ("running", st.get("started_at"), st.get("pid"))
            if runtime["dismissed_key"] != cur_run and isinstance(runtime["dismissed_key"], tuple) and len(runtime["dismissed_key"]) == 2:
                runtime["dismissed_key"] = None
        if status == "done" and not runtime["done_chime_played"]:
            runtime["done_chime_played"] = True
            if config.sound_on_done:
                try:
                    import winsound

                    winsound.MessageBeep(winsound.MB_ICONASTERISK)
                except Exception:
                    pass
        elif status == "running":
            runtime["done_chime_played"] = False

        if auto_hide:
            show_now = should_auto_hide_show(
                st,
                dismissed_key=runtime["dismissed_key"],
                force_preview=bool(runtime["force_preview"]),
            )
            if not show_now:
                _sync_visibility(hwnd, False)
                update_tray_tooltip(hwnd, "Memory Bench Watcher (待命中 · 检测到运行自动弹出)")
                return
            _sync_visibility(hwnd, True)

        img = render_overlay_frame(
            st,
            config,
            anim_t=time.monotonic() - t_start,
            hovered=bool(runtime["hovered"]),
            gif_frames=gif_frames,
        )
        blit_frame(hwnd, img)

        tip = f"Memory Bench · {st.get('adapter', '')} {st.get('overall_pct', 0):.0f}%"
        if st.get("status") == "done":
            tip = "Memory Bench · 已完成"
        update_tray_tooltip(hwnd, tip)

        now_m = time.monotonic()
        if (now_m - runtime["last_topmost_poke"]) > 2.0 and not runtime["dragging"]:
            runtime["last_topmost_poke"] = now_m
            user32.SetWindowPos(hwnd, HWND_TOPMOST, 0, 0, 0, 0, SWP_NOMOVE | SWP_NOSIZE | SWP_NOACTIVATE)

    def show_context_menu(hwnd: wintypes.HWND) -> None:
        menu = user32.CreatePopupMenu()
        style_menu = user32.CreatePopupMenu()
        layout_menu = user32.CreatePopupMenu()
        theme_menu = user32.CreatePopupMenu()
        scale_menu = user32.CreatePopupMenu()
        alpha_menu = user32.CreatePopupMenu()

        actions: dict[int, Any] = {}
        cmd_id = 100

        for sname in STYLES:
            cid = cmd_id
            cmd_id += 1
            flags = MF_STRING | (MF_CHECKED if config.style == sname else 0)
            user32.AppendMenuW(style_menu, flags, cid, STYLE_LABELS[sname])
            actions[cid] = ("style", sname)

        for lname in LAYOUTS:
            cid = cmd_id
            cmd_id += 1
            flags = MF_STRING | (MF_CHECKED if config.layout == lname else 0)
            user32.AppendMenuW(layout_menu, flags, cid, LAYOUT_LABELS[lname])
            actions[cid] = ("layout", lname)

        for tname, tdata in THEMES.items():
            cid = cmd_id
            cmd_id += 1
            flags = MF_STRING | (MF_CHECKED if config.theme == tname else 0)
            user32.AppendMenuW(theme_menu, flags, cid, tdata["label"])
            actions[cid] = ("theme", tname)

        for sc in (0.75, 1.0, 1.25, 1.5, 2.0):
            cid = cmd_id
            cmd_id += 1
            flags = MF_STRING | (MF_CHECKED if abs(config.scale - sc) < 0.08 else 0)
            user32.AppendMenuW(scale_menu, flags, cid, f"{sc:.2f}x")
            actions[cid] = ("scale", sc)

        for op in (1.0, 0.9, 0.75, 0.6):
            cid = cmd_id
            cmd_id += 1
            flags = MF_STRING | (MF_CHECKED if abs(config.opacity - op) < 0.06 else 0)
            user32.AppendMenuW(alpha_menu, flags, cid, f"{int(op * 100)}%")
            actions[cid] = ("opacity", op)

        def _hmenu_ptr(hm: Any) -> int:
            if isinstance(hm, int):
                return hm
            return int(ctypes.cast(hm, ctypes.c_void_p).value or 0)

        user32.AppendMenuW(menu, MF_POPUP, _hmenu_ptr(style_menu), "造型款式 (Style)")
        user32.AppendMenuW(menu, MF_POPUP, _hmenu_ptr(layout_menu), "布局方案 (Layout)")
        user32.AppendMenuW(menu, MF_POPUP, _hmenu_ptr(theme_menu), "配色主题 (Theme)")
        user32.AppendMenuW(menu, MF_POPUP, _hmenu_ptr(scale_menu), "缩放比例 (Scale)")
        user32.AppendMenuW(menu, MF_POPUP, _hmenu_ptr(alpha_menu), "透明度 (Opacity)")
        user32.AppendMenuW(menu, MF_SEPARATOR, 0, None)

        cid_ct = cmd_id
        cmd_id += 1
        user32.AppendMenuW(menu, MF_STRING | (MF_CHECKED if config.click_through else 0), cid_ct, "鼠标穿透锁定 (Alt+Shift+B)")
        actions[cid_ct] = ("toggle_ct", None)

        cid_snd = cmd_id
        cmd_id += 1
        user32.AppendMenuW(menu, MF_STRING | (MF_CHECKED if config.sound_on_done else 0), cid_snd, "完成提示音")
        actions[cid_snd] = ("toggle_sound", None)

        cid_boot = cmd_id
        cmd_id += 1
        user32.AppendMenuW(menu, MF_STRING | (MF_CHECKED if is_startup_enabled() else 0), cid_boot, "开机自动静默监听 (Startup)")
        actions[cid_boot] = ("toggle_startup", None)

        cid_rst = cmd_id
        cmd_id += 1
        user32.AppendMenuW(menu, MF_STRING, cid_rst, "重置到右下角")
        actions[cid_rst] = ("reset_pos", None)

        if auto_hide:
            cid_prev = cmd_id
            cmd_id += 1
            user32.AppendMenuW(menu, MF_STRING | (MF_CHECKED if runtime["force_preview"] else 0), cid_prev, "空闲时预览浮窗")
            actions[cid_prev] = ("toggle_preview", None)

            cid_hide = cmd_id
            cmd_id += 1
            user32.AppendMenuW(menu, MF_STRING, cid_hide, "隐藏到托盘 (等待下次任务)")
            actions[cid_hide] = ("hide_to_tray", None)

        user32.AppendMenuW(menu, MF_SEPARATOR, 0, None)
        cid_quit = cmd_id
        user32.AppendMenuW(menu, MF_STRING, cid_quit, "退出浮窗监听" if auto_hide else "关闭浮窗")
        actions[cid_quit] = ("quit", None)

        pt = wintypes.POINT()
        user32.GetCursorPos(ctypes.byref(pt))
        user32.SetForegroundWindow(hwnd)
        picked = user32.TrackPopupMenu(menu, TPM_RETURNCMD | TPM_RIGHTBUTTON, pt.x, pt.y, 0, hwnd, None)
        user32.DestroyMenu(menu)

        if picked in actions:
            act, val = actions[picked]
            if act == "style":
                config.style = val
            elif act == "layout":
                config.layout = val
            elif act == "theme":
                config.theme = val
            elif act == "scale":
                config.scale = float(val)
            elif act == "opacity":
                config.opacity = float(val)
            elif act == "toggle_ct":
                config.click_through = not config.click_through
                apply_click_through(hwnd)
            elif act == "toggle_sound":
                config.sound_on_done = not config.sound_on_done
            elif act == "toggle_startup":
                set_startup_enabled(not is_startup_enabled(), watch_file=watch_file or DEFAULT_PROGRESS_FILE, config_path=config_path)
            elif act == "toggle_preview":
                runtime["force_preview"] = not runtime["force_preview"]
            elif act == "hide_to_tray":
                runtime["force_preview"] = False
                st_cur = runtime.get("last_state") or {}
                if st_cur.get("status") == "running":
                    runtime["dismissed_key"] = ("running", st_cur.get("started_at"), st_cur.get("pid"))
                elif st_cur.get("status") in ("done", "failed", "interrupted"):
                    runtime["dismissed_key"] = (st_cur.get("started_at"), st_cur.get("pid"))
            elif act == "reset_pos":
                config.x = None
                config.y = None
            elif act == "quit":
                user32.PostQuitMessage(0)
                return
            config.save(config_path)
            repaint(hwnd)

    def wnd_proc(hwnd: wintypes.HWND, msg: int, wparam: int, lparam: int) -> int:
        if msg == WM_TIMER:
            if duration_s is not None and (time.monotonic() - t_start) >= duration_s:
                user32.PostQuitMessage(0)
                return 0
            repaint(hwnd)
            return 0
        if msg == WM_HOTKEY and wparam == HOTKEY_CLICK_THROUGH:
            config.click_through = not config.click_through
            apply_click_through(hwnd)
            config.save(config_path)
            repaint(hwnd)
            return 0
        if msg == WM_LBUTTONDOWN:
            if not config.click_through:
                pt = wintypes.POINT()
                user32.GetCursorPos(ctypes.byref(pt))
                runtime["dragging"] = True
                runtime["drag_start_cursor"] = (pt.x, pt.y)
                runtime["drag_start_win"] = (config.x or 0, config.y or 0)
                user32.SetCapture(hwnd)
            return 0
        if msg == WM_MOUSEMOVE:
            if runtime["dragging"]:
                pt = wintypes.POINT()
                user32.GetCursorPos(ctypes.byref(pt))
                dx = pt.x - runtime["drag_start_cursor"][0]
                dy = pt.y - runtime["drag_start_cursor"][1]
                config.x = runtime["drag_start_win"][0] + dx
                config.y = runtime["drag_start_win"][1] + dy
                repaint(hwnd)
            elif not runtime["hovered"]:
                runtime["hovered"] = True
                tme = TRACKMOUSEEVENT(ctypes.sizeof(TRACKMOUSEEVENT), 0x00000002, hwnd, 0)
                user32.TrackMouseEvent(ctypes.byref(tme))
                repaint(hwnd)
            return 0
        if msg == WM_MOUSELEAVE:
            runtime["hovered"] = False
            repaint(hwnd)
            return 0
        if msg == WM_LBUTTONUP:
            if runtime["dragging"]:
                runtime["dragging"] = False
                user32.ReleaseCapture()
                config.save(config_path)
            return 0
        if msg == WM_LBUTTONDBLCLK:
            st = runtime.get("last_state") or {}
            if st.get("status") in ("done", "failed", "interrupted"):
                if auto_hide:
                    runtime["force_preview"] = False
                    runtime["dismissed_key"] = (st.get("started_at"), st.get("pid"))
                    repaint(hwnd)
                else:
                    user32.PostQuitMessage(0)
            else:
                config.layout = LAYOUTS[(LAYOUTS.index(config.layout) + 1) % len(LAYOUTS)]
                config.save(config_path)
                repaint(hwnd)
            return 0
        if msg == WM_MOUSEWHEEL:
            delta = ctypes.c_short((wparam >> 16) & 0xFFFF).value
            step = 0.08 if delta > 0 else -0.08
            config.scale = round(max(0.6, min(2.5, config.scale + step)), 2)
            config.save(config_path)
            repaint(hwnd)
            return 0
        if msg == WM_RBUTTONUP:
            show_context_menu(hwnd)
            return 0
        if msg == WM_TRAYICON:
            evt = lparam & 0xFFFF
            if evt == WM_RBUTTONUP:
                show_context_menu(hwnd)
            elif evt == WM_LBUTTONUP or evt == WM_LBUTTONDBLCLK:
                config.click_through = not config.click_through
                apply_click_through(hwnd)
                config.save(config_path)
                repaint(hwnd)
            return 0
        if msg == WM_DESTROY:
            user32.PostQuitMessage(0)
            return 0
        return user32.DefWindowProcW(hwnd, msg, wparam, lparam)

    hinst = kernel32.GetModuleHandleW(None)
    cls_name = "MemoryBenchCatimeOverlay"
    wnd_proc_cb = WNDPROC(wnd_proc)
    wc = WNDCLASSEXW()
    wc.cbSize = ctypes.sizeof(WNDCLASSEXW)
    wc.style = 0x0008  # CS_DBLCLKS
    wc.lpfnWndProc = wnd_proc_cb
    wc.hInstance = hinst
    wc.hCursor = user32.LoadCursorW(None, ctypes.c_void_p(32512))  # IDC_ARROW
    wc.lpszClassName = cls_name
    user32.RegisterClassExW(ctypes.byref(wc))

    ex_style = WS_EX_LAYERED | WS_EX_TOPMOST | WS_EX_TOOLWINDOW | WS_EX_NOACTIVATE
    if config.click_through:
        ex_style |= WS_EX_TRANSPARENT

    hwnd = user32.CreateWindowExW(
        ex_style,
        cls_name,
        "MemoryBenchOverlay",
        WS_POPUP,
        0,
        0,
        360,
        110,
        None,
        None,
        hinst,
        None,
    )
    runtime["hwnd"] = hwnd

    # Register Tray Icon
    nid = NOTIFYICONDATAW()
    nid.cbSize = ctypes.sizeof(NOTIFYICONDATAW)
    nid.hWnd = hwnd
    nid.uID = 1
    nid.uFlags = 0x00000001 | 0x00000002 | 0x00000004  # NIF_MESSAGE | NIF_ICON | NIF_TIP
    nid.uCallbackMessage = WM_TRAYICON
    nid.hIcon = user32.LoadIconW(None, ctypes.c_void_p(32512))  # IDI_APPLICATION
    nid.szTip = "Memory Bench Overlay (Alt+Shift+B 切换穿透)"
    shell32.Shell_NotifyIconW(0x00000000, ctypes.byref(nid))  # NIM_ADD

    # Global Hotkey Alt+Shift+B
    user32.RegisterHotKey(hwnd, HOTKEY_CLICK_THROUGH, MOD_ALT | MOD_SHIFT, ord("B"))

    if auto_hide:
        init_st = poll_state()
        if init_st.get("status") in ("done", "failed", "interrupted"):
            runtime["dismissed_key"] = (init_st.get("started_at"), init_st.get("pid"))

    repaint(hwnd)
    if not auto_hide or runtime["visible"]:
        user32.ShowWindow(hwnd, SW_SHOWNOACTIVATE)
    user32.SetTimer(hwnd, 1, runtime["timer_ms"], None)  # 80ms active animation / 500ms silent idle poll

    msg_struct = wintypes.MSG()
    try:
        while user32.GetMessageW(ctypes.byref(msg_struct), None, 0, 0) > 0:
            user32.TranslateMessage(ctypes.byref(msg_struct))
            user32.DispatchMessageW(ctypes.byref(msg_struct))
    finally:
        user32.UnregisterHotKey(hwnd, HOTKEY_CLICK_THROUGH)
        shell32.Shell_NotifyIconW(0x00000002, ctypes.byref(nid))  # NIM_DELETE


def main() -> None:
    parser = argparse.ArgumentParser(description="Catime-style floating desktop companion overlay for memory-bench.")
    parser.add_argument("--watch", type=Path, default=DEFAULT_PROGRESS_FILE, help="Progress JSON file to watch")
    parser.add_argument("--demo", action="store_true", help="Run interactive demo simulation loop")
    parser.add_argument("--parent-pid", type=int, default=None, help="Parent eval PID for watchdog liveness check")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH, help="Persistent overlay settings JSON path")
    parser.add_argument("--style", choices=STYLES, default=None, help="Override style (cat|hourglass|capsule|text|ring)")
    parser.add_argument("--layout", choices=LAYOUTS, default=None, help="Override layout (standard|compact|badge)")
    parser.add_argument("--theme", choices=tuple(THEMES), default=None, help="Override theme")
    parser.add_argument("--scale", type=float, default=None, help="Initial scale multiplier (0.6-2.5)")
    parser.add_argument("--opacity", type=float, default=None, help="Initial opacity (0.35-1.0)")
    parser.add_argument("--click-through", action="store_true", help="Start with mouse click-through lock enabled")
    parser.add_argument("--gif", type=Path, default=None, help="Optional custom GIF/WebP sprite for cat mode")
    parser.add_argument("--duration", type=float, default=None, help="Optional auto-close duration in seconds")
    parser.add_argument("--auto-hide", action="store_true", help="Resident silent tray mode: hide when idle and auto-pop whenever a run starts")
    parser.add_argument("--detach", action="store_true", help="Spawn background pythonw.exe process and exit terminal immediately")
    parser.add_argument("--install-startup", action="store_true", help="Register silent --auto-hide tray watcher to launch on Windows login")
    parser.add_argument("--uninstall-startup", action="store_true", help="Remove Windows login startup registration")
    parser.add_argument("--preview-grid", type=Path, default=None, help="Render all styles x themes preview PNG and exit")
    args = parser.parse_args()

    if args.install_startup:
        set_startup_enabled(True, watch_file=args.watch, config_path=args.config)
        print(f"STARTUP_INSTALLED: {_startup_command(args.watch, args.config)}")
        if not args.auto_hide and not args.demo and not args.detach:
            return
    if args.uninstall_startup:
        set_startup_enabled(False)
        print("STARTUP_UNINSTALLED")
        return

    if args.preview_grid is not None:
        out = render_preview_grid(args.preview_grid)
        print(f"RENDERED_PREVIEW: {out}")
        return

    if args.detach and os.name == "nt":
        import subprocess

        repo_root = Path(__file__).resolve().parents[1]
        pyw = repo_root / ".venv" / "Scripts" / "pythonw.exe"
        exe = str(pyw if pyw.is_file() else Path(sys.executable))
        child_args = [exe, str(Path(__file__).resolve())]
        for a in sys.argv[1:]:
            if a not in ("--detach", "--install-startup"):
                child_args.append(a)
        flags = getattr(subprocess, "DETACHED_PROCESS", 0) | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
        proc = subprocess.Popen(
            child_args,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=flags,
        )
        print(f"DETACHED_OVERLAY_PID: {proc.pid}")
        return

    cfg = OverlayConfig.load(args.config)
    if args.style is not None:
        cfg.style = args.style
    if args.layout is not None:
        cfg.layout = args.layout
    if args.theme is not None:
        cfg.theme = args.theme
    if args.scale is not None:
        cfg.scale = max(0.6, min(2.5, args.scale))
    if args.opacity is not None:
        cfg.opacity = max(0.35, min(1.0, args.opacity))
    if args.click_through:
        cfg.click_through = True
    cfg.save(args.config)

    run_windows_overlay(
        watch_file=None if args.demo else args.watch,
        demo=args.demo,
        parent_pid=args.parent_pid,
        config=cfg,
        config_path=args.config,
        gif_path=args.gif,
        duration_s=args.duration,
        auto_hide=args.auto_hide,
    )


if __name__ == "__main__":
    main()
