"""Həlli ayrıca pəncərədə Azərbaycan hərfləri ilə göstərmək.

OpenCV-nin öz yazı funksiyası ə, ş, ğ hərflərini yaza bilmir. Ona görə mətni
Pillow ilə şəkil üzərinə çəkirik, sonra OpenCV həmin şəkli göstərir.
"""

import os
import textwrap

import numpy as np

_FONT_PATHS = [
    r"C:\Windows\Fonts\segoeui.ttf",
    r"C:\Windows\Fonts\arial.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
]


def _font(size):
    from PIL import ImageFont

    for path in _FONT_PATHS:
        if os.path.exists(path):
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def render_panel(data: dict, width: int = 900) -> np.ndarray:
    """Həll məlumatından (oxundu, mövzu, addımlar, cavab) BGR şəkil düzəldir."""
    from PIL import Image, ImageDraw

    title, body, small = _font(30), _font(22), _font(18)
    chars = max(30, width // 12)

    lines = []  # (mətn, şrift, rəng)
    lines.append(("Oxundu:", small, (120, 120, 120)))
    for part in textwrap.wrap(str(data.get("oxundu", "")), chars) or ["—"]:
        lines.append((part, body, (30, 30, 30)))
    if data.get("movzu"):
        lines.append((f"Mövzu: {data['movzu']}", small, (120, 120, 120)))
    lines.append(("", body, (0, 0, 0)))
    for i, step in enumerate(data.get("addimlar") or [], start=1):
        wrapped = textwrap.wrap(f"{i}. {step}", chars) or [f"{i}."]
        lines.append((wrapped[0], body, (30, 30, 30)))
        for extra in wrapped[1:]:
            lines.append(("    " + extra, body, (30, 30, 30)))
    lines.append(("", body, (0, 0, 0)))
    for part in textwrap.wrap(f"Cavab: {data.get('cavab', '')}", chars - 8):
        lines.append((part, title, (0, 110, 0)))
    if "sympy" in data:
        if data.get("tesdiq"):
            lines.append((f"✓ SymPy də eyni cavabı tapdı ({data['sympy']})", small, (0, 130, 0)))
        elif data.get("sympy"):
            lines.append((f"⚠ SymPy fərqli cavab tapdı: {data['sympy']}", small, (200, 90, 0)))

    height = 30 + sum(f.size + 12 for _, f, _ in lines)
    img = Image.new("RGB", (width, max(200, height)), (250, 250, 245))
    draw = ImageDraw.Draw(img)
    y = 20
    for text, font, color in lines:
        draw.text((24, y), text, font=font, fill=color)
        y += font.size + 12
    return np.array(img)[:, :, ::-1].copy()  # RGB → BGR (OpenCV üçün)
