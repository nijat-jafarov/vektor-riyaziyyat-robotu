"""Şəkildəki düsturları LaTeX-ə çevirmək (pix2tex / LaTeX-OCR).

pix2tex — açıq mənbəli, pulsuz model. Kompüterdə işləyir, internet yalnız
ilk dəfə model fayllarını yükləmək üçün lazımdır.
Qüvvətləri (a²), kəsrləri, kökləri, italik şrifti tanıyır.

Addımlar:
1. Səhifəni sətirlərə bölürük (hər sətir bir düstur)
2. Hər sətri pix2tex-ə veririk → LaTeX mətni
"""

import cv2
import numpy as np

_model = None


def _get_model():
    """Modeli bir dəfə yükləyir (ilk dəfə ~1 dəqiqə çəkə bilər)."""
    global _model
    if _model is None:
        try:
            from pix2tex.cli import LatexOCR
        except ImportError as err:
            raise RuntimeError(
                "pix2tex quraşdırılmayıb. Quraşdırmaq üçün:\n"
                "  pip install torch --index-url https://download.pytorch.org/whl/cpu\n"
                "  pip install pix2tex"
            ) from err
        print("pix2tex modeli yüklənir (ilk dəfə model faylları internetdən endirilir)...")
        _model = LatexOCR()
    return _model


def line_crops(page: np.ndarray, min_height: int = 12) -> list:
    """Səhifəni sətirlərə bölür. Boz (qara-ağ olmayan) kəsiklər qaytarır — model belə yaxşı oxuyur."""
    gray = cv2.cvtColor(page, cv2.COLOR_BGR2GRAY) if page.ndim == 3 else page
    _, binary = cv2.threshold(cv2.GaussianBlur(gray, (3, 3), 0), 0, 255,
                              cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    # Ağ yazı qara fondadırsa (məs. lövhə), tərsinə çevir
    if np.mean(binary) > 127:
        binary = cv2.bitwise_not(binary)
        gray = cv2.bitwise_not(gray)

    row_has_ink = binary.sum(axis=1) / 255 > max(2, 0.004 * binary.shape[1])
    ranges, start = [], None
    for y, ink in enumerate(row_has_ink):
        if ink and start is None:
            start = y
        elif not ink and start is not None:
            ranges.append((start, y))
            start = None
    if start is not None:
        ranges.append((start, len(row_has_ink)))

    # Qüvvətlər (a²) bəzən ayrı "sətir" kimi görünür: yaxın kiçik parçaları birləşdir
    merged = []
    for y0, y1 in ranges:
        if merged and (y0 - merged[-1][1] < 0.35 * (y1 - y0) or y1 - y0 < min_height):
            merged[-1] = (merged[-1][0], y1)
        else:
            merged.append((y0, y1))

    crops = []
    for y0, y1 in merged:
        if y1 - y0 < min_height:
            continue
        pad = max(6, (y1 - y0) // 4)
        crop = gray[max(0, y0 - pad):y1 + pad, :]
        cols = np.where(binary[max(0, y0 - pad):y1 + pad, :].any(axis=0))[0]
        if len(cols):
            crop = crop[:, max(0, cols[0] - pad):cols[-1] + pad]
        crops.append(crop)
    return crops


def read_latex(page: np.ndarray) -> list:
    """Səhifədəki hər sətri LaTeX-ə çevirir."""
    from PIL import Image

    model = _get_model()
    results = []
    for crop in line_crops(page):
        latex = model(Image.fromarray(crop)).strip()
        if latex:
            results.append(latex)
    return results
