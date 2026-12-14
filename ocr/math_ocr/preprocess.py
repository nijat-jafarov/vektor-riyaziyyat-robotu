"""Şəkli OCR üçün hazırlamaq (OpenCV).

Addımlar:
1. Boz rəngə çevirmək
2. Böyütmək (kiçik yazı daha yaxşı oxunsun)
3. Səs-küyü azaltmaq (blur)
4. Qara-ağ etmək (threshold)
5. Əyriliyi düzəltmək (deskew)
6. Sətirlərə bölmək (hər sətirdə bir misal)
"""

import cv2
import numpy as np


def to_binary(image: np.ndarray) -> np.ndarray:
    """Şəkli ağ fon üzərində qara yazıya çevirir."""
    # 1) Boz rəng: rənglər OCR üçün lazım deyil
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image

    # 2) 2 dəfə böyüt: Tesseract kiçik yazını pis oxuyur
    gray = cv2.resize(gray, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)

    # 3) Yüngül blur: kağız və kamera səs-küyünü azaldır
    gray = cv2.GaussianBlur(gray, (3, 3), 0)

    # 4) Otsu threshold: ən yaxşı sərhədi özü tapır
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # Fon qaradırsa (məs. lövhə), tərsinə çevir
    if np.mean(binary) < 127:
        binary = cv2.bitwise_not(binary)

    # Kiçik nöqtələri (səs-küy) sil: median filtr tək pikselləri yox edir
    binary = cv2.medianBlur(binary, 3)
    return binary


def deskew(binary: np.ndarray) -> np.ndarray:
    """Yazı bir az əyridirsə, düzəldir."""
    # Yazı piksellərinin koordinatları (yazı qaradır, ona görə tərs edirik)
    # (x, y) sırası ilə: np.where (sətir, sütun) qaytarır, ona görə tərsinə çeviririk
    coords = np.column_stack(np.where(binary < 128))[:, ::-1]
    if len(coords) < 50:
        return binary
    angle = cv2.minAreaRect(coords.astype(np.float32))[-1]
    # OpenCV bucağı müxtəlif aralıqda qaytara bilir, onu -45..45-ə gətiririk
    if angle > 45:
        angle -= 90
    elif angle < -45:
        angle += 90
    if abs(angle) < 0.5 or abs(angle) > 15:  # çox kiçik və ya şübhəli bucaq: toxunma
        return binary
    h, w = binary.shape
    matrix = cv2.getRotationMatrix2D((w // 2, h // 2), angle, 1.0)
    return cv2.warpAffine(binary, matrix, (w, h), flags=cv2.INTER_CUBIC,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=255)


def split_lines(binary: np.ndarray, min_height: int = 15) -> list:
    """Şəkli sətirlərə bölür: hər sətir ayrı misal kimi oxunur."""
    ink = (binary < 128).astype(np.uint8)
    # Hər sətirdə neçə qara piksel var (horizontal proyeksiya)
    row_sum = ink.sum(axis=1)
    is_text = row_sum > max(2, 0.002 * binary.shape[1])

    lines, start = [], None
    for y, has_text in enumerate(is_text):
        if has_text and start is None:
            start = y
        elif not has_text and start is not None:
            if y - start >= min_height:
                lines.append((start, y))
            start = None
    if start is not None and binary.shape[0] - start >= min_height:
        lines.append((start, binary.shape[0]))

    crops = []
    for y0, y1 in lines:
        pad = 10
        crop = binary[max(0, y0 - pad):min(binary.shape[0], y1 + pad), :]
        # Sağ və soldakı boş yerləri kəs
        cols = np.where((crop < 128).any(axis=0))[0]
        if len(cols) == 0:
            continue
        x0, x1 = max(0, cols[0] - pad), min(crop.shape[1], cols[-1] + pad)
        crop = cv2.copyMakeBorder(crop[:, x0:x1], 20, 20, 20, 20,
                                  cv2.BORDER_CONSTANT, value=255)
        crops.append(crop)
    return crops


def prepare(image: np.ndarray) -> list:
    """Bütün addımlar: şəkil → sətir şəkillərinin siyahısı."""
    return split_lines(deskew(to_binary(image)))
