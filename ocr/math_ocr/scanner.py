"""Kadrda kağızı və ya ekranı tapıb düz kəsmək (OpenCV).

Addımlar:
1. Kənarları tap (Canny)
2. Ən böyük 4 küncü olan formanı tap (kağız / ekran)
3. Perspektivi düzəlt: əyri tutulmuş kağız düz düzbucaqlıya çevrilir
4. Kontrastı artır (CLAHE): zəif işıqda yazı daha aydın olur
Kağız tapılmasa, bütün kadr istifadə olunur.
"""

import cv2
import numpy as np


def _order_corners(pts: np.ndarray) -> np.ndarray:
    """4 küncü bu sıraya düzür: yuxarı-sol, yuxarı-sağ, aşağı-sağ, aşağı-sol."""
    pts = pts.reshape(4, 2).astype(np.float32)
    s = pts.sum(axis=1)
    d = np.diff(pts, axis=1).ravel()
    return np.array([pts[np.argmin(s)], pts[np.argmin(d)],
                     pts[np.argmax(s)], pts[np.argmax(d)]], dtype=np.float32)


def find_document(image: np.ndarray):
    """Ən böyük açıq rəngli dördbucaqlını (kağız/ekran) tapır. Tapmasa None."""
    h, w = image.shape[:2]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)

    candidates = []
    # 1-ci üsul: açıq sahələr (ağ kağız / ağ ekran) — Otsu ilə
    _, bright = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    bright = cv2.morphologyEx(bright, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    candidates += cv2.findContours(bright, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
    # 2-ci üsul: kənarlar (Canny)
    edges = cv2.dilate(cv2.Canny(blur, 50, 150), np.ones((5, 5), np.uint8))
    candidates += cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]

    best, best_area = None, 0.15 * w * h  # kadrın ən azı 15%-i olmalıdır
    for c in candidates:
        area = cv2.contourArea(c)
        if area < best_area:
            continue
        approx = cv2.approxPolyDP(c, 0.02 * cv2.arcLength(c, True), True)
        if len(approx) == 4 and cv2.isContourConvex(approx):
            best, best_area = approx, area
        elif best is None:
            # 4 künc alınmadısa, ən kiçik düzbucaqlını götür
            box = cv2.boxPoints(cv2.minAreaRect(c)).astype(np.int32).reshape(4, 1, 2)
            best, best_area = box, area
    return best


def warp(image: np.ndarray, corners: np.ndarray) -> np.ndarray:
    """Perspektivi düzəldir: 4 küncü düz düzbucaqlıya çəkir."""
    tl, tr, br, bl = _order_corners(corners)
    width = int(max(np.linalg.norm(br - bl), np.linalg.norm(tr - tl)))
    height = int(max(np.linalg.norm(tr - br), np.linalg.norm(tl - bl)))
    dst = np.array([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]],
                   dtype=np.float32)
    matrix = cv2.getPerspectiveTransform(np.array([tl, tr, br, bl]), dst)
    return cv2.warpPerspective(image, matrix, (width, height))


def enhance(image: np.ndarray) -> np.ndarray:
    """Kontrastı artırır (CLAHE): kölgə və zəif işıqda kömək edir."""
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    l = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(l)
    return cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2BGR)


def scan(image: np.ndarray):
    """Bütün addımlar. Qaytarır: (hazır şəkil, tapılan künclər və ya None)."""
    corners = find_document(image)
    page = warp(image, corners) if corners is not None else image
    # Kənarlardan bir az kəs: çərçivə və kölgə qalmasın
    h, w = page.shape[:2]
    m = int(0.02 * min(h, w))
    page = page[m:h - m, m:w - m] if m > 0 else page
    return enhance(page), corners
