"""Sətir şəklindən mətni oxumaq (Tesseract OCR)."""

import os
import shutil

import pytesseract

# Tesseract harada olduğunu tapmaq:
# 1) TESSERACT_CMD mühit dəyişəni verilibsə, onu götür
# 2) PATH-da varsa, onu götür
# 3) Windows-un standart quraşdırma yerlərinə bax
_CANDIDATES = [
    os.environ.get("TESSERACT_CMD", ""),
    r"C:\Program Files\Tesseract-OCR\tesseract.exe",
    r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
    os.path.expandvars(r"%LOCALAPPDATA%\Programs\Tesseract-OCR\tesseract.exe"),
]
if not shutil.which("tesseract"):
    for path in _CANDIDATES:
        if path and os.path.exists(path):
            pytesseract.pytesseract.tesseract_cmd = path
            break


def check_tesseract() -> None:
    """Tesseract quraşdırılmayıbsa, aydın mesaj verib dayandırır."""
    try:
        pytesseract.get_tesseract_version()
    except pytesseract.TesseractNotFoundError:
        raise SystemExit(
            "Tesseract OCR tapılmadı.\n"
            "Quraşdırmaq üçün:  winget install -e --id UB-Mannheim.TesseractOCR\n"
            "və ya: https://github.com/UB-Mannheim/tesseract/wiki\n"
            "Sonra terminalı bağlayıb yenidən açın."
        )

# Yalnız riyazi simvolları oxusun: hərf və başqa simvollarla qarışmasın
_ALLOWED = "0123456789+-*/=()x.,:÷×"
# --psm 7: şəkildə tək bir sətir var
_CONFIG = f"--psm 7 -c tessedit_char_whitelist={_ALLOWED}"


def read_line(line_image) -> str:
    """Bir sətir şəklini mətnə çevirir."""
    text = pytesseract.image_to_string(line_image, config=_CONFIG)
    return text.strip()
