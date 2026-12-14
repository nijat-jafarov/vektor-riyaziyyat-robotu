"""Şəkildəki misalı Claude (vision) ilə oxuyub addım-addım izahla həll etmək.

Necə işləyir:
1. Şəkil JPEG-ə çevrilir və base64 ilə Claude API-yə göndərilir.
2. Claude misalı oxuyur, Azərbaycan dilində addım-addım həll edir və
   cavabı JSON formatında qaytarır.
3. Mümkün olanda cavabı SymPy ilə ayrıca yoxlayırıq (verify.py).

Lazımdır: ANTHROPIC_API_KEY mühit dəyişəni (console.anthropic.com-dan).
Python 3.8 ilə işləsin deyə SDK yox, standart urllib istifadə olunur.
"""

import base64
import json
import os
import re
import urllib.error
import urllib.request

import cv2

API_URL = "https://api.anthropic.com/v1/messages"
MODEL = os.environ.get("CLAUDE_MODEL", "claude-sonnet-5-5")

PROMPT = """Şəkildə riyaziyyat misalı və ya məsələ var. Bunları et:
1. Misalı dəqiq oxu. Oxuya bilmirsənsə, bunu açıq de, uydurma.
2. Məktəbli üçün Azərbaycan dilində, sadə dillə, addım-addım həll et.
   Hər addım bir cümlə və bir hesablama olsun.
3. Cavabı yalnız bu JSON formatında qaytar, başqa heç nə yazma:
{
  "oxundu": "misalın mətni, məs. a+b+c=4; a^2+b^2+c^2=10; a^4+b^4+c^4=?",
  "movzu": "misalın növü, məs. tənliklər sistemi, kəsrlər, faiz",
  "addimlar": ["1-ci addım ...", "2-ci addım ..."],
  "cavab": "son cavab (Azərbaycan dilində)",
  "cavab_qisa": "son cavab yalnız ASCII simvollarla, məs. 50 və ya x=4",
  "yoxlama": {
    "tenlikler": ["a+b+c-4", "a**2+b**2+c**2-10"],
    "deyisenler": ["a", "b", "c"],
    "axtarilan": "a**4+b**4+c**4"
  }
}
"yoxlama" sahəsi: misal tənlik(lər)dirsə, hər tənliyi "sol-sağ" ifadəsi kimi
Python/SymPy sintaksisi ilə yaz; sadə hesablamadırsa "tenlikler" boş olsun və
"axtarilan" ifadənin özü olsun; yoxlamaq mümkün deyilsə null yaz."""


class AISolverError(RuntimeError):
    """API ilə bağlı aydın mesajlı xəta."""


def _encode(image) -> str:
    """Şəkli JPEG + base64 edir. Böyük şəkilləri kiçildir (sürət və qiymət üçün)."""
    h, w = image.shape[:2]
    scale = 1568 / max(h, w)
    if scale < 1:
        image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 90])
    if not ok:
        raise AISolverError("Şəkil JPEG-ə çevrilmədi.")
    return base64.standard_b64encode(buf.tobytes()).decode("ascii")


def parse_reply(text: str) -> dict:
    """Claude-un cavabından JSON hissəni çıxarır."""
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        raise AISolverError("Cavabda JSON tapılmadı:\n" + text[:300])
    data = json.loads(match.group(0))
    data.setdefault("addimlar", [])
    data.setdefault("cavab", "")
    data.setdefault("cavab_qisa", data.get("cavab", ""))
    return data


def solve_image(image, timeout: int = 60) -> dict:
    """Şəkli Claude-a göndərir və nəticəni dict kimi qaytarır."""
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        raise AISolverError(
            "ANTHROPIC_API_KEY tapılmadı. PowerShell-də:\n"
            '  $env:ANTHROPIC_API_KEY = "sk-ant-..."\n'
            "və ya offline rejim üçün: --engine ocr"
        )
    body = {
        "model": MODEL,
        "max_tokens": 2000,
        "messages": [{
            "role": "user",
            "content": [
                {"type": "image",
                 "source": {"type": "base64", "media_type": "image/jpeg", "data": _encode(image)}},
                {"type": "text", "text": PROMPT},
            ],
        }],
    }
    request = urllib.request.Request(
        API_URL,
        data=json.dumps(body).encode("utf-8"),
        headers={
            "x-api-key": api_key,
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as resp:
            reply = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        detail = err.read().decode("utf-8", "replace")[:300]
        raise AISolverError(f"API xətası {err.code}: {detail}") from err
    except urllib.error.URLError as err:
        raise AISolverError(f"İnternetə qoşulmaq olmadı: {err.reason}") from err

    text = "".join(block.get("text", "") for block in reply.get("content", [])
                   if block.get("type") == "text")
    return parse_reply(text)
