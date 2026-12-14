"""Kameradakı misalı və ya MƏSƏLƏNİ (sözlə yazılmış tapşırığı) lokal AI modeli ilə həll etmək.

Model öz kompüterinizdə işləyir (Ollama proqramı ilə) — API açarı, pul, internet lazım deyil.
Model: Qwen3-VL — şəkli "görən" və riyaziyyatı yaxşı bilən açıq model.

Necə işləyir:
1. Şəkil base64 ilə Ollama-ya göndərilir (http://localhost:11434).
2. Model mətni oxuyur, addım-addım həll edir, JSON qaytarır (Claude rejimi ilə eyni format).
3. solve_math.py cavabı SymPy ilə ayrıca yoxlayır.

Quraşdırma (bir dəfə):
    winget install Ollama.Ollama
    ollama pull qwen3-vl:4b        (3.3 GB; güclü GPU-da: qwen3-vl:8b)
Modeli dəyişmək:  $env:OLLAMA_MODEL = "qwen3-vl:8b"
"""

import json
import os
import urllib.error
import urllib.request

import base64

import cv2

from .ai_solver import PROMPT, AISolverError, parse_reply

OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434")
MODEL = os.environ.get("OLLAMA_MODEL", "qwen3-vl:4b")

EXTRA = """
Vacib: yalnız JSON qaytar. "addimlar" Azərbaycan dilində olsun.
Məsələ sözlə yazılıbsa: əvvəl nə verildiyini və nə tapılmalı olduğunu yaz,
sonra tənlik qur, sonra həll et."""


def is_running() -> bool:
    """Ollama işləyirmi? (1 saniyəlik yoxlama)"""
    try:
        with urllib.request.urlopen(OLLAMA_URL + "/api/tags", timeout=1):
            return True
    except Exception:  # noqa: BLE001
        return False


def _encode_small(image, max_side: int = 1024) -> str:
    """Şəkli kiçildib JPEG+base64 edir: az şəkil tokeni = daha sürətli cavab."""
    h, w = image.shape[:2]
    scale = max_side / max(h, w)
    if scale < 1:
        image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 90])
    if not ok:
        raise AISolverError("Şəkil JPEG-ə çevrilmədi.")
    return base64.standard_b64encode(buf.tobytes()).decode("ascii")


def _post(body: dict, timeout: int) -> dict:
    request = urllib.request.Request(
        OLLAMA_URL + "/api/chat",
        data=json.dumps(body).encode("utf-8"),
        headers={"content-type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


TEXT_PROMPT = PROMPT.replace("Şəkildə riyaziyyat misalı və ya məsələ var.",
                             "Şagird riyaziyyat sualını səslə verdi; nitq tanıma onu belə yazdı:\n«{q}»\n"
                             "Nitq tanıma səhv edə bilər (məs. \"iks kvadrat\" = x^2, \"çıxılsın\" = −).\n"
                             "VACİB: sualda olmayan ədəd, tənlik və ya şərt ƏLAVƏ ETMƏ. Sual yarımçıqdırsa və ya "
                             "həll üçün məlumat çatmırsa, həll etmə: \"cavab\" sahəsində nəyin çatışmadığını "
                             "yaz və sualı tam təkrarlamağı xahiş et, \"yoxlama\" null olsun.")


def solve_image(image, timeout: int = 300) -> dict:
    """Şəkli lokal modelə göndərir."""
    return _ask({"role": "user", "content": PROMPT + EXTRA, "images": [_encode_small(image)]}, timeout)


def solve_text(question: str, timeout: int = 300) -> dict:
    """Səslə verilmiş (mətnə çevrilmiş) sualı həll edir."""
    return _ask({"role": "user", "content": TEXT_PROMPT.replace("{q}", question) + EXTRA}, timeout)


def _ask(user_message: dict, timeout: int) -> dict:
    """Ollama-ya bir sorğu göndərir və JSON cavabı qaytarır."""
    if not is_running():
        raise AISolverError(
            "Ollama işləmir. Quraşdırın və modeli yükləyin:\n"
            "  winget install Ollama.Ollama\n"
            f"  ollama pull {MODEL}\n"
            "Sonra Ollama proqramını açın və yenidən cəhd edin."
        )
    body = {
        "model": MODEL,
        "stream": False,
        "think": False,      # "düşünmə" rejimini söndürür: cavab dəfələrlə sürətli olur
        "format": "json",    # modeli düzgün JSON yazmağa məcbur edir
        "keep_alive": "30m",  # model 30 dəq yaddaşda qalır: növbəti suallarda yükləmə vaxtı olmur
        "messages": [user_message],
        # num_ctx 4096: bütün model GPU-ya sığır (8192-də bir hissəsi CPU-ya düşürdü)
        # "thinking" modellər əvvəl uzun düşünür — onlara daha çox token lazımdır
        "options": {"temperature": 0.2, "num_ctx": 4096 if "instruct" in MODEL else 6144,
                    "num_predict": 1500 if "instruct" in MODEL else 4000},
    }
    if "instruct" not in MODEL:
        # "Düşünən" modeldə düşünmə hissəsini boş verib birbaşa cavaba keçiririk
        body["messages"].append({"role": "assistant", "content": "<think>\n\n</think>\n\n"})
        body.pop("format")  # prefill ilə json formatı birlikdə işləməyə bilər
    try:
        try:
            reply = _post(body, timeout)
        except urllib.error.HTTPError as err:
            # Bəzi modellər "think" parametrini tanımır — onsuz yenidən cəhd et
            if err.code == 400 and "think" in err.read().decode("utf-8", "replace").lower():
                body.pop("think")
                reply = _post(body, timeout)
            else:
                raise
    except urllib.error.HTTPError as err:
        detail = err.read().decode("utf-8", "replace")[:300]
        if "not found" in detail:
            detail += f"\nModeli yükləyin: ollama pull {MODEL}"
        raise AISolverError(f"Ollama xətası {err.code}: {detail}") from err
    except (urllib.error.URLError, TimeoutError) as err:
        raise AISolverError(f"Ollama cavab vermədi: {err}") from err

    message = reply.get("message", {})
    text = message.get("content", "")
    if not text.strip():
        raise AISolverError(
            "Model cavabı bitirmədi (çox uzun düşündü). Sürətli model üçün:\n"
            "  ollama pull qwen3-vl:4b-instruct\n"
            '  $env:OLLAMA_MODEL = "qwen3-vl:4b-instruct"')
    return parse_reply(text)
