"""Səsli rejim: mikrofondan sual almaq və cavabı Azərbaycan dilində səsləndirmək.

Necə işləyir:
1. record()      — mikrofondan səs yazır (sounddevice, 16 kHz, mono).
2. transcribe()  — səsi Azərbaycan dilində mətnə çevirir:
                   faster-whisper quraşdırılıbsa — offline (GPU/CPU),
                   yoxsa Google nitq tanıma (internet lazımdır).
3. speak()       — mətni səsləndirir: Microsoft Edge səsi az-AZ (Banu / Babək),
                   internet yoxdursa Windows-un öz səsi (pyttsx3).
4. math_to_speech() — "x^2-5x+6=0" kimi yazını oxunaqlı sözlərə çevirir.

Quraşdırma:  pip install edge-tts sounddevice SpeechRecognition
Offline nitq tanıma üçün (istəyə görə):  pip install faster-whisper
"""

import asyncio
import ctypes
import io
import os
import re
import tempfile
import time
import wave

import numpy as np

VOICE = os.environ.get("TTS_VOICE", "az-AZ-BanuNeural")  # kişi səsi: az-AZ-BabekNeural
RATE = 16000


# ---------------- Riyazi yazını sözə çevirmək ----------------

_POWERS = {"2": "kvadratı", "3": "kubu"}


def math_to_speech(text: str) -> str:
    """'x^2-5x+6=0' → 'iks kvadratı çıxılsın beş iks üstəgəl altı bərabərdir sıfır' tipli oxunuş.

    Ədədləri rəqəm kimi saxlayırıq — səs sintezatoru onları özü düzgün oxuyur.
    """
    s = str(text)
    s = re.sub(r"\(≈[^)]*\)", "", s)                      # təxmini qiyməti oxuma
    s = s.replace("−", "-")
    s = re.sub(r"(\d)-(?=[a-zəğıöüşç])", "\\1§", s)       # "3-ü" kimi şəkilçi
    s = re.sub(r"(?<=[\w)])\s*-\s*", " çıxılsın ", s)     # a - b
    s = s.replace("-", " mənfi ").replace("§", "-")       # -4
    s = s.replace("**", "^").replace("²", "^2").replace("³", "^3")
    s = re.sub(r"sqrt\(([^()]*)\)", r" kök altında \1 ", s)
    s = s.replace("√", " kök altında ")
    s = re.sub(r"\^\(?(\d+)\)?", lambda m: " " + _POWERS.get(m.group(1), f"{m.group(1)}-ci dərəcədən") + " ", s)
    s = re.sub(r"(\d)\s*/\s*(\d)", r"\1 bölünsün \2", s)
    # "x" dəyişən kimi: 5x, x+, (x ...
    s = re.sub(r"(?<![A-Za-zəğıöüşçƏĞIÖÜŞÇ])x(?![A-Za-zəğıöüşçƏĞIÖÜŞÇ])", " iks ", s)
    s = re.sub(r"(?<![A-Za-zəğıöüşçƏĞIÖÜŞÇ])y(?![A-Za-zəğıöüşçƏĞIÖÜŞÇ])", " igrek ", s)
    words = {
        "+": " üstəgəl ", "*": " vurulsun ", "·": " vurulsun ",
        "×": " vurulsun ", "÷": " bölünsün ", "/": " bölünsün ", "=": " bərabərdir ",
        "≈": " təxminən ", "(": " mötərizə açılır ", ")": " mötərizə bağlanır ", "%": " faiz ",
        "✓": "", "⚠": "",
    }
    for sym, word in words.items():
        s = s.replace(sym, word)
    return re.sub(r"\s+", " ", s).strip()


def answer_to_speech(data: dict, with_steps: bool = True) -> str:
    """Həll məlumatından danışıq mətni düzəldir."""
    parts = []
    if with_steps:
        for i, step in enumerate(data.get("addimlar") or [], 1):
            step = re.sub(r"^\s*\d+[-–]?(ci|cı|cu|cü)?\s*addım:\s*", "", str(step))
            parts.append(f"{i}. {math_to_speech(step)}.")
    parts.append(f"Cavab: {math_to_speech(data.get('cavab', ''))}.")
    return " ".join(parts)


# ---------------- Səsləndirmə (TTS) ----------------

def _play_mp3(path: str) -> None:
    """MP3-ü Windows-un öz MCI pleyeri ilə oxudur (əlavə proqram lazım deyil)."""
    if os.name != "nt":
        print(f"(Səs faylı: {path})")
        return
    mci = ctypes.windll.winmm.mciSendStringW
    mci(f'open "{path}" type mpegvideo alias tts', None, 0, None)
    mci("play tts wait", None, 0, None)
    mci("close tts", None, 0, None)


def speak(text: str) -> None:
    """Mətni Azərbaycan dilində səsləndirir."""
    if not text.strip():
        return
    try:
        import edge_tts

        path = os.path.join(tempfile.gettempdir(), f"vektor_tts_{int(time.time() * 1000)}.mp3")
        asyncio.run(edge_tts.Communicate(text, VOICE).save(path))
        _play_mp3(path)
        try:
            os.remove(path)
        except OSError:
            pass
        return
    except Exception as err:  # noqa: BLE001 — internet yoxdursa ehtiyat variant
        print(f"(Edge səsi işləmədi: {err}; Windows səsi istifadə olunur)")
    try:
        import pyttsx3

        engine = pyttsx3.init()
        engine.say(text)
        engine.runAndWait()
    except Exception as err:  # noqa: BLE001
        print(f"(Səsləndirmə mümkün olmadı: {err})")


# ---------------- Səs yazma ----------------

def record(max_seconds: float = 20.0, silence_seconds: float = 2.5, threshold: float = 0.015) -> np.ndarray:
    """Mikrofondan yazır. Danışıq bitəndən sonra 2.5 saniyə sükut olanda dayanır (ən çox 20 san)."""
    import sounddevice as sd

    chunk = int(RATE * 0.1)
    frames, silent, started = [], 0.0, False
    with sd.InputStream(samplerate=RATE, channels=1, dtype="float32") as stream:
        start = time.time()
        while time.time() - start < max_seconds:
            data, _ = stream.read(chunk)
            frames.append(data.copy())
            level = float(np.sqrt(np.mean(data ** 2)))
            if level > threshold:
                started, silent = True, 0.0
            elif started:
                silent += 0.1
                if silent >= silence_seconds:
                    break
    return np.concatenate(frames)[:, 0] if frames else np.zeros(0, dtype="float32")


def _to_wav_bytes(audio: np.ndarray) -> bytes:
    pcm = (np.clip(audio, -1, 1) * 32767).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes(pcm.tobytes())
    return buf.getvalue()


# ---------------- Nitq tanıma (ASR) ----------------

_whisper = None


def transcribe(audio: np.ndarray) -> str:
    """Səsi Azərbaycan dilində mətnə çevirir."""
    if audio.size < RATE * 0.3:
        return ""
    global _whisper
    try:
        from faster_whisper import WhisperModel

        if _whisper is None:
            size = os.environ.get("WHISPER_MODEL", "small")
            try:
                _whisper = WhisperModel(size, device="cuda", compute_type="float16")
            except Exception:  # noqa: BLE001 — GPU yoxdursa CPU
                _whisper = WhisperModel(size, device="cpu", compute_type="int8")
        segments, _ = _whisper.transcribe(audio, language="az", beam_size=5)
        return " ".join(seg.text.strip() for seg in segments).strip()
    except ImportError:
        pass
    import speech_recognition as sr

    recognizer = sr.Recognizer()
    with sr.AudioFile(io.BytesIO(_to_wav_bytes(audio))) as source:
        data = recognizer.record(source)
    try:
        return recognizer.recognize_google(data, language="az-AZ")
    except sr.UnknownValueError:
        return ""
