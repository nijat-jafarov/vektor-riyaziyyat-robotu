"""sesler/ qovluğundakı .wav fayllarını Azərbaycan dilində mətnə çevirir (Google nitq tanıma)."""
import sys
from pathlib import Path

import speech_recognition as sr

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

folder = Path(__file__).resolve().parent.parent / "sesler"
r = sr.Recognizer()
for wav in sorted(folder.glob("*.wav")):
    parts = []
    with sr.AudioFile(str(wav)) as src:
        while True:
            audio = r.record(src, duration=15)  # 15 saniyəlik hissələr
            if not audio.frame_data:
                break
            try:
                parts.append(r.recognize_google(audio, language="az-AZ"))
            except sr.UnknownValueError:
                parts.append("[...]")
    text = " ".join(parts)
    wav.with_suffix(".txt").write_text(text, encoding="utf-8")
    print(f"{wav.name}: {text}")
