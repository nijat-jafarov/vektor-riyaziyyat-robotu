"""Dərslik köməkçisi — brauzerdə açılan interfeys (http://localhost:8765).

İşə salmaq:  python tutor/server.py   (və ya derslik_komekcisi.bat)

Əlavə paket: pip install pypdf
Model: Ollama (ocr/math_ocr/local_solver.py ilə eyni model).
"""

import base64
import json
import sys
import time
import urllib.parse
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "ocr"))
sys.path.insert(0, str(HERE))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from library import Library  # noqa: E402
from math_ocr.ai_solver import AISolverError  # noqa: E402
from math_ocr.local_solver import _ask, _encode_small  # noqa: E402
from math_ocr.verify import check, same_answer  # noqa: E402

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

PORT = 8765
LIB = Library()

TUTOR_PROMPT = """Sən Azərbaycan məktəbləri üçün riyaziyyat müəllimisən ({grade}-ci sinif səviyyəsi).
Aşağıda dərslikdən tapılmış parçalar var. İzahı bu parçalardakı üsula və terminlərə uyğun ver.
Parçalar sual ilə əlaqəli deyilsə, onlara əsaslanma və "menbe" boş olsun.

DƏRSLİKDƏN PARÇALAR:
{context}

ŞAGİRDİN SUALI: {question}

Qaydalar: sualda olmayan ədəd və ya şərt əlavə etmə. Sadə dillə, addım-addım izah et.
Yalnız bu JSON-u qaytar:
{{"oxundu": "sual", "movzu": "mövzu", "addimlar": ["...", "..."], "cavab": "son cavab",
 "cavab_qisa": "ASCII cavab, məs. x=4", "menbe": ["kitab adı, səh. N"],
 "yoxlama": {{"tenlikler": ["sol-sag"], "deyisenler": ["x"], "axtarilan": "ifadə"}} }}
"yoxlama": tənlikdirsə SymPy sintaksisi ilə, sadə hesabdırsa "axtarilan" ifadənin özü, mümkün deyilsə null."""


def answer(question: str, grade: int, image_b64: str = "") -> dict:
    """Sualı kitabxanadan tapılan parçalarla birlikdə modelə verir."""
    started = time.perf_counter()
    image = None
    if image_b64:
        raw = base64.b64decode(image_b64.split(",")[-1])
        image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    hits = LIB.search(question or "riyaziyyat misal", grade=grade, k=3) if question else []
    context = "\n\n".join(f"[{h['book_name']}, səh. {h['page']}]\n{h['text']}" for h in hits) or "(tapılmadı)"
    text = TUTOR_PROMPT.format(grade=grade or "5-11", context=context,
                               question=question or "Şəkildəki misalı/məsələni həll et.")
    message = {"role": "user", "content": text}
    if image is not None:
        message["images"] = [_encode_small(image)]
    data = _ask(message, 300)
    checked = check(data.get("yoxlama"))
    data["sympy"], data["tesdiq"] = checked, same_answer(checked, data.get("cavab_qisa", ""))
    data["parcalar"] = [{"kitab": h["book_name"], "sehife": h["page"], "xal": h["score"],
                         "metn": h["text"][:300]} for h in hits]
    data["vaxt"] = round(time.perf_counter() - started, 1)
    return data


def tts_mp3(text: str) -> bytes:
    import asyncio
    import io

    import edge_tts
    from math_ocr.voice import VOICE, math_to_speech

    async def run():
        buf = io.BytesIO()
        async for chunk in edge_tts.Communicate(math_to_speech(text), VOICE).stream():
            if chunk["type"] == "audio":
                buf.write(chunk["data"])
        return buf.getvalue()
    return asyncio.run(run())


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):  # terminalı səs-küydən qoru
        pass

    def _send(self, code: int, body, ctype="application/json; charset=utf-8"):
        if not isinstance(body, (bytes, bytearray)):
            body = json.dumps(body, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _body(self) -> bytes:
        return self.rfile.read(int(self.headers.get("Content-Length", 0)))

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            self._send(200, (HERE / "index.html").read_bytes(), "text/html; charset=utf-8")
        elif self.path == "/books":
            self._send(200, {"books": LIB.books, "chunks": len(LIB.chunks)})
        else:
            self._send(404, {"error": "tapılmadı"})

    def do_POST(self):
        try:
            if self.path.startswith("/upload"):
                q = urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query)
                name = q.get("name", ["kitab.pdf"])[0]
                grade = int(q.get("grade", ["5"])[0])
                book = LIB.add_pdf(self._body(), name, grade)
                print(f"Əlavə olundu: {name} ({grade}-ci sinif) — {book['text_pages']}/{book['pages']} "
                      f"səhifədə mətn, {book['chunks']} parça")
                self._send(200, book)
            elif self.path == "/ask":
                req = json.loads(self._body())
                print(f"Sual ({req.get('grade')}-ci sinif): {req.get('question', '')[:80]}")
                self._send(200, answer(req.get("question", "").strip(), int(req.get("grade") or 0),
                                       req.get("image", "")))
            elif self.path == "/search":
                req = json.loads(self._body())
                self._send(200, {"hits": LIB.search(req.get("question", ""), int(req.get("grade") or 0), k=5)})
            elif self.path == "/tts":
                self._send(200, tts_mp3(json.loads(self._body()).get("text", "")), "audio/mpeg")
            elif self.path.startswith("/delete/"):
                LIB.remove(self.path.rsplit("/", 1)[-1])
                self._send(200, {"ok": True})
            else:
                self._send(404, {"error": "tapılmadı"})
        except AISolverError as err:
            self._send(503, {"error": str(err)})
        except Exception as err:  # noqa: BLE001
            self._send(500, {"error": f"{type(err).__name__}: {err}"})


def main():
    server = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    url = f"http://localhost:{PORT}"
    print(f"Dərslik köməkçisi işləyir: {url}   (dayandırmaq üçün Ctrl+C)")
    print(f"Kitabxanada: {len(LIB.books)} kitab, {len(LIB.chunks)} parça")
    if "--no-browser" not in sys.argv:
        webbrowser.open(url)
    server.serve_forever()


if __name__ == "__main__":
    main()
