"""Şəkildəki və ya kameradakı riyaziyyat misallarını həll edir və addım-addım izah verir.

Rejimlər (engine):
  local — LOKAL AI (Ollama + Qwen3-VL): misal və sözlə yazılmış MƏSƏLƏLƏR,
        addım-addım izah, SymPy yoxlaması. Pulsuz, API açarı lazım deyil.
  latex — offline, izahlı: pix2tex düsturları oxuyur (qüvvət, kəsr, kök, sistem),
        SymPy həll edir, hazır şablonlarla addım-addım izah yazır. İnternet lazım deyil.
  ai  — Claude vision: istənilən misalı oxuyur (qüvvət, kəsr, sistem, məsələ),
        addım-addım izah verir, cavab SymPy ilə yoxlanılır. İnternet və API açarı lazımdır.
  ocr — offline: Tesseract + SymPy. Yalnız sadə, çap olunmuş misallar, izahsız.

İstifadə:
    python solve_math.py --image samples/misallar.png
    python solve_math.py --camera                  (SPACE = həll et, Q = çıx)
    python solve_math.py --camera --engine local   (məsələlər üçün, Ollama lazımdır)
    python solve_math.py --camera --engine latex   (internetsiz, izahlı)
    python solve_math.py --text "x^2-5x+6=0"       (kamerasız yoxlama)
"""

import argparse
import os
import sys
import textwrap
import threading
import time
from pathlib import Path

import cv2

from math_ocr.scanner import find_document, scan

# Windows terminalında ə, ş, ğ düzgün görünsün
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

RESULTS = Path(__file__).parent / "results"


# ---------------- Həll etmə ----------------

def solve_ai(page) -> dict:
    """Claude ilə həll + SymPy yoxlaması."""
    from math_ocr.ai_solver import solve_image
    from math_ocr.verify import check, same_answer

    data = solve_image(page)
    checked = check(data.get("yoxlama"))
    data["sympy"] = checked
    data["tesdiq"] = same_answer(checked, data.get("cavab_qisa", ""))
    return data


def sympy_from_text(text: str) -> str:
    """Model "yoxlama" verməyəndə: oxunmuş mətni SymPy özü həll edir (müstəqil yoxlama)."""
    import re as _re

    from math_ocr.latex_to_sympy import parse_problem
    from math_ocr.steps import explain

    text = _re.sub(r"^[^\d:=()]*[a-zA-Zəğıöüşç][^\d:=()]*:\s*", "", str(text))  # "Tənliyi həll edin:" sözlərini at
    text = _re.sub(r"√\s*\(?(\d+)\)?", r"sqrt(\1)", text)
    text = text.replace("·", "*").replace("×", "*").replace("²", "^2").replace("³", "^3")
    text = _re.sub(r"(?<=\d)\s*\.\s*(?=\d+/)", "*", text)  # "2/5 . 15/4" → vurma
    text = _re.sub(r"(\d+)\s*/\s*(\d+)", r"(\1/\2)", text)  # kəsr bir bütöv: 7/8 : 7/16 = (7/8)/(7/16)
    if _re.search(r"[a-zəğıöüşç]{4,}", text.replace("sqrt", "")):  # sözlü məsələdirsə, keç
        return ""
    lines = [ln for ln in _re.split(r";|\n|(?<=\d)\s+(?=[a-z]\s*[+\-=])", text) if ln.strip()]
    try:
        result = explain(parse_problem(lines))
        return str(result.get("cavab", ""))
    except Exception:  # noqa: BLE001
        return ""


def solve_local(page) -> dict:
    """Lokal AI (Ollama) ilə həll + SymPy yoxlaması."""
    from math_ocr.local_solver import solve_image
    from math_ocr.verify import check, same_answer

    data = solve_image(page)
    # Əvvəl SymPy oxunmuş misalı özü həll edir (modeldən asılı olmayan yoxlama),
    # alınmasa modelin verdiyi "yoxlama" tənlikləri istifadə olunur
    checked = sympy_from_text(data.get("oxundu", "")) or check(data.get("yoxlama"))
    data["sympy"] = checked
    data["tesdiq"] = same_answer(checked, data.get("cavab_qisa", ""))
    return data


def solve_spoken(question: str) -> dict:
    """Səslə verilmiş sualı lokal AI ilə həll edir + SymPy yoxlaması."""
    from math_ocr.local_solver import solve_text
    from math_ocr.verify import check, same_answer

    data = solve_text(question)
    checked = check(data.get("yoxlama"))
    data["sympy"] = checked
    data["tesdiq"] = same_answer(checked, data.get("cavab_qisa", ""))
    data.setdefault("oxundu", question)
    return data


def say_result(data: dict) -> None:
    """Cavabı səsləndirir (səsli rejim açıqdırsa)."""
    from math_ocr.voice import answer_to_speech, speak
    speak(answer_to_speech(data))


def listen() -> str:
    """Mikrofondan sualı dinləyib mətnə çevirir."""
    from math_ocr.voice import record, transcribe
    print("\n🎤 Dinləyirəm... sualı deyin (danışıq bitəndə özü dayanır)")
    text = transcribe(record())
    print(f"Eşidildi: {text or '(heç nə tanınmadı)'}")
    return text


def solve_ocr(page) -> dict:
    """Offline: Tesseract + SymPy (izahsız)."""
    from math_ocr.preprocess import prepare
    from math_ocr.recognize import check_tesseract, read_line
    from math_ocr.solver import solve

    check_tesseract()
    lines = [read_line(img) for img in prepare(page)]
    lines = [t for t in lines if t]
    return {"oxundu": "; ".join(lines), "movzu": "offline OCR", "addimlar": [],
            "cavab": " | ".join(f"{t} -> {solve(t)}" for t in lines) or "Oxuna bilmədi",
            "cavab_qisa": " | ".join(solve(t) for t in lines) or "?"}


def solve_latex_lines(lines: list) -> dict:
    """LaTeX sətirlərini həll edir (pix2tex-dən və ya --text-dən gəlir)."""
    from math_ocr.latex_to_sympy import parse_problem
    from math_ocr.steps import explain

    problem = parse_problem(lines)
    data = explain(problem)
    data["oxundu"] = "; ".join(lines)
    data["cavab_qisa"] = data["cavab"]
    return data


def solve_latex(page) -> dict:
    """Offline, izahlı: pix2tex + SymPy."""
    from math_ocr.latex_ocr import read_latex

    lines = read_latex(page)
    if not lines:
        return {"oxundu": "", "addimlar": [], "cavab": "Oxuna bilmədi", "cavab_qisa": "?"}
    try:
        return solve_latex_lines(lines)
    except Exception as err:  # noqa: BLE001
        return {"oxundu": "; ".join(lines), "addimlar": [],
                "cavab": f"Oxundu, amma həll edilmədi ({err})", "cavab_qisa": "?"}


def solve_page(page, engine: str) -> dict:
    if engine == "ai":
        return solve_ai(page)
    if engine == "local":
        return solve_local(page)
    if engine == "latex":
        return solve_latex(page)
    return solve_ocr(page)


def print_result(data: dict) -> None:
    """Nəticəni terminalda addım-addım göstərir."""
    print("\n" + "=" * 60)
    print(f"Oxundu : {data.get('oxundu', '')}")
    if data.get("movzu"):
        print(f"Mövzu  : {data['movzu']}")
    steps = data.get("addimlar") or []
    if steps:
        print("\nHəll:")
        for i, step in enumerate(steps, start=1):
            wrapped = textwrap.fill(str(step), width=76, subsequent_indent="     ")
            print(f"  {i}. {wrapped}")
    print(f"\nCavab  : {data.get('cavab', '')}")
    if "sympy" in data:
        if data.get("tesdiq"):
            print(f"Yoxlama: ✓ SymPy də eyni cavabı tapdı ({data['sympy']})")
        elif data.get("sympy"):
            print(f"Yoxlama: ⚠ SymPy fərqli cavab tapdı: {data['sympy']} — misalı yenidən yoxlayın")
        else:
            print("Yoxlama: SymPy ilə yoxlamaq mümkün olmadı")
    print("=" * 60)


def save(page, data: dict) -> None:
    """Hər həlli results/ qovluğuna yazır (şəkil + mətn). Səsli sualda şəkil olmur."""
    RESULTS.mkdir(exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    if page is not None and getattr(page, "size", 0):
        cv2.imwrite(str(RESULTS / f"{stamp}.jpg"), page)
    lines = [f"Oxundu: {data.get('oxundu', '')}"]
    lines += [f"{i}. {s}" for i, s in enumerate(data.get("addimlar") or [], 1)]
    lines += [f"Cavab: {data.get('cavab', '')}", f"SymPy: {data.get('sympy', '')}"]
    (RESULTS / f"{stamp}.txt").write_text("\n".join(lines), encoding="utf-8")


# ---------------- Şəkil rejimi ----------------

def run_image(path: str, engine: str, show: bool) -> None:
    image = cv2.imread(path)
    if image is None:
        sys.exit(f"Şəkil açılmadı: {path}")
    page, _ = scan(image)
    if show:
        cv2.imshow("Kesilmis sehife", page)
        cv2.waitKey(1)
    data = solve_page(page, engine)
    print_result(data)
    save(page, data)
    if show:
        panel = _panel(data)
        if panel is not None:
            cv2.imshow("Izah", panel)
        print("Pəncərəni bağlamaq üçün istənilən düyməni basın.")
        cv2.waitKey(0)
        cv2.destroyAllWindows()


# ---------------- Kamera rejimi ----------------

def _panel(data: dict):
    """Addım-addım izah pəncərəsi üçün şəkil (Pillow yoxdursa None)."""
    try:
        from math_ocr.panel import render_panel
        return render_panel(data)
    except Exception as err:  # noqa: BLE001
        print(f"(İzah pəncərəsi göstərilmədi: {err})")
        return None


def _overlay(frame, text: str, color) -> None:
    """Kadrın aşağısında qara zolaq üstündə yazı (OpenCV ə/ş yaza bilmir — ASCII)."""
    safe = text.encode("ascii", "replace").decode("ascii")[:60]
    h, w = frame.shape[:2]
    cv2.rectangle(frame, (0, h - 50), (w, h), (0, 0, 0), -1)
    cv2.putText(frame, safe, (10, h - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2, cv2.LINE_AA)


def run_camera(index: int, engine: str, voice: bool = False, record: bool = False) -> None:
    cap = cv2.VideoCapture(index)
    if not cap.isOpened():
        sys.exit(f"Kamera açılmadı (index={index}).")
    print("Kağızı kameraya tutun. Yaşıl çərçivə görünəndə SPACE basın.  Q = çıx")
    if voice:
        print("Səsli rejim: V = səslə sual ver, cavab səsləndiriləcək")

    state = {"busy": False, "status": "SPACE: hell et   Q: cix", "color": (255, 255, 255), "panel": None}

    def worker(page=None):
        try:
            if page is None:  # səsli sual
                state["status"] = "Dinleyirem..."
                question = listen()
                if not question:
                    state.update(status="Ses tanınmadı - yeniden V", color=(0, 0, 255))
                    return
                state["status"] = "Hell edilir..."
                data = solve_spoken(question)
            else:
                data = solve_page(page, engine)
            print_result(data)
            save(page, data)
            mark = " (OK)" if data.get("tesdiq") else ""
            state["panel"] = _panel(data)
            state.update(status=f"Cavab: {data.get('cavab_qisa', '?')}{mark}", color=(0, 255, 0))
            if voice:
                say_result(data)
        except Exception as err:  # noqa: BLE001
            print(f"\nXəta: {err}")
            state.update(status="Xeta - terminala baxin", color=(0, 0, 255))
        finally:
            state["busy"] = False

    writer = None
    if record:  # video sübutu: ekranda görünən hər şey MP4-ə yazılır
        RESULTS.mkdir(exist_ok=True)
        video_path = RESULTS / f"video_{time.strftime('%Y%m%d_%H%M%S')}.mp4"
        print(f"Video yazılır: {video_path}")

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        view = frame.copy()
        # Real vaxtda kağızı axtar və yaşıl çərçivə ilə göstər
        corners = find_document(frame)
        if corners is not None:
            cv2.polylines(view, [corners.reshape(-1, 1, 2)], True, (0, 255, 0), 3)
        _overlay(view, state["status"] if state["busy"] and state["status"].startswith("Dinl")
                 else ("Hell edilir..." if state["busy"] else state["status"]),
                 (0, 255, 255) if state["busy"] else state["color"])
        if record:
            cv2.putText(view, time.strftime("%d.%m.%Y %H:%M:%S") + "  REC", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            if writer is None:
                h, w = view.shape[:2]
                writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), 20, (w, h))
            writer.write(view)
        cv2.imshow("Riyaziyyat robotu - SPACE: hell et, Q: cix", view)
        if state["panel"] is not None:
            # imshow yalnız əsas thread-də çağırılmalıdır
            cv2.imshow("Izah", state["panel"])
            state["panel"] = None

        key = cv2.waitKey(1) & 0xFF
        if key == ord(" ") and not state["busy"]:
            page, _ = scan(frame)
            cv2.imshow("Gonderilen sehife", page)
            state["busy"] = True
            # Ayrı thread: həll gedəndə video donmasın
            threading.Thread(target=worker, args=(page,), daemon=True).start()
        elif key == ord("v") and voice and not state["busy"]:
            state["busy"] = True
            threading.Thread(target=worker, daemon=True).start()
        elif key in (ord("q"), 27):
            break
    cap.release()
    if writer is not None:
        writer.release()
        print(f"Video saxlanıldı: {video_path}")
    cv2.destroyAllWindows()


def run_voice() -> None:
    """Yalnız səsli rejim: Enter basın, sualı deyin, cavabı eşidin."""
    print("Səsli rejim. Enter basın və sualı deyin.  q + Enter = çıx")
    while True:
        if input("\n[Enter] ").strip().lower() == "q":
            break
        question = listen()
        if not question:
            continue
        try:
            data = solve_spoken(question)
        except Exception as err:  # noqa: BLE001
            print(f"Xəta: {err}")
            continue
        print_result(data)
        save_panel = _panel(data)
        if save_panel is not None:
            cv2.imshow("Izah", save_panel)
            cv2.waitKey(1)
        say_result(data)


def main() -> None:
    parser = argparse.ArgumentParser(description="Riyaziyyat misallarını həll edən robot skripti")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--image", help="Şəkil faylının yolu")
    group.add_argument("--camera", nargs="?", const=0, type=int, help="Kamera nömrəsi (standart: 0)")
    group.add_argument("--listen", action="store_true", help="Yalnız səsli rejim (mikrofon)")
    group.add_argument("--text", nargs="+", help='Misalı yazı ilə ver, məs. "2x+3=11" (hər sətir ayrıca)')
    parser.add_argument("--engine", choices=["ai", "local", "latex", "ocr"], default=None,
                        help="ai = Claude, local = Ollama (məsələlər), latex = offline düstur, "
                             "ocr = sadə offline. Verilməsə avtomatik seçilir.")
    parser.add_argument("--show", action="store_true", help="Kəsilmiş səhifəni göstər")
    parser.add_argument("--voice", action="store_true", help="Cavabı səsləndir, kamerada V = səsli sual")
    parser.add_argument("--record", action="store_true", help="Kamera görüntüsünü MP4 video kimi yaz (sübut üçün)")
    args = parser.parse_args()

    if args.text:
        print_result(solve_latex_lines(args.text))
        return
    if args.listen:
        run_voice()
        return

    if args.engine is None:
        from math_ocr.local_solver import is_running
        if os.environ.get("ANTHROPIC_API_KEY"):
            args.engine = "ai"
        elif is_running():
            args.engine = "local"
        else:
            args.engine = "latex"

    print(f"Rejim: {args.engine}")
    if args.engine == "ocr":
        print("Qeyd: ocr rejimi yalnız sadə misalları oxuyur və izah vermir. "
              "İzahlı offline rejim: --engine latex")
    try:
        if args.image:
            run_image(args.image, args.engine, args.show)
        else:
            run_camera(args.camera, args.engine, args.voice, args.record)
    except Exception as err:  # noqa: BLE001
        sys.exit(f"Xəta: {err}")


if __name__ == "__main__":
    main()
