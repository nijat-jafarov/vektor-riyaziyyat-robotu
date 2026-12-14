"""Test dəsti: çox misalı bir dəfəyə həll edir və dəqiqlik cədvəli çıxarır.

Bu, layihənin "Nəticələr" bölməsi üçün faktiki rəqəmləri verir.

Hazırlıq (Qəmər edir):
  1. Hər misalın şəklini çək və benchmark/sekiller/ qovluğuna qoy (01.jpg, 02.jpg, ...).
  2. benchmark/cavablar.csv faylında hər şəkil üçün növü və DÜZ cavabı yaz:
        fayl,nov,duz_cavab
        01.jpg,kesr,7/12
        02.jpg,kvadrat tenlik,"2, 3"
  3. İşlət:
        python benchmark.py                        (bütün mövcud rejimlər)
        python benchmark.py --engines local latex   (seçilmiş rejimlər)

Nəticə: results/benchmark_<tarix>.csv (hər misal) və ekranda xülasə cədvəli
(rejim və növ üzrə düz cavab faizi, orta vaxt).
"""

import argparse
import csv
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

import cv2
import sympy as sp

from math_ocr.scanner import scan

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

HERE = Path(__file__).parent
BENCH = HERE / "benchmark"
RESULTS = HERE / "results"


# ---------------- Cavabları müqayisə ----------------

_NUM = re.compile(r"-?\d+(?:[.,]\d+)?(?:\s*/\s*\d+)?")


def numbers(text: str) -> list:
    """Mətndəki ədədləri dəqiq SymPy ədədlərinə çevirir: "x = 7/12 (≈ 0.58)" → [7/12]."""
    text = re.sub(r"\(≈[^)]*\)", "", str(text))  # təxmini qiyməti at
    text = text.replace("−", "-")
    text = re.sub(r"(?<=[A-Za-z])\d+", "", text)  # x1, x2 indeksləri ədəd deyil
    out = []
    for m in _NUM.findall(text):
        try:
            out.append(sp.nsimplify(m.replace(",", ".").replace(" ", "")))
        except (sp.SympifyError, ValueError):
            pass
    return out


def is_correct(expected: str, got: str) -> bool:
    """Düz cavabdakı ədədlər modelin cavabında eyni sayda və eyni qiymətlə varmı?"""
    want, have = sorted(numbers(expected)), sorted(numbers(got))
    if not want:
        return str(expected).strip().lower() in str(got).lower()
    if len(want) != len(have):
        return False
    return all(abs(float(a - b)) < 1e-6 for a, b in zip(want, have))


# ---------------- Rejimlər ----------------

def available_engines() -> list:
    """Bu kompüterdə hansı rejimlər işləyir?"""
    engines = []
    try:
        from math_ocr.local_solver import is_running
        if is_running():
            engines.append("local")
    except Exception:  # noqa: BLE001
        pass
    try:
        import pix2tex  # noqa: F401
        engines.append("latex")
    except ImportError:
        pass
    try:
        from math_ocr.recognize import check_tesseract
        check_tesseract()
        engines.append("ocr")
    except (SystemExit, Exception):  # noqa: BLE001
        pass
    return engines


def run_one(page, engine: str) -> dict:
    from solve_math import solve_page

    start = time.perf_counter()
    try:
        data = solve_page(page, engine)
        error = ""
    except Exception as err:  # noqa: BLE001
        data, error = {}, str(err)[:200]
    data["vaxt"] = time.perf_counter() - start
    data["xeta"] = error
    return data


# ---------------- Əsas ----------------

def load_tasks() -> list:
    path = BENCH / "cavablar.csv"
    if not path.exists():
        sys.exit(f"Tapılmadı: {path}\nNümunə üçün README-yə baxın.")
    with open(path, encoding="utf-8-sig", newline="") as f:
        rows = [r for r in csv.DictReader(f) if r.get("fayl", "").strip()]
    if not rows:
        sys.exit("cavablar.csv boşdur.")
    return rows


def summarize(records: list) -> str:
    """Rejim və növ üzrə xülasə cədvəli (mətn)."""
    by_engine = defaultdict(list)
    by_type = defaultdict(list)
    for r in records:
        by_engine[r["rejim"]].append(r)
        by_type[(r["rejim"], r["nov"])].append(r)

    def pct(rows, key):
        return 100.0 * sum(1 for r in rows if r[key] == "1") / len(rows)

    lines = ["", "XÜLASƏ", "-" * 64,
             f"{'Rejim':<8}{'Misal':>7}{'Düz (AI)':>10}{'Düz (AI+SymPy)':>16}{'SymPy yoxladı':>15}{'Orta vaxt':>11}",
             "-" * 64]
    for eng, rows in by_engine.items():
        avg = sum(float(r["vaxt_san"]) for r in rows) / len(rows)
        errors = sum(1 for r in rows if r["xeta"])
        lines.append(f"{eng:<8}{len(rows):>7}{pct(rows, 'duz'):>9.1f}%{pct(rows, 'duz_ai_sympy'):>15.1f}%"
                     f"{pct(rows, 'sympy_yoxladi'):>14.1f}%{avg:>9.1f} s   xəta: {errors}")
    lines += ["", "Növ üzrə düz cavab faizi:", "-" * 64]
    for (eng, kind), rows in sorted(by_type.items()):
        lines.append(f"{eng:<8}{kind:<28}{len(rows):>4} misal{pct(rows, 'duz'):>9.1f}%")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Test dəsti üzrə dəqiqlik ölçmə")
    parser.add_argument("--engines", nargs="+", choices=["local", "latex", "ocr", "ai"],
                        help="Rejimlər (verilməsə bu kompüterdə işləyənlərin hamısı)")
    args = parser.parse_args()

    engines = args.engines or available_engines()
    if not engines:
        sys.exit("Heç bir rejim işləmir. Ollama-nı açın və ya pix2tex/Tesseract quraşdırın.")
    tasks = load_tasks()
    print(f"Misal sayı: {len(tasks)}   Rejimlər: {', '.join(engines)}")

    records = []
    for i, task in enumerate(tasks, 1):
        image = cv2.imread(str(BENCH / "sekiller" / task["fayl"].strip()))
        if image is None:
            print(f"[{i}] {task['fayl']}: şəkil açılmadı, buraxılır")
            continue
        page, _ = scan(image)
        for engine in engines:
            data = run_one(page, engine)
            got = data.get("cavab_qisa") or data.get("cavab", "")
            ok = is_correct(task["duz_cavab"], got) if not data["xeta"] else False
            sym = str(data.get("sympy") or "")
            # Birləşmiş sistem: SymPy cavab tapıbsa onun cavabı, tapmayıbsa AI-ın cavabı
            final_ok = is_correct(task["duz_cavab"], sym) if sym else ok
            records.append({
                "fayl": task["fayl"], "nov": task.get("nov", "").strip() or "?",
                "rejim": engine, "duz_cavab": task["duz_cavab"], "model_cavabi": got,
                "oxundu": data.get("oxundu", ""), "duz": "1" if ok else "0",
                "sympy_tesdiq": "1" if data.get("tesdiq") else "0",
                "sympy_cavab": sym, "sympy_yoxladi": "1" if sym else "0",
                "duz_ai_sympy": "1" if final_ok else "0",
                "vaxt_san": f"{data['vaxt']:.2f}", "xeta": data["xeta"],
            })
            mark = "✓" if ok else "✗"
            print(f"[{i}/{len(tasks)}] {task['fayl']:<10} {engine:<6} {mark}  "
                  f"gözlənilən: {task['duz_cavab']:<12} alınan: {str(got)[:30]:<30} {data['vaxt']:.1f}s")

    if not records:
        sys.exit("Heç bir misal işlənmədi.")
    RESULTS.mkdir(exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    out = RESULTS / f"benchmark_{stamp}.csv"
    with open(out, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    summary = summarize(records)
    (RESULTS / f"benchmark_{stamp}_xulase.txt").write_text(summary, encoding="utf-8")
    print(summary)
    print(f"\nHər misal: {out}")


if __name__ == "__main__":
    main()
