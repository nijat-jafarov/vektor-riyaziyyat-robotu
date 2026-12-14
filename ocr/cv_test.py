"""Computer vision sınağı: sistem real kamera şəraitində nə qədər dayanıqlıdır?

Hər test şəklini (benchmark/sekiller) "masa üstündə telefon/kağız" kimi kadra yerləşdiririk
və real həyatdakı problemləri süni yaradırıq:
  1. Təmiz           — düz, yaxşı işıq (müqayisə üçün baza)
  2. Perspektiv       — telefon əyri tutulub
  3. Fırlanma 15°     — kağız çəp qoyulub
  4. Zəif işıq        — qaranlıq otaq
  5. Bulanıq          — kamera fokuslanmayıb / əl titrəyir
  6. Kölgə            — səhifənin yarısında kölgə
  7. Uzaq məsafə      — səhifə kadrda kiçikdir

Hər şərtdə 2 şey ölçülür:
  a) Səhifə tapıldımı? (scanner.find_document — tapılan künclər əsl künclərə yaxındırmı)
  b) Cavab düzdürmü? (lokal AI + SymPy) və neçə saniyə çəkdi

İşə salmaq:  python cv_test.py            (bütün şərtlər, ~30 dəq)
             python cv_test.py --quick    (hər şərtdə 5 misal, ~8 dəq)
Nəticə: results/cv_<tarix>.csv, results/cv_<tarix>_xulase.txt, results/cv_numune_<tarix>.jpg
"""

import argparse
import csv
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from benchmark import is_correct, load_tasks
from math_ocr.scanner import find_document, scan, _order_corners

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

HERE = Path(__file__).parent
RESULTS = HERE / "results"
FRAME_W, FRAME_H = 1280, 720  # adi web-kamera kadrı


def _background(rng) -> np.ndarray:
    """Masa səthi: rəng keçidi + toxuma (taxta/parça kimi)."""
    base = np.array(rng.integers(60, 140, 3), dtype=np.float32)
    grad = np.linspace(0.75, 1.15, FRAME_W, dtype=np.float32)[None, :, None]
    noise = rng.normal(0, 9, (FRAME_H, FRAME_W, 1)).astype(np.float32)
    bg = base[None, None, :] * grad + noise
    return np.clip(bg, 0, 255).astype(np.uint8)


def place(page: np.ndarray, rng, scale=0.55, tilt=0.0, angle=0.0):
    """Səhifəni kadra perspektiv ilə yerləşdirir. Qaytarır: (kadr, əsl künclər)."""
    h, w = page.shape[:2]
    ph = FRAME_H * scale * 1.35
    pw = ph * w / h
    cx, cy = FRAME_W / 2 + rng.uniform(-40, 40), FRAME_H / 2 + rng.uniform(-20, 20)
    pts = np.array([[-pw / 2, -ph / 2], [pw / 2, -ph / 2], [pw / 2, ph / 2], [-pw / 2, ph / 2]], np.float32)
    # perspektiv: yuxarı kənar daralır (telefon arxaya əyilib)
    pts[0, 0] += tilt * pw / 2
    pts[1, 0] -= tilt * pw / 2
    a = np.deg2rad(angle)
    rot = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]], np.float32)
    dst = pts @ rot.T + np.array([cx, cy], np.float32)
    src = np.array([[0, 0], [w, 0], [w, h], [0, h]], np.float32)
    m = cv2.getPerspectiveTransform(src, dst)
    frame = _background(rng)
    warped = cv2.warpPerspective(page, m, (FRAME_W, FRAME_H))
    mask = cv2.warpPerspective(np.full((h, w), 255, np.uint8), m, (FRAME_W, FRAME_H))
    frame[mask > 0] = warped[mask > 0]
    return frame, dst


def condition(name: str, page: np.ndarray, rng):
    if name == "Təmiz":
        return place(page, rng)
    if name == "Perspektiv":
        return place(page, rng, tilt=0.30)
    if name == "Fırlanma 15°":
        return place(page, rng, angle=15)
    if name == "Uzaq məsafə":
        return place(page, rng, scale=0.32)
    frame, true = place(page, rng)
    if name == "Zəif işıq":
        frame = np.clip(255 * (frame / 255.0) ** 1.8 * 0.45 + rng.normal(0, 6, frame.shape), 0, 255).astype(np.uint8)
    elif name == "Bulanıq":
        frame = cv2.GaussianBlur(frame, (0, 0), 3.0)
    elif name == "Kölgə":
        shade = np.ones((FRAME_H, FRAME_W), np.float32)
        shade[:, FRAME_W // 2:] = 0.45
        shade = cv2.GaussianBlur(shade, (0, 0), 25)
        frame = (frame * shade[:, :, None]).astype(np.uint8)
    return frame, true


CONDITIONS = ["Təmiz", "Perspektiv", "Fırlanma 15°", "Zəif işıq", "Bulanıq", "Kölgə", "Uzaq məsafə"]


def corner_error(found, true) -> float:
    """Tapılan və əsl künclər arasındakı orta məsafə (kadr diaqonalının %-i)."""
    if found is None:
        return 100.0
    a = _order_corners(found.reshape(-1, 2).astype(np.float32))
    b = _order_corners(true.astype(np.float32))
    return float(np.mean(np.linalg.norm(a - b, axis=1)) / np.hypot(FRAME_W, FRAME_H) * 100)


def main():
    from solve_math import solve_page

    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="hər şərtdə yalnız 5 misal")
    args = parser.parse_args()

    tasks = load_tasks()
    if args.quick:
        tasks = tasks[::4]
    rng = np.random.default_rng(42)  # təkrarlana bilən sınaq
    RESULTS.mkdir(exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    records, examples = [], []
    total = len(tasks) * len(CONDITIONS)
    k = 0
    for task in tasks:
        page = cv2.imread(str(HERE / "benchmark" / "sekiller" / task["fayl"].strip()))
        if page is None:
            continue
        for cond in CONDITIONS:
            k += 1
            frame, true = condition(cond, page, rng)
            if task is tasks[0]:
                examples.append((cond, frame.copy()))
            found = find_document(frame)
            err = corner_error(found, true)
            detected = err < 3.0
            prepared, _ = scan(frame)
            start = time.perf_counter()
            try:
                data, xeta = solve_page(prepared, "local"), ""
            except Exception as e:  # noqa: BLE001
                data, xeta = {}, str(e)[:120]
            secs = time.perf_counter() - start
            got = data.get("cavab_qisa") or data.get("cavab", "")
            sym = str(data.get("sympy") or "")
            ai_ok = is_correct(task["duz_cavab"], got) if not xeta else False
            final_ok = is_correct(task["duz_cavab"], sym) if sym else ai_ok
            records.append({"fayl": task["fayl"], "nov": task["nov"], "sert": cond,
                            "sehife_tapildi": int(detected), "kunc_xetasi_%": f"{err:.2f}",
                            "duz_cavab": task["duz_cavab"], "ai_cavab": got, "sympy": sym,
                            "ai_duz": int(ai_ok), "ai_sympy_duz": int(final_ok),
                            "vaxt_s": f"{secs:.1f}", "oxundu": data.get("oxundu", ""), "xeta": xeta})
            print(f"[{k}/{total}] {task['fayl']} {cond:<14} səhifə:{'✓' if detected else '✗'} "
                  f"cavab:{'✓' if final_ok else '✗'} {secs:.1f}s", flush=True)

    out = RESULTS / f"cv_{stamp}.csv"
    with open(out, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)

    lines = ["COMPUTER VISION SINAĞI", "-" * 72,
             f"{'Şərt':<16}{'n':>4}{'Səhifə tapıldı':>16}{'Düz (AI)':>11}{'Düz (AI+SymPy)':>16}{'Orta vaxt':>11}"]
    for cond in CONDITIONS:
        rs = [r for r in records if r["sert"] == cond]
        if not rs:
            continue
        p = lambda key: 100 * sum(int(r[key]) for r in rs) / len(rs)  # noqa: E731
        t = sum(float(r["vaxt_s"]) for r in rs) / len(rs)
        lines.append(f"{cond:<16}{len(rs):>4}{p('sehife_tapildi'):>15.0f}%{p('ai_duz'):>10.0f}%"
                     f"{p('ai_sympy_duz'):>15.0f}%{t:>9.1f} s")
    summary = "\n".join(lines)
    (RESULTS / f"cv_{stamp}_xulase.txt").write_text(summary, encoding="utf-8")
    print("\n" + summary)

    # Nümunə: bir misal bütün şərtlərdə (sənəd üçün şəkil)
    tiles = []
    for cond, fr in examples:
        t = cv2.resize(fr, (480, 270))
        cv2.rectangle(t, (0, 0), (480, 34), (0, 0, 0), -1)
        cv2.putText(t, cond.replace("ə", "e").replace("ı", "i").replace("ö", "o").replace("°", ""),
                    (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        tiles.append(t)
    while len(tiles) % 4:
        tiles.append(np.full_like(tiles[0], 255))
    grid = np.vstack([np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles), 4)])
    cv2.imwrite(str(RESULTS / f"cv_numune_{stamp}.jpg"), grid)
    print(f"\nCSV: {out}")


if __name__ == "__main__":
    main()
