"""AzMathLM-in qiymətləndirilməsi: Test A, Test B və 20 real misal üzrə dəqiqlik.

  python evaluate.py --ckpt checkpoints/azmathlm.pt --data data --n 1000

Düz cavab = modelin "Cavab:" sətrindəki ədədlər düz cavabdakı ədədlərlə eynidir.
Nəticə: results/eval_<tarix>.csv (hər misal) və ekranda xülasə (növ üzrə %).
"""

import argparse
import csv
import json
import re
import time
from collections import defaultdict
from fractions import Fraction
from pathlib import Path

from solve import AzMathSolver

REAL20 = [  # Test_misallari_20.pdf — öyrətməyə heç vaxt düşmür
    ("Hesab", "Hesablayın: 12 + 7 · 3 = ?", "33"), ("Hesab", "Hesablayın: (48 - 18) : 6 = ?", "5"),
    ("Hesab", "Hesablayın: 2^3 + √49 = ?", "15"), ("Hesab", "Hesablayın: 125 - 5 · (8 + 4) = ?", "65"),
    ("Kəsr", "Hesablayın: 1/3 + 1/4 = ?", "7/12"), ("Kəsr", "Hesablayın: 3/4 - 2/3 = ?", "1/12"),
    ("Kəsr", "Hesablayın: 2/5 · 15/4 = ?", "3/2"), ("Kəsr", "Hesablayın: 7/8 : 7/16 = ?", "2"),
    ("Xətti tənlik", "Tənliyi həll edin: 2x + 3 = 11", "x = 4"), ("Xətti tənlik", "Tənliyi həll edin: 3x - 4 = 2x + 6", "x = 10"),
    ("Xətti tənlik", "Tənliyi həll edin: 5(x - 2) = 3x + 4", "x = 7"), ("Xətti tənlik", "Tənliyi həll edin: x/3 + 2 = 6", "x = 12"),
    ("Kvadrat tənlik", "Tənliyi həll edin: x^2 - 5x + 6 = 0", "x1 = 2, x2 = 3"), ("Kvadrat tənlik", "Tənliyi həll edin: x^2 - 9 = 0", "x1 = -3, x2 = 3"),
    ("Kvadrat tənlik", "Tənliyi həll edin: 2x^2 + 3x - 2 = 0", "x1 = -2, x2 = 1/2"),
    ("Tənliklər sistemi", "Sistemi həll edin: x + y = 10, x - y = 4", "x = 7, y = 3"),
    ("Tənliklər sistemi", "a + b + c = 4, a^2 + b^2 + c^2 = 10, a^3 + b^3 + c^3 = 22. a^4 + b^4 + c^4 = ?", "50"),
    ("Mətnli məsələ", "Bir dəftər 3 manat, bir qələm 2 manatdır. 4 dəftər və 5 qələm neçə manata olar?", "22 manat"),
    ("Mətnli məsələ", "Qatar 3 saatda 240 km yol gedir. Eyni sürətlə 5 saatda neçə km gedər?", "400 km"),
    ("Faiz", "Sinifdə 30 şagird var. Onların 40%-i qızdır. Sinifdə neçə oğlan var?", "18"),
]


def numbers(text: str) -> list:
    text = re.sub(r"(?<=[a-z])\d+", "", str(text))  # x1, x2 indeksləri
    out = []
    for m in re.findall(r"-?\d+(?:/\d+)?", text):
        out.append(Fraction(m))
    return sorted(out)


def correct(expected: str, got: str) -> bool:
    a, b = numbers(expected), numbers(got)
    return bool(a) and a == b


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="checkpoints/azmathlm.pt")
    ap.add_argument("--data", default="data")
    ap.add_argument("--n", type=int, default=1000, help="hər test dəstindən neçə misal")
    args = ap.parse_args()

    solver = AzMathSolver(args.ckpt)
    sets = {}
    for name in ("testA", "testB"):
        with open(Path(args.data) / f"{name}.jsonl", encoding="utf-8") as f:
            sets[name] = [json.loads(line) for line in f][: args.n]
    sets["real20"] = [{"nov": k, "sual": q, "cavab": a} for k, q, a in REAL20]

    rows, summary = [], defaultdict(lambda: [0, 0])
    for name, data in sets.items():
        t0 = time.time()
        for e in data:
            r = solver.solve(e["sual"])
            ok = correct(e["cavab"], r["cavab"])
            rows.append({"dest": name, "nov": e["nov"], "sual": e["sual"], "duz_cavab": e["cavab"],
                         "model_cavabi": r["cavab"], "duz": int(ok), "ms": f"{r['ms']:.0f}"})
            for key in ((name, "HAMISI"), (name, e["nov"])):
                summary[key][0] += ok
                summary[key][1] += 1
        print(f"{name}: {len(data)} misal, {time.time() - t0:.0f} s")

    Path("results").mkdir(exist_ok=True)
    out = Path("results") / f"eval_{time.strftime('%Y%m%d_%H%M%S')}.csv"
    with open(out, "w", newline="", encoding="utf-8-sig") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    print("\nDəst       Növ                    Düz / Hamısı     %")
    for (dest, nov), (ok, n) in sorted(summary.items()):
        print(f"{dest:<10} {nov:<22} {ok:>5} / {n:<6} {100 * ok / n:5.1f}%")
    print(f"\nHər misal: {out}")


if __name__ == "__main__":
    main()
