"""AzMathLM ilə məsələ həlli (öyrədilmiş modeldən istifadə).

  python solve.py "Tənliyi həll edin: 2x + 3 = 11"
  python solve.py --ckpt checkpoints/azmathlm.pt        (interaktiv rejim)

Kamera sistemi bu sinfi işlədir: from azmathlm.solve import AzMathSolver
"""

import argparse
import re
import sys
import time
from pathlib import Path

import torch

from model import BOS, AzMathLM, CharTokenizer, Config

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


class AzMathSolver:
    def __init__(self, ckpt="checkpoints/azmathlm.pt", device=None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        state = torch.load(ckpt, map_location=self.device, weights_only=False)
        self.tok = CharTokenizer()
        self.model = AzMathLM(Config(**state["cfg"])).to(self.device)
        self.model.load_state_dict(state["model"])
        self.model.eval()

    def solve(self, question: str) -> dict:
        """Qaytarır: {"addimlar": [...], "cavab": "...", "metn": tam mətn, "ms": vaxt}."""
        t0 = time.perf_counter()
        ids = [BOS] + self.tok.encode(f"Sual: {question.strip()}\n")
        x = torch.tensor([ids], device=self.device)
        out = self.model.generate(x)[0, len(ids):].tolist()
        text = self.tok.decode(out)
        steps = [m.group(1).strip() for m in re.finditer(r"Addım \d+: (.*)", text)]
        m = re.search(r"Cavab: (.*)", text)
        return {"addimlar": steps, "cavab": m.group(1).strip() if m else "", "metn": text,
                "ms": (time.perf_counter() - t0) * 1000}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("question", nargs="*")
    ap.add_argument("--ckpt", default=str(Path(__file__).parent / "checkpoints" / "azmathlm.pt"))
    args = ap.parse_args()
    s = AzMathSolver(args.ckpt)
    qs = [" ".join(args.question)] if args.question else iter(lambda: input("\nSual (boş = çıx): "), "")
    for q in qs:
        r = s.solve(q)
        print(r["metn"])
        print(f"({r['ms']:.0f} ms)")


if __name__ == "__main__":
    main()
