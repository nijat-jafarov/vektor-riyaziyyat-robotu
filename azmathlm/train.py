"""AzMathLM öyrətmə skripti.

  python train.py --data data --out checkpoints            (tam model, GPU tövsiyə olunur)
  python train.py --small --steps 300                        (kiçik sınaq: kod işləyirmi)

Nəticə: checkpoints/azmathlm.pt (çəkilər + konfiqurasiya), checkpoints/loss_log.csv
"""

import argparse
import csv
import json
import math
import random
import time
from pathlib import Path

import torch

from model import BOS, EOS, PAD, AzMathLM, CharTokenizer, Config

TOK = CharTokenizer()


def load(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def encode_example(e, block):
    """[BOS] Sual: ...\\n [həll] [EOS]. İtki yalnız həll hissəsində hesablanır."""
    prompt = [BOS] + TOK.encode(f"Sual: {e['sual']}\n")
    answer = TOK.encode(e["hell"]) + [EOS]
    ids = (prompt + answer)[: block + 1]
    targets = ([-100] * len(prompt) + answer)[: block + 1]
    return ids, targets


def batches(data, bs, block, device, rng):
    while True:
        rng.shuffle(data)
        for i in range(0, len(data) - bs + 1, bs):
            enc = [encode_example(e, block) for e in data[i:i + bs]]
            L = max(len(x) for x, _ in enc)
            X = torch.full((bs, L - 1), PAD, dtype=torch.long)
            Y = torch.full((bs, L - 1), -100, dtype=torch.long)
            for j, (ids, tg) in enumerate(enc):
                X[j, : len(ids) - 1] = torch.tensor(ids[:-1])
                Y[j, : len(tg) - 1] = torch.tensor(tg[1:])
            yield X.to(device), Y.to(device)


@torch.no_grad()
def eval_loss(model, data, bs, block, device, n_batches=20):
    model.eval()
    rng = random.Random(0)
    it = batches(list(data), bs, block, device, rng)
    losses = [model(*next(it))[1].item() for _ in range(n_batches)]
    model.train()
    return sum(losses) / len(losses)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="checkpoints")
    ap.add_argument("--steps", type=int, default=15000)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--small", action="store_true", help="kiçik model (2 qat, 128) — sınaq üçün")
    args = ap.parse_args()

    torch.manual_seed(42)
    rng = random.Random(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    cfg = Config(vocab_size=len(TOK))
    if args.small:
        cfg.n_layer, cfg.n_head, cfg.n_embd = 2, 4, 128
    model = AzMathLM(cfg).to(device)
    print(f"Cihaz: {device}   Parametr: {model.n_params() / 1e6:.2f} M   Lüğət: {len(TOK)}")

    train, test_a = load(Path(args.data) / "train.jsonl"), load(Path(args.data) / "testA.jsonl")
    decay = [p for n, p in model.named_parameters() if p.dim() >= 2]
    no_decay = [p for n, p in model.named_parameters() if p.dim() < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.1}, {"params": no_decay, "weight_decay": 0.0}],
                            lr=args.lr, betas=(0.9, 0.95))
    warmup = min(500, args.steps // 10)

    def lr_at(step):  # ısınma + kosinus azalma
        if step < warmup:
            return args.lr * (step + 1) / warmup
        p = (step - warmup) / max(1, args.steps - warmup)
        return args.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * p)))

    use_amp = device == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    log = open(out / "loss_log.csv", "w", newline="")
    w = csv.writer(log)
    w.writerow(["step", "train_loss", "testA_loss", "lr", "seconds"])
    it = batches(train, args.bs, cfg.block_size, device, rng)
    t0, running = time.time(), None
    for step in range(args.steps):
        for g in opt.param_groups:
            g["lr"] = lr_at(step)
        X, Y = next(it)
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
            _, loss = model(X, Y)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        running = loss.item() if running is None else 0.98 * running + 0.02 * loss.item()
        if step % 250 == 0 or step == args.steps - 1:
            va = eval_loss(model, test_a, args.bs, cfg.block_size, device, n_batches=5 if args.small else 20)
            el = time.time() - t0
            w.writerow([step, f"{running:.4f}", f"{va:.4f}", f"{lr_at(step):.2e}", f"{el:.0f}"])
            log.flush()
            print(f"addım {step:>6}  itki {running:.4f}  testA {va:.4f}  {el:.0f}s", flush=True)
        if (step + 1) % 1000 == 0 or step == args.steps - 1:
            torch.save({"model": model.state_dict(), "cfg": cfg.__dict__}, out / "azmathlm.pt")
    print(f"Hazırdır: {out / 'azmathlm.pt'}   ({(time.time() - t0) / 60:.1f} dəq)")


if __name__ == "__main__":
    main()
