"""AzMathLM: simvol səviyyəli tokenizator və GPT tipli Transformer (yalnız dekoder).

Arxitektura (standart konfiqurasiya, ~10.8M parametr):
  6 blok × [LayerNorm → səbəbli öz-diqqət (6 baş) → qalıq] + [LayerNorm → MLP(4d, GELU) → qalıq]
  d_model = 384, kontekst = 384 simvol
"""

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

# ---------------- Tokenizator ----------------

PAD, BOS, EOS = 0, 1, 2
ALPHABET = (
    "abcçdeəfgğhxıijkqlmnoöprsştuüvyz"
    "ABCÇDEƏFGĞHXIİJKQLMNOÖPRSŞTUÜVYZ"
    "wW0123456789 +-·:/=()^√%.,?!;'\"—→\n"
)


class CharTokenizer:
    """Hər simvol bir token. Lüğətdə olmayan simvol '?' kimi kodlanır."""

    def __init__(self):
        self.itos = ["<pad>", "<s>", "</s>"] + list(dict.fromkeys(ALPHABET))
        self.stoi = {c: i for i, c in enumerate(self.itos)}
        self.unk = self.stoi["?"]

    def __len__(self):
        return len(self.itos)

    def encode(self, text: str) -> list:
        text = text.replace("*", "·").replace("×", "·").replace("−", "-").replace("÷", ":")
        return [self.stoi.get(c, self.unk) for c in text]

    def decode(self, ids) -> str:
        return "".join(self.itos[i] for i in ids if i > EOS)


# ---------------- Model ----------------

@dataclass
class Config:
    vocab_size: int = 120
    block_size: int = 384
    n_layer: int = 6
    n_head: int = 6
    n_embd: int = 384
    dropout: float = 0.1


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.n_head = cfg.n_head
        self.qkv = nn.Linear(cfg.n_embd, 3 * cfg.n_embd)
        self.proj = nn.Linear(cfg.n_embd, cfg.n_embd)
        self.drop = nn.Dropout(cfg.dropout)
        self.dropout = cfg.dropout

    def forward(self, x, cache=None):
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(C, dim=2)
        q, k, v = (t.view(B, T, self.n_head, C // self.n_head).transpose(1, 2) for t in (q, k, v))
        if cache is not None and cache.get("k") is not None:  # KV-keş: əvvəlki simvolların K, V-si saxlanılır
            k = torch.cat([cache["k"], k], dim=2)
            v = torch.cat([cache["v"], v], dim=2)
        if cache is not None:
            cache["k"], cache["v"] = k, v
        # softmax(QKᵀ/√d + M)V — M gələcək simvolları gizlədir (is_causal)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=(T > 1),
                                           dropout_p=self.dropout if self.training else 0.0)
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.drop(self.proj(y))


class Block(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(cfg.n_embd), nn.LayerNorm(cfg.n_embd)
        self.attn = CausalSelfAttention(cfg)
        self.mlp = nn.Sequential(nn.Linear(cfg.n_embd, 4 * cfg.n_embd), nn.GELU(),
                                 nn.Linear(4 * cfg.n_embd, cfg.n_embd), nn.Dropout(cfg.dropout))

    def forward(self, x, cache=None):
        x = x + self.attn(self.ln1(x), cache)
        return x + self.mlp(self.ln2(x))


class AzMathLM(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        self.pos_emb = nn.Embedding(cfg.block_size, cfg.n_embd)
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.n_layer))
        self.ln_f = nn.LayerNorm(cfg.n_embd)
        self.head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)
        self.head.weight = self.tok_emb.weight  # çəki paylaşma (weight tying)
        self.apply(self._init)

    @staticmethod
    def _init(m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, std=0.02)

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters()) - self.pos_emb.weight.numel()

    def forward(self, idx, targets=None, caches=None, start=0):
        T = idx.size(1)
        pos = torch.arange(start, start + T, device=idx.device)
        x = self.drop(self.tok_emb(idx) + self.pos_emb(pos))
        for i, blk in enumerate(self.blocks):
            x = blk(x, caches[i] if caches is not None else None)
        logits = self.head(self.ln_f(x))
        loss = None
        if targets is not None:  # -100 = itki hesablanmır (sual hissəsi, doldurma)
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=-100)
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new=320, eos=EOS):
        """Acgöz (greedy) dekodlama: hər addımda ən ehtimallı simvol. Təkrarlana bilən cavab."""
        self.eval()
        max_new = min(max_new, self.cfg.block_size - idx.size(1))
        caches = [{} for _ in self.blocks]
        logits, _ = self(idx, caches=caches)          # sual bir dəfə hesablanır
        for _ in range(max_new):
            nxt = logits[:, -1].argmax(-1, keepdim=True)
            idx = torch.cat([idx, nxt], dim=1)
            if (nxt == eos).all() or idx.size(1) >= self.cfg.block_size:
                break
            logits, _ = self(nxt, caches=caches, start=idx.size(1) - 1)  # yalnız yeni simvol
        return idx
