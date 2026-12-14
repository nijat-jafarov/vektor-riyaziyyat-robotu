"""Dərslik kitabxanası: PDF-dən mətn çıxarmaq, parçalara bölmək və axtarmaq.

Bu "öyrətmə" fine-tuning deyil — RAG (Retrieval-Augmented Generation) üsuludur:
1. PDF yüklənir → hər səhifənin mətni çıxarılır (pypdf).
2. Mətn ~600 simvolluq parçalara bölünür, hər parçada kitab adı, sinif, səhifə saxlanır.
3. Sual gələndə BM25 alqoritmi ilə sualla ən uyğun parçalar tapılır.
4. Həmin parçalar sualla birlikdə lokal modelə verilir: model dərsliyin üsulu ilə izah edir
   və hansı kitabın hansı səhifəsinə əsaslandığını göstərir.
Üstünlüyü: GPU-da saatlarla təlim lazım deyil, yeni kitab dərhal istifadə olunur.
"""

import json
import math
import re
import time
from collections import Counter
from pathlib import Path

DATA = Path(__file__).parent / "data"
LIB_FILE = DATA / "library.json"
CHUNK = 600

# ---------------- Mətnin hazırlanması ----------------

_AZ_LOWER = str.maketrans({"I": "ı", "İ": "i"})


def tokenize(text: str) -> list:
    """Azərbaycan dili üçün sadə tokenləşdirmə + kobud kök (ilk 6 hərf).

    Azərbaycan dili şəkilçili dildir: "kəsrlərin", "kəsrləri", "kəsr" eyni kökə düşsün deyə
    uzun sözləri ilk 6 hərfə qədər qısaldırıq.
    """
    text = text.translate(_AZ_LOWER).lower()
    words = re.findall(r"[a-zəğıöüşç]+|\d+", text)
    return [w[:6] if len(w) > 6 else w for w in words if len(w) > 1 or w.isdigit()]


def split_chunks(text: str, size: int = CHUNK) -> list:
    """Mətni cümlə sərhədlərinə yaxın ~size simvolluq parçalara bölür."""
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{2,}", "\n", text).strip()
    chunks, start = [], 0
    while start < len(text):
        end = min(len(text), start + size)
        if end < len(text):
            cut = max(text.rfind(". ", start, end), text.rfind("\n", start, end))
            if cut > start + size // 2:
                end = cut + 1
        part = text[start:end].strip()
        if len(part) > 40:
            chunks.append(part)
        start = end
    return chunks


# ---------------- Kitabxana ----------------

class Library:
    def __init__(self):
        DATA.mkdir(parents=True, exist_ok=True)
        self.books, self.chunks = [], []
        if LIB_FILE.exists():
            saved = json.loads(LIB_FILE.read_text(encoding="utf-8"))
            self.books, self.chunks = saved["books"], saved["chunks"]
        self._build_index()

    def _save(self):
        LIB_FILE.write_text(json.dumps({"books": self.books, "chunks": self.chunks},
                                       ensure_ascii=False), encoding="utf-8")

    def _build_index(self):
        """BM25 üçün sənəd tezliklərini hesablayır."""
        self.tokens = [tokenize(c["text"]) for c in self.chunks]
        self.df = Counter()
        for toks in self.tokens:
            self.df.update(set(toks))
        self.avgdl = (sum(len(t) for t in self.tokens) / len(self.tokens)) if self.tokens else 1.0

    def add_pdf(self, pdf_bytes: bytes, name: str, grade: int, subject: str = "Riyaziyyat") -> dict:
        """PDF-i kitabxanaya əlavə edir. Qaytarır: kitab məlumatı."""
        import io

        from pypdf import PdfReader

        reader = PdfReader(io.BytesIO(pdf_bytes))
        book_id = f"b{int(time.time() * 1000)}"
        pages_with_text, added = 0, 0
        for page_no, page in enumerate(reader.pages, start=1):
            try:
                text = page.extract_text() or ""
            except Exception:  # noqa: BLE001 — zədəli səhifə
                text = ""
            if len(text.strip()) < 30:
                continue
            pages_with_text += 1
            for part in split_chunks(text):
                self.chunks.append({"book": book_id, "page": page_no, "grade": grade, "text": part})
                added += 1
        book = {"id": book_id, "name": name, "grade": grade, "subject": subject,
                "pages": len(reader.pages), "text_pages": pages_with_text, "chunks": added,
                "added": time.strftime("%Y-%m-%d %H:%M")}
        self.books.append(book)
        self._save()
        self._build_index()
        return book

    def remove(self, book_id: str) -> None:
        self.books = [b for b in self.books if b["id"] != book_id]
        self.chunks = [c for c in self.chunks if c["book"] != book_id]
        self._save()
        self._build_index()

    def search(self, query: str, grade: int = None, k: int = 3, k1: float = 1.5, b: float = 0.75) -> list:
        """BM25 axtarışı. grade verilibsə, yalnız o sinif və aşağı siniflərin kitabları."""
        q = tokenize(query)
        if not q or not self.chunks:
            return []
        n = len(self.chunks)
        scores = []
        for i, toks in enumerate(self.tokens):
            if grade and self.chunks[i]["grade"] > grade:
                continue
            tf = Counter(toks)
            dl = len(toks) or 1
            s = 0.0
            for term in q:
                if term not in tf:
                    continue
                idf = math.log(1 + (n - self.df[term] + 0.5) / (self.df[term] + 0.5))
                s += idf * tf[term] * (k1 + 1) / (tf[term] + k1 * (1 - b + b * dl / self.avgdl))
            if s > 0:
                scores.append((s, i))
        scores.sort(reverse=True)
        names = {bk["id"]: bk["name"] for bk in self.books}
        return [dict(self.chunks[i], score=round(s, 2), book_name=names.get(self.chunks[i]["book"], "?"))
                for s, i in scores[:k]]
