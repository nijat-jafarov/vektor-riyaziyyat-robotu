"""AI-ın cavabını SymPy ilə ayrıca yoxlamaq.

AI bəzən səhv hesablaya bilər. Ona görə AI-dan misalı riyazi ifadə kimi də
istəyirik və SymPy ilə özümüz hesablayırıq. İki cavab üst-üstə düşürsə,
nəticəyə daha çox inanmaq olar.

Təhlükəsizlik: ifadələr yalnız icazəli simvollardan ibarət olanda hesablanır.
"""

import re

import sympy as sp

_SAFE = re.compile(r"^[0-9a-zA-Z_+\-*/().,^ ]{1,200}$")
_ALLOWED_NAMES = {"sqrt", "pi", "E", "sin", "cos", "tan", "log", "exp", "Abs"}


def _parse(expr: str, symbols: dict):
    """İfadəni yalnız təhlükəsiz simvollar varsa SymPy-yə çevirir."""
    if not _SAFE.match(expr):
        raise ValueError("İcazəsiz simvol")
    for name in re.findall(r"[A-Za-z_]+", expr):
        if name not in symbols and name not in _ALLOWED_NAMES:
            raise ValueError(f"Naməlum ad: {name}")
    local = dict(symbols)
    local.update({n: getattr(sp, n) for n in _ALLOWED_NAMES})
    return sp.sympify(expr.replace("^", "**"), locals=local)


def check(spec) -> str:
    """Yoxlama nəticəsini qaytarır, məs. '50' və ya '' (yoxlamaq mümkün olmadısa)."""
    if not spec or not spec.get("axtarilan"):
        return ""
    try:
        names = spec.get("deyisenler") or []
        if not all(re.fullmatch(r"[A-Za-z]\w{0,5}", n) for n in names):
            return ""
        symbols = {n: sp.Symbol(n) for n in names}
        target = _parse(spec["axtarilan"], symbols)
        equations = [_parse(e, symbols) for e in spec.get("tenlikler") or []]

        if not equations:
            return str(sp.nsimplify(sp.simplify(target)))

        solutions = sp.solve(equations, list(symbols.values()), dict=True)
        if not solutions:
            return ""
        values = {sp.nsimplify(sp.simplify(target.subs(s))) for s in solutions}
        return ", ".join(str(v) for v in sorted(values, key=str))
    except Exception:  # noqa: BLE001 — yoxlama köməkçidir, proqramı dayandırmamalıdır
        return ""


def same_answer(checked: str, ai_short: str) -> bool:
    """SymPy cavabı ilə AI-ın qısa cavabını müqayisə edir."""
    if not checked or not ai_short:
        return False
    def nums(text):
        """Ədədləri dəqiq qiymətə çevirir; təxmini (≈ ...) hissəni və sıranı nəzərə almır."""
        text = re.sub(r"\(≈[^)]*\)", "", str(text)).replace("−", "-")
        text = re.sub(r"(?<=[A-Za-z])\d+", "", text)  # x1, x2 indeksləri ədəd deyil
        out = []
        for m in re.findall(r"-?\d+(?:\.\d+)?(?:/\d+)?", text):
            try:
                out.append(float(sp.nsimplify(m)))
            except (sp.SympifyError, ValueError, TypeError):
                pass
        return sorted(out)

    a, b = nums(checked), nums(ai_short)
    return bool(a) and len(a) == len(b) and all(abs(x - y) < 1e-6 for x, y in zip(a, b))
