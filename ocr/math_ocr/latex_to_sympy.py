"""LaTeX mətnini SymPy ifadəsinə çevirmək.

Məsələn:  a^{2}+b^{2}=10   →  a**2+b**2 = 10
          \\frac{1}{3}+\\frac{1}{4}  →  (1)/(3)+(1)/(4)
Məktəb misallarında olan əsas LaTeX əmrləri dəstəklənir.
"""

import re

import sympy as sp

_FUNCS = {"sqrt", "sin", "cos", "tan", "log", "ln", "pi"}


def _read_group(s: str, i: int):
    """s[i]-dən başlayan {...} qrupunu oxuyur. Qaytarır: (içindəki mətn, növbəti indeks)."""
    while i < len(s) and s[i] == " ":
        i += 1
    if i >= len(s):
        return "", i
    if s[i] != "{":
        return s[i], i + 1  # tək simvol: \frac12 kimi
    depth, j = 0, i
    while j < len(s):
        if s[j] == "{":
            depth += 1
        elif s[j] == "}":
            depth -= 1
            if depth == 0:
                return s[i + 1:j], j + 1
        j += 1
    return s[i + 1:], len(s)


def _expand_commands(s: str) -> str:
    """\\frac, \\sqrt, ^{} və _{} əmrlərini adi yazıya çevirir."""
    out, i = [], 0
    while i < len(s):
        if s.startswith("\\frac", i) or s.startswith("\\dfrac", i) or s.startswith("\\tfrac", i):
            i = s.index("frac", i) + 4
            num, i = _read_group(s, i)
            den, i = _read_group(s, i)
            out.append(f"(({_expand_commands(num)})/({_expand_commands(den)}))")
        elif s.startswith("\\sqrt", i):
            i += 5
            root = None
            if i < len(s) and s[i] == "[":
                j = s.index("]", i)
                root, i = s[i + 1:j], j + 1
            body, i = _read_group(s, i)
            body = _expand_commands(body)
            out.append(f"sqrt({body})" if root is None else f"(({body})**(1/({root})))")
        elif s[i] == "^":
            exp, i = _read_group(s, i + 1)
            out.append(f"**({_expand_commands(exp)})")
        elif s[i] == "_":
            sub, i = _read_group(s, i + 1)
            out.append(re.sub(r"\W", "", sub))  # x_{1} → x1
        else:
            out.append(s[i])
            i += 1
    return "".join(out)


def _clean(latex: str) -> str:
    s = latex.strip().strip("$")
    for cmd in (r"\left", r"\right", r"\displaystyle", r"\,", r"\;", r"\!", r"\quad", r"\qquad", "~"):
        s = s.replace(cmd, " ")
    s = re.sub(r"\\(?:mathrm|mathit|mathbf|text|operatorname)\s*\{([^{}]*)\}", r"\1", s)
    s = s.replace(r"\cdot", "*").replace(r"\times", "*").replace(r"\div", "/")
    s = s.replace("−", "-").replace("×", "*").replace("÷", "/").replace(":", "/")
    s = s.replace(r"\pi", " pi ").replace(r"\ln", " log ").replace(r"\log", " log ")
    for f in ("sin", "cos", "tan"):
        s = s.replace("\\" + f, f" {f} ")
    s = _expand_commands(s)
    s = s.replace("{", "(").replace("}", ")").replace("[", "(").replace("]", ")")
    s = s.replace("\\", " ")
    return s


def _tokens(s: str) -> list:
    return re.findall(r"\d+\.\d+|\d+|[A-Za-z]+\d*|\*\*|[+\-*/()=?]|,", s)


def to_expr_text(latex: str):
    """LaTeX → SymPy sintaksisli mətn (gizli vurmaları * ilə). Qaytarır: (mətn, dəyişənlər)."""
    raw = _tokens(_clean(latex))
    tokens, variables = [], set()
    for tok in raw:
        if re.fullmatch(r"[A-Za-z]+\d*", tok) and tok not in _FUNCS:
            # "ab" → a*b (məktəbdə dəyişənlər tək hərflidir); "x1" kimi indeksli adlar qalır
            if re.fullmatch(r"[A-Za-z]\d+", tok):
                parts = [tok]
            else:
                parts = list(tok)
            for k, p in enumerate(parts):
                if k:
                    tokens.append("*")
                tokens.append(p)
                variables.add(p)
        elif tok == ",":
            tokens.append(".")
        else:
            tokens.append(tok)

    # Gizli vurma: 2a, a b, 2(, )(, )a, a(  →  * əlavə et
    out = []
    for tok in tokens:
        if out:
            prev = out[-1]
            prev_val = re.fullmatch(r"[\d.]+|[A-Za-z]\w*|\)", prev) and prev not in _FUNCS
            cur_val = re.fullmatch(r"[\d.]+|[A-Za-z]\w*|\(", tok)
            if prev_val and cur_val and not (prev in _FUNCS and tok == "("):
                out.append("*")
        out.append(tok)
    text = "".join(out).replace("ln(", "log(")
    return text, sorted(variables)


def parse_problem(latex_lines: list) -> dict:
    """Sətirləri məsələyə çevirir.

    Qaytarır: {"equations": [SymPy ifadəsi (=0)], "target": ifadə və ya None,
               "symbols": [...], "lines": [oxunmuş mətnlər]}
    """
    from .verify import _parse

    texts, names = [], set()
    for line in latex_lines:
        text, vars_ = to_expr_text(line)
        if text:
            texts.append(text)
            names.update(vars_)
    symbols = {n: sp.Symbol(n) for n in sorted(names)}

    equations, target = [], None
    for text in texts:
        if "=" in text:
            left, right = text.split("=", 1)
            right = right.replace("=", "")
            if right.strip() in ("", "?"):
                target = _parse(left, symbols)
            else:
                equations.append(sp.Eq(_parse(left, symbols), _parse(right.replace("?", ""), symbols)))
        else:
            target = _parse(text.replace("?", ""), symbols)
    return {"equations": equations, "target": target,
            "symbols": list(symbols.values()), "lines": texts}
