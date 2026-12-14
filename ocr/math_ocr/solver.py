"""Oxunmuş mətni riyazi ifadəyə çevirib həll etmək (SymPy).

Dəstəklənir:
- Hesablama:          12+7*3      →  33
- Kəsrlər:            1/3+1/4     →  7/12
- Bir məchullu tənlik: 2x+3=11    →  x = 4
"""

import re

import sympy as sp

x = sp.Symbol("x")


def normalize(text: str) -> str:
    """OCR mətnini SymPy-nin başa düşəcəyi formaya salır."""
    t = text.replace(" ", "")
    t = t.replace("×", "*").replace("÷", "/").replace(":", "/").replace(",", ".")
    # OCR çox vaxt '-' işarəsini '—' və ya '–' kimi oxuyur
    t = t.replace("—", "-").replace("–", "-")
    # Sonda qalan '=' (məs. "3+4=") — sadəcə hesablama sualıdır
    t = t.rstrip("=")
    # Gizli vurma: 2x → 2*x, 3( → 3*(, )( → )*(, x( → x*(
    t = re.sub(r"(\d)(x|\()", r"\1*\2", t)
    t = re.sub(r"(\))(\d|x|\()", r"\1*\2", t)
    t = re.sub(r"x(\d|\()", r"x*\1", t)
    return t


def solve(text: str) -> str:
    """Misalı həll edir və cavabı mətn kimi qaytarır."""
    expr_text = normalize(text)
    if not expr_text:
        return "Boş sətir"
    try:
        if "=" in expr_text:
            left, right = expr_text.split("=", 1)
            equation = sp.Eq(sp.sympify(left), sp.sympify(right))
            roots = sp.solve(equation, x)
            if not roots:
                return "Həlli yoxdur"
            return ", ".join(f"x = {sp.nsimplify(r)}" for r in roots)
        value = sp.nsimplify(sp.sympify(expr_text))
        # Kəsr alınıbsa həm kəsr, həm onluq formada göstər
        if isinstance(value, sp.Rational) and value.q != 1:
            return f"{value}  (≈ {float(value):.4g})"
        return str(value)
    except (sp.SympifyError, SyntaxError, TypeError, ZeroDivisionError):
        return "Oxuna bilmədi"
