"""Həll edən hissənin testləri:  python -m pytest tests"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from math_ocr.solver import solve  # noqa: E402


def test_arithmetic():
    assert solve("12+7*3") == "33"


def test_fraction():
    assert solve("1/3+1/4").startswith("7/12")


def test_equation():
    assert solve("2x+3=11") == "x = 4"


def test_symbols_from_ocr():
    assert solve("6×2÷3") == "4"
    assert solve("3+4=") == "7"


def test_bad_input():
    assert solve("+*=") == "Oxuna bilmədi"


def test_verify_system():
    from math_ocr.verify import check
    spec = {"tenlikler": ["a+b+c-4", "a**2+b**2+c**2-10", "a**3+b**3+c**3-22"],
            "deyisenler": ["a", "b", "c"], "axtarilan": "a**4+b**4+c**4"}
    assert check(spec) == "50"


def test_verify_rejects_unsafe():
    from math_ocr.verify import check
    assert check({"tenlikler": [], "deyisenler": [], "axtarilan": "__import__('os')"}) == ""


def test_parse_reply_with_code_fence():
    from math_ocr.ai_solver import parse_reply
    data = parse_reply('```json\n{"oxundu": "1+1", "cavab": "2"}\n```')
    assert data["cavab"] == "2" and data["addimlar"] == []


# ---------- latex rejimi (pix2tex olmadan, yalnız LaTeX → SymPy → izah) ----------

from math_ocr.latex_to_sympy import parse_problem, to_expr_text  # noqa: E402
from math_ocr.steps import explain  # noqa: E402


def _answer(lines):
    return explain(parse_problem(lines))["cavab"]


def test_latex_text_conversion():
    assert to_expr_text(r"\frac{1}{2}x^{2}")[0] == "((1)/(2))*x**(2)"
    assert to_expr_text(r"2\left(x+1\right)")[0] == "2*(x+1)"


def test_latex_arithmetic_and_fraction():
    assert _answer([r"\frac{1}{3}+\frac{1}{4}"]).startswith("7/12")
    assert _answer([r"\sqrt{16}+2^{3}\cdot 3"]) == "28"


def test_latex_equations():
    assert _answer([r"2x+3=11"]) == "x = 4"
    assert _answer([r"x^{2}-5x+6=0"]) == "x = 2, x = 3"
    assert _answer([r"x+y=5", r"x-y=1"]) == "x = 3, y = 2"


def test_latex_newton_power_sums():
    lines = [r"a+b+c=4", r"a^{2}+b^{2}+c^{2}=10", r"a^{3}+b^{3}+c^{3}=22", r"a^{4}+b^{4}+c^{4}=?"]
    result = explain(parse_problem(lines))
    assert result["cavab"] == "50"
    assert any("Nyuton" in step for step in result["addimlar"])
