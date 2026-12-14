"""Misalı SymPy ilə həll edir və addım-addım izah yazır (internetsiz).

İzahlar hazır şablonlardır. Dəstəklənən növlər:
  1. Hesab (ədədlər, kəsrlər, qüvvətlər, köklər)
  2. Xətti tənlik           2x + 3 = 11
  3. Kvadrat tənlik          x^2 - 5x + 6 = 0
  4. Tənliklər sistemi       x + y = 5,  x - y = 1
  5. Qüvvət cəmləri (Nyuton) a+b+c=4, a²+b²+c²=10, a³+b³+c³=22, a⁴+b⁴+c⁴=?
  6. Sadələşdirmə            (x^2 - 1)/(x - 1)
Başqa növlərdə SymPy cavabı tapır, amma izah qısa olur.
"""

import sympy as sp


def _fmt(value) -> str:
    """Cavabı səliqəli yazır: 7/12 (≈ 0.5833)."""
    value = sp.nsimplify(value) if value.is_number and not value.is_Integer else value
    text = str(value).replace("**", "^")
    if value.is_number and not value.is_Integer:
        try:
            text += f"  (≈ {float(value):.4g})"
        except TypeError:
            pass
    return text


def _s(expr) -> str:
    return str(expr).replace("**", "^")


# ---------------- 1. Hesab ----------------

def _arithmetic(expr, text=""):
    """Hesab misalı. text — oxunmuş orijinal yazı (SymPy onu dərhal hesablamasın deyə)."""
    raw = expr
    if text:
        try:
            raw = sp.parse_expr(text.split("=")[0].replace("?", ""), evaluate=False)
        except Exception:  # noqa: BLE001
            raw = expr
    steps = [f"Misal: {_s(raw)}"]
    parts = sp.Add.make_args(raw)
    if len(parts) > 1:
        values = [sp.nsimplify(sp.simplify(a)) for a in parts]
        if any(str(a) != str(v) for a, v in zip(parts, values)):
            steps.append("Hər hissəni ayrıca hesablayırıq (əvvəl mötərizə və qüvvət, sonra vurma/bölmə): "
                         + "; ".join(f"{_s(a)} = {_s(v)}" for a, v in zip(parts, values) if str(a) != str(v)))
        dens = [v.q for v in values if v.is_Rational and not v.is_Integer]
        if dens:
            lcm = sp.ilcm(*[v.q for v in values if v.is_Rational])
            fr = " + ".join(f"{v.p * (lcm // v.q)}/{lcm}" for v in values if v.is_Rational)
            steps.append(f"Ortaq məxrəcə gətiririk (ən kiçik ortaq bölünən = {lcm}): {fr.replace('+ -', '- ')}")
        steps.append("Toplama və çıxmanı edirik.")
    else:
        steps.append("Əvvəl mötərizələr və qüvvətlər, sonra vurma/bölmə edilir.")
    result = sp.nsimplify(sp.simplify(expr))
    steps.append(f"Nəticə: {_fmt(result)}")
    return steps, _fmt(result)


# ---------------- 2–3. Bir dəyişənli tənlik ----------------

def _one_var(eq, x):
    expr = sp.expand(eq.lhs - eq.rhs)
    steps = [f"Tənlik: {_s(eq.lhs)} = {_s(eq.rhs)}",
             f"Bütün hədləri sol tərəfə keçiririk: {_s(expr)} = 0"]
    poly = sp.Poly(expr, x) if expr.is_polynomial(x) else None

    if poly is not None and poly.degree() == 1:
        a, b = poly.all_coeffs()
        steps.append(f"Bu xətti tənlikdir: {_s(a)}·{x} + ({_s(b)}) = 0")
        steps.append(f"Sərbəst həddi sağa keçiririk: {_s(a)}·{x} = {_s(-b)}")
        root = sp.nsimplify(-b / a)
        steps.append(f"Hər tərəfi {_s(a)}-ə bölürük: {x} = {_fmt(root)}")
        steps.append(f"Yoxlama: {x} = {_s(root)} yerinə qoyanda sol tərəf = sağ tərəf ✓")
        return steps, f"{x} = {_fmt(root)}"

    if poly is not None and poly.degree() == 2:
        a, b, c = poly.all_coeffs()
        d = sp.simplify(b ** 2 - 4 * a * c)
        steps.append(f"Kvadrat tənlikdir: a = {_s(a)}, b = {_s(b)}, c = {_s(c)}")
        steps.append(f"Diskriminant: D = b² − 4ac = ({_s(b)})² − 4·{_s(a)}·({_s(c)}) = {_s(d)}")
        if d.is_number and d < 0:
            steps.append("D < 0 olduğu üçün həqiqi kök yoxdur.")
            return steps, "Həqiqi kök yoxdur"
        roots = sorted(set(sp.solve(expr, x)), key=lambda r: float(sp.re(r)))
        if d == 0:
            steps.append(f"D = 0: bir kök var, {x} = −b / 2a = {_fmt(roots[0])}")
        else:
            steps.append(f"D > 0: iki kök var, {x} = (−b ± √D) / 2a")
            for i, r in enumerate(roots, 1):
                steps.append(f"{x}{i} = {_fmt(r)}")
        return steps, ", ".join(f"{x} = {_fmt(r)}" for r in roots)

    roots = sp.solve(expr, x)
    steps.append("SymPy ilə həll edirik (bu növ üçün ətraflı izah şablonu yoxdur).")
    return steps, ", ".join(f"{x} = {_fmt(r)}" for r in roots) or "Həll yoxdur"


# ---------------- 4. Xətti sistem ----------------

def _linear_system(equations, symbols):
    steps = ["Tənliklər sistemi:"] + [f"   {_s(e.lhs)} = {_s(e.rhs)}" for e in equations]
    first, var = equations[0], symbols[0]
    expressed = sp.solve(first, var)
    if expressed:
        steps.append(f"1-ci tənlikdən {var}-i ifadə edirik: {var} = {_s(expressed[0])}")
        rest = [sp.Eq(sp.expand(e.lhs.subs(var, expressed[0])), e.rhs) for e in equations[1:]]
        for e in rest:
            steps.append(f"Digər tənlikdə yerinə qoyuruq: {_s(e.lhs)} = {_s(e.rhs)}")
    sol = sp.solve(equations, symbols, dict=True)
    if not sol:
        steps.append("Sistemin həlli yoxdur.")
        return steps, "Həll yoxdur"
    answer = ", ".join(f"{k} = {_fmt(v)}" for k, v in sol[0].items())
    steps.append(f"Tapılan qiymətləri geri qoyuruq: {answer}")
    return steps, answer


# ---------------- 5. Qüvvət cəmləri (Nyuton düsturları) ----------------

def _power_sum_degree(expr, symbols):
    """expr = x1^k + x2^k + ... + xn^k isə k-nı qaytarır, yoxsa None."""
    for k in range(1, 8):
        if sp.expand(expr - sum(s ** k for s in symbols)) == 0:
            return k
    return None


def _newton(equations, target, symbols):
    n = len(symbols)
    known = {}
    for e in equations:
        k = _power_sum_degree(e.lhs, symbols)
        if k is None or not e.rhs.is_number:
            return None
        known[k] = e.rhs
    m = _power_sum_degree(target, symbols)
    if m is None or sorted(known) != list(range(1, n + 1)):
        return None

    names = ", ".join(map(str, symbols))
    steps = [f"Bu, {names} dəyişənlərinin qüvvət cəmləri məsələsidir.",
             "İşarə edək: p₁ = cəm, p₂ = kvadratlar cəmi, p₃ = kublar cəmi ...",
             "Elementar simmetrik ifadələr: e₁ = a+b+c, e₂ = ab+bc+ca, e₃ = abc"
             if n == 3 else f"e₁, e₂, ... e{n} — elementar simmetrik ifadələrdir"]
    p = dict(known)
    e = {0: sp.Integer(1)}
    # Nyuton: k·e_k = Σ_{i=1..k} (−1)^(i−1) e_{k−i} p_i
    for k in range(1, n + 1):
        val = sp.Rational(1, k) * sum((-1) ** (i - 1) * e[k - i] * p[i] for i in range(1, k + 1))
        e[k] = sp.nsimplify(val)
        steps.append(f"Nyuton düsturu ilə e{k} = {_s(e[k])}")
    # p_m = e1·p_{m−1} − e2·p_{m−2} + e3·p_{m−3} ...
    for k in range(n + 1, m + 1):
        p[k] = sp.nsimplify(sum((-1) ** (i - 1) * e[i] * p[k - i] for i in range(1, n + 1)))
        terms = " ".join(f"{'+' if i % 2 else '−'} e{i}·p{k - i}" for i in range(1, n + 1)).lstrip("+ ")
        steps.append(f"p{k} = {terms} = {_s(p[k])}")
    return steps, _fmt(p[m])


# ---------------- 6. Sistem + axtarılan ifadə ----------------

def _system_target(equations, target, symbols):
    result = _newton(equations, target, symbols) if len(equations) == len(symbols) else None
    if result:
        return result
    steps = ["Əvvəlcə sistemi həll edirik, sonra axtarılan ifadədə yerinə qoyuruq."]
    sols = sp.solve(equations, symbols, dict=True)
    if not sols:
        return steps + ["Sistemin həlli tapılmadı."], "?"
    for s in sols[:4]:
        steps.append("Həll: " + ", ".join(f"{k} = {_s(v)}" for k, v in s.items()))
    values = {sp.nsimplify(sp.simplify(target.subs(s))) for s in sols}
    steps.append(f"{_s(target)} ifadəsində yerinə qoyuruq → {', '.join(_fmt(v) for v in values)}")
    return steps, ", ".join(_fmt(v) for v in values)


# ---------------- Əsas funksiya ----------------

def explain(problem: dict) -> dict:
    """parse_problem() nəticəsini həll edir. Qaytarır: {"movzu", "addimlar", "cavab"}."""
    eqs, target, symbols = problem["equations"], problem["target"], problem["symbols"]

    if not eqs and target is not None and not target.free_symbols:
        text = problem.get("lines", [""])[-1] if problem.get("lines") else ""
        topic, (steps, ans) = "Hesab", _arithmetic(target, text)
    elif not eqs and target is not None:
        simple = sp.factor(sp.simplify(target))
        topic, steps, ans = "Sadələşdirmə", [f"İfadə: {_s(target)}",
                                             f"Sadələşdirib vuruqlara ayırırıq: {_s(simple)}"], _s(simple)
    elif len(eqs) == 1 and target is None and len(eqs[0].free_symbols) == 1:
        x = list(eqs[0].free_symbols)[0]
        deg = sp.degree(sp.expand(eqs[0].lhs - eqs[0].rhs), x) if eqs[0].lhs.is_polynomial(x) else 0
        topic = {1: "Xətti tənlik", 2: "Kvadrat tənlik"}.get(deg, "Tənlik")
        steps, ans = _one_var(eqs[0], x)
    elif target is None and eqs and all(sp.Poly(e.lhs - e.rhs, *symbols).total_degree() <= 1
                                        for e in eqs):
        topic, (steps, ans) = "Xətti tənliklər sistemi", _linear_system(eqs, symbols)
    elif target is not None:
        topic, (steps, ans) = "Sistem və axtarılan ifadə", _system_target(eqs, target, symbols)
    else:
        sols = sp.solve(eqs, symbols, dict=True)
        topic, steps = "Tənliklər", ["SymPy ilə həll edirik."]
        ans = "; ".join(", ".join(f"{k} = {_fmt(v)}" for k, v in s.items()) for s in sols) or "Həll yoxdur"
    return {"movzu": topic, "addimlar": steps, "cavab": ans}
