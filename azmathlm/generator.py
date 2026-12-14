"""AzMathLM üçün sintetik verilənlər: Azərbaycan dilində riyazi məsələlər + addım-addım həll.

Hər nümunə:   Sual: ...\\nAddım 1: ...\\nAddım 2: ...\\nCavab: ...
Bütün hesablamalar dəqiq kəsrlərlə (fractions.Fraction) aparılır, sonra cavab SymPy ilə
ayrıca yoxlanılır (check_with_sympy). Yoxlamadan keçməyən nümunə verilənlərə düşmür.

Bölgü:
  train  — öyrətmə üçün (şablonların "A" dəsti, kiçik ədədlər)
  testA  — eyni şablonlar, model görməmiş ədəd kombinasiyaları
  testB  — modelə heç göstərilməmiş cümlə şablonları və daha böyük ədədlər

İşlətmək:  python generator.py --n 200000 --out data
"""

import argparse
import json
import math
import random
from fractions import Fraction
from pathlib import Path

import sympy as sp

# ---------------- köməkçi funksiyalar ----------------


def fr(q: Fraction) -> str:
    """Kəsri yazır: 7/12, 3, -1/2."""
    q = Fraction(q)
    return str(q.numerator) if q.denominator == 1 else f"{q.numerator}/{q.denominator}"


def signed(n) -> str:
    """İkinci həddi işarəsi ilə yazır: + 5, - 3."""
    return f"+ {fr(n)}" if n >= 0 else f"- {fr(-n)}"


def lin(a, b, var="x") -> str:
    """a*x + b ifadəsini səliqəli yazır: 3x - 4, -x + 2, 5x."""
    if a == 1:
        s = var
    elif a == -1:
        s = "-" + var
    else:
        s = f"{fr(a)}{var}"
    return s if b == 0 else f"{s} {signed(b)}"


def plural(word: str) -> str:
    """Azərbaycan dilində cəm şəkilçisi (ahəng qanunu): dəftər → dəftərlər, kitab → kitablar."""
    for ch in reversed(word):
        if ch in "aıou":
            return word + "lar"
        if ch in "eəiöü":
            return word + "lər"
    return word + "lar"


def pick(rng, items):
    return items[rng.randrange(len(items))]


# ---------------- məsələ növləri ----------------
# Hər funksiya (rng, big, held_out) alır və (sual, addımlar, cavab, sympy_yoxlama) qaytarır.
# big=True → daha böyük ədədlər (testB); held_out=True → testB-yə ayrılmış cümlə formaları.

def arithmetic(rng, big, held_out):
    hi = 200 if big else 50
    kind = rng.randrange(4)
    if kind == 0:
        a, b, c = rng.randint(1, hi), rng.randint(2, 12), rng.randint(2, 12)
        expr, check = f"{a} + {b} · {c}", f"{a}+{b}*{c}"
        steps = [f"Əvvəl vurma: {b} · {c} = {b * c}", f"Sonra toplama: {a} + {b * c} = {a + b * c}"]
        ans = a + b * c
    elif kind == 1:
        c = rng.randint(2, 12)
        q = rng.randint(2, hi // 4 + 2)
        b = rng.randint(1, hi)
        a = b + c * q
        expr, check = f"({a} - {b}) : {c}", f"({a}-{b})/{c}"
        steps = [f"Əvvəl mötərizə: {a} - {b} = {a - b}", f"Sonra bölmə: {a - b} : {c} = {q}"]
        ans = q
    elif kind == 2:
        a, n, r = rng.randint(2, 9), rng.randint(2, 3), rng.randint(2, 15 if big else 10)
        expr, check = f"{a}^{n} + √{r * r}", f"{a}**{n}+sqrt({r * r})"
        steps = [f"Qüvvət: {a}^{n} = {a ** n}", f"Kök: √{r * r} = {r}", f"Toplama: {a ** n} + {r} = {a ** n + r}"]
        ans = a ** n + r
    else:
        a, b, c, d = rng.randint(hi, 3 * hi), rng.randint(2, 9), rng.randint(1, 15), rng.randint(1, 15)
        expr, check = f"{a} - {b} · ({c} + {d})", f"{a}-{b}*({c}+{d})"
        steps = [f"Əvvəl mötərizə: {c} + {d} = {c + d}", f"Sonra vurma: {b} · {c + d} = {b * (c + d)}",
                 f"Sonra çıxma: {a} - {b * (c + d)} = {a - b * (c + d)}"]
        ans = a - b * (c + d)
    forms = ["Hesablayın: {e} = ?", "{e} = ?", "{e} ifadəsinin qiymətini tapın."]
    if held_out:
        forms = ["{e} neçəyə bərabərdir?", "İfadəni hesablayın: {e}"]
    return pick(rng, forms).format(e=expr), steps, fr(ans), ("expr", check, Fraction(ans))


def fractions_(rng, big, held_out):
    hi = 15 if big else 9
    q1, q2 = rng.randint(2, hi), rng.randint(2, hi)
    p1, p2 = rng.randint(1, q1 - 1), rng.randint(1, q2 - 1)
    x, y = Fraction(p1, q1), Fraction(p2, q2)
    op = rng.randrange(4)
    if op in (0, 1):
        sign = "+" if op == 0 else "-"
        L = q1 * q2 // math.gcd(q1, q2)
        a1, a2 = p1 * (L // q1), p2 * (L // q2)
        res = x + y if op == 0 else x - y
        raw = a1 + a2 if op == 0 else a1 - a2
        steps = [f"Ortaq məxrəc: ƏKOB({q1}, {q2}) = {L}",
                 f"{p1}/{q1} = {a1}/{L}, {p2}/{q2} = {a2}/{L}",
                 f"{a1}/{L} {sign} {a2}/{L} = {raw}/{L}"]
        if math.gcd(abs(raw), L) > 1:
            steps.append(f"İxtisar edirik: {raw}/{L} = {fr(res)}")
    elif op == 2:
        sign, res = "·", x * y
        steps = [f"Surətlər vurulur: {p1} · {p2} = {p1 * p2}", f"Məxrəclər vurulur: {q1} · {q2} = {q1 * q2}"]
        if fr(res) != f"{p1 * p2}/{q1 * q2}":
            steps.append(f"İxtisar edirik: {p1 * p2}/{q1 * q2} = {fr(res)}")
    else:
        sign, res = ":", x / y
        steps = [f"Bölməni vurmaya çeviririk: {p1}/{q1} · {q2}/{p2} = {p1 * q2}/{q1 * p2}"]
        if fr(res) != f"{p1 * q2}/{q1 * p2}":
            steps.append(f"İxtisar edirik: {p1 * q2}/{q1 * p2} = {fr(res)}")
    expr = f"{p1}/{q1} {sign} {p2}/{q2}"
    check = f"Rational({p1},{q1}){ {'+': '+', '-': '-', '·': '*', ':': '/'}[sign] }Rational({p2},{q2})"
    forms = ["Hesablayın: {e} = ?", "{e} = ?"] if not held_out else ["Kəsrlərin qiymətini tapın: {e}"]
    return pick(rng, forms).format(e=expr), steps, fr(res), ("expr", check, res)


def linear(rng, big, held_out):
    hi = 60 if big else 20
    x0 = rng.randint(-hi // 2, hi)
    kind = rng.randrange(4)
    if kind == 0:
        a, b = rng.choice([i for i in range(-9, 10) if i not in (0,)]), rng.randint(-hi, hi)
        c = a * x0 + b
        eq = f"{lin(a, b)} = {c}"
        steps = [f"{fr(b)} ədədini sağa keçiririk: {lin(a, 0)} = {c} {signed(-b)}", f"{lin(a, 0)} = {c - b}"]
        if a != 1:
            steps.append(f"Hər tərəfi {a} ədədinə bölürük: x = {fr(Fraction(c - b, a))}")
    elif kind == 1:
        a, c = rng.randint(2, 9), rng.randint(1, 8)
        if a == c:
            a += 1
        b, d = rng.randint(-hi, hi), 0
        d = (a - c) * x0 + b
        eq = f"{lin(a, b)} = {lin(c, d)}"
        steps = [f"x-li hədləri sola, ədədləri sağa: {a}x - {c}x = {fr(d)} {signed(-b)}",
                 f"{lin(a - c, 0)} = {fr(d - b)}"]
        if a - c != 1:
            steps.append(f"x = {fr(Fraction(d - b, a - c))}")
    elif kind == 2:
        a, b, c = rng.randint(2, 7), rng.randint(1, 9), rng.randint(1, 6)
        if a == c:
            a += 1
        d = a * (x0 - b) - c * x0
        eq = f"{a}(x - {b}) = {lin(c, d)}"
        steps = [f"Mötərizəni açırıq: {a}x - {a * b} = {lin(c, d)}",
                 f"x-li hədləri sola, ədədləri sağa: {a}x - {c}x = {fr(d)} + {a * b}",
                 f"{lin(a - c, 0)} = {fr(d + a * b)}"]
        if a - c != 1:
            steps.append(f"x = {fr(Fraction(d + a * b, a - c))}")
    else:
        a = rng.randint(2, 6)
        x0 = a * rng.randint(-5, hi // 2)
        b = rng.randint(1, hi)
        c = x0 // a + b
        eq = f"x/{a} + {b} = {c}"
        steps = [f"{b} ədədini sağa keçiririk: x/{a} = {c} - {b} = {c - b}", f"Hər tərəfi {a} ədədinə vururuq: x = {(c - b) * a}"]
    forms = ["{e} tənliyini həll edin.", "Tənliyi həll edin: {e}"] if not held_out else ["x-i tapın: {e}", "{e} olarsa, x neçədir?"]
    left, right = eq.split(" = ")
    return pick(rng, forms).format(e=eq), steps, f"x = {x0}", ("solve", [f"({_py(left)})-({_py(right)})"], ["x"], [Fraction(x0)])


def quadratic(rng, big, held_out):
    hi = 20 if big else 12
    r1, r2 = rng.randint(-hi, hi), rng.randint(-hi, hi)
    a = 1 if rng.random() < 0.6 else rng.randint(2, 4)
    b, c = -a * (r1 + r2), a * r1 * r2
    D = b * b - 4 * a * c
    poly = ("x^2" if a == 1 else f"{a}x^2") + (f" {signed(b)}x" if b else "") + (f" {signed(c)}" if c else "")
    poly = poly.replace("+ 1x", "+ x").replace("- 1x", "- x")
    eq = f"{poly} = 0"
    lo, hi_ = sorted([r1, r2])
    steps = [f"a = {a}, b = {b}, c = {c}", f"D = b^2 - 4ac = {b * b} - {4 * a * c if 4 * a * c >= 0 else f'({4 * a * c})'} = {D}"]
    if D == 0:
        steps.append(f"D = 0, bir kök var: x = -b / 2a = {fr(Fraction(-b, 2 * a))}")
        ans = f"x = {lo}"
    else:
        sq = math.isqrt(D)
        steps += [f"√D = {sq}", f"x1 = ({-b} - {sq}) / {2 * a} = {lo}", f"x2 = ({-b} + {sq}) / {2 * a} = {hi_}"]
        ans = f"x1 = {lo}, x2 = {hi_}"
    forms = ["{e} tənliyini həll edin.", "Kvadrat tənliyi həll edin: {e}"] if not held_out else ["{e} tənliyinin köklərini tapın."]
    return pick(rng, forms).format(e=eq), steps, ans, ("solve", [_py(poly)], ["x"], sorted({Fraction(r1), Fraction(r2)}))


def system(rng, big, held_out):
    hi = 80 if big else 40
    x0, y0 = rng.randint(-hi // 2, hi), rng.randint(-hi // 2, hi)
    s, d = x0 + y0, x0 - y0
    eqs = f"x + y = {s}, x - y = {d}"
    steps = [f"Tənlikləri toplayırıq: 2x = {s} {signed(d)} = {s + d}", f"x = {s + d} : 2 = {x0}",
             f"Birinci tənlikdə yerinə qoyuruq: y = {s} - ({x0}) = {y0}"]
    forms = ["Sistemi həll edin: {e}", "{e} sistemini həll edin."] if not held_out else ["Tənliklər sistemi: {e}. x və y-i tapın."]
    return (pick(rng, forms).format(e=eqs), steps, f"x = {x0}, y = {y0}",
            ("solve", [f"x+y-({s})", f"x-y-({d})"], ["x", "y"], [Fraction(x0), Fraction(y0)]))


NAMES = ["Əli", "Leyla", "Nərgiz", "Kamran", "Aysel", "Orxan", "Günay", "Murad", "Zəhra", "Tural"]
ITEMS = [("dəftər", "qələm"), ("alma", "armud"), ("kitab", "jurnal"), ("çörək", "süd"), ("top", "kukla")]


def percent(rng, big, held_out):
    n = rng.choice(list(range(20, 401, 10)) if not big else list(range(500, 2001, 50)))
    p = rng.choice([5, 10, 20, 25, 30, 40, 50, 60, 75])
    part = Fraction(n * p, 100)
    if part.denominator != 1:
        return percent(rng, big, held_out)
    kind = rng.randrange(2)
    if kind == 0:
        forms = ["{n} ədədinin {p}%-ni tapın.", "{n} ədədinin {p}%-i neçədir?"] if not held_out else ["{n} ədədindən {p}% neçə edir?"]
        q = pick(rng, forms).format(n=n, p=p)
        steps = [f"{n} · {p} : 100 = {fr(part)}"]
        return q, steps, fr(part), ("expr", f"{n}*{p}/100", part)
    whole = rng.choice(["Sinifdə {n} şagird var. Onların {p}%-i qızdır. Sinifdə neçə oğlan var?",
                        "Bağda {n} ağac var. Onların {p}%-i almadır. Neçə ağac alma deyil?"] if not held_out else
                       ["Məktəbdə {n} şagird var, {p}%-i idmanla məşğul olur. Neçə şagird idmanla məşğul olmur?"])
    steps = [f"{p}%: {n} · {p} : 100 = {fr(part)}", f"Qalanı: {n} - {fr(part)} = {fr(n - part)}"]
    return whole.format(n=n, p=p), steps, fr(n - part), ("expr", f"{n}-{n}*{p}/100", n - part)


def word(rng, big, held_out):
    kind = rng.randrange(3)
    name = pick(rng, NAMES)
    if kind == 0:
        it1, it2 = pick(rng, ITEMS)
        p1, p2 = rng.randint(1, 20 if big else 9), rng.randint(1, 20 if big else 9)
        n1, n2 = rng.randint(2, 15 if big else 9), rng.randint(2, 15 if big else 9)
        t = (["Bir {a} {p1} manat, bir {b} {p2} manatdır. {n1} {a} və {n2} {b} neçə manata olar?",
              "{name} {n1} {a} və {n2} {b} aldı. {a} {p1} manat, {b} {p2} manatdır. Hamısı neçə manat etdi?"]
             if not held_out else ["Qiymətlər: {a} {p1} manat, {b} {p2} manat. {name} {n1} {a} və {n2} {b} üçün nə qədər ödəyər?"])
        q = pick(rng, t).format(a=it1, b=it2, p1=p1, p2=p2, n1=n1, n2=n2, name=name)
        steps = [f"{plural(it1).capitalize()}: {n1} · {p1} = {n1 * p1} manat", f"{plural(it2).capitalize()}: {n2} · {p2} = {n2 * p2} manat",
                 f"Cəmi: {n1 * p1} + {n2 * p2} = {n1 * p1 + n2 * p2} manat"]
        ans = n1 * p1 + n2 * p2
        return q, steps, f"{ans} manat", ("expr", f"{n1}*{p1}+{n2}*{p2}", Fraction(ans))
    if kind == 1:
        v, t1, t2 = rng.choice([40, 50, 60, 70, 80, 90] + ([110, 120] if big else [])), rng.randint(2, 6), rng.randint(2, 9)
        t = (["Qatar {t1} saatda {d} km yol gedir. Eyni sürətlə {t2} saatda neçə km gedər?",
              "Avtomobil {t1} saata {d} km getdi. Bu sürətlə {t2} saatda neçə km gedər?"]
             if not held_out else ["{t1} saatda {d} km gedən avtobus {t2} saatda nə qədər yol qət edər?"])
        q = pick(rng, t).format(t1=t1, t2=t2, d=v * t1)
        steps = [f"Sürət: {v * t1} : {t1} = {v} km/saat", f"Yol: {v} · {t2} = {v * t2} km"]
        return q, steps, f"{v * t2} km", ("expr", f"{v * t1}/{t1}*{t2}", Fraction(v * t2))
    total, k = rng.randint(20, 120 if big else 60), rng.randint(2, 6)
    given = rng.randint(1, total // k)
    t = (["{name} {total} konfet aldı və {k} dostunun hər birinə {g} konfet verdi. Neçə konfet qaldı?"]
         if not held_out else ["Qutuda {total} konfet var. {k} uşağın hər biri {g} konfet götürdü. Qutuda neçə konfet qaldı?"])
    q = pick(rng, t).format(name=name, total=total, k=k, g=given)
    steps = [f"Paylanan: {k} · {given} = {k * given}", f"Qalan: {total} - {k * given} = {total - k * given}"]
    return q, steps, str(total - k * given), ("expr", f"{total}-{k}*{given}", Fraction(total - k * given))


def _py(s: str) -> str:
    """Bizim yazını SymPy sintaksisinə çevirir: 3x^2 → 3*x**2, 2(x - 1) → 2*(x - 1)."""
    import re
    s = s.replace("^", "**").replace("·", "*").replace(":", "/")
    s = re.sub(r"(\d)\s*([a-z(])", r"\1*\2", s)
    return s


TYPES = {  # növ: (funksiya, pay)
    "Hesab": (arithmetic, 0.20), "Kəsr": (fractions_, 0.15), "Xətti tənlik": (linear, 0.20),
    "Kvadrat tənlik": (quadratic, 0.10), "Tənliklər sistemi": (system, 0.10),
    "Faiz": (percent, 0.10), "Mətnli məsələ": (word, 0.15),
}


def check_with_sympy(spec) -> bool:
    """Cavabı SymPy ilə müstəqil yoxlayır."""
    if spec[0] == "expr":
        _, text, expected = spec
        val = sp.sympify(text, locals={"Rational": sp.Rational, "sqrt": sp.sqrt})
        return sp.nsimplify(val) == sp.Rational(expected.numerator, expected.denominator)
    _, eqs, names, expected = spec
    syms = [sp.Symbol(n) for n in names]
    sol = sp.solve([sp.sympify(e) for e in eqs], syms, dict=True)
    if len(names) == 1:
        got = sorted({s[syms[0]] for s in sol})
        return got == [sp.Rational(e.numerator, e.denominator) for e in expected]
    return len(sol) == 1 and [sol[0][s] for s in syms] == [sp.Rational(e.numerator, e.denominator) for e in expected]


def answer_number(ans: str) -> str:
    import re
    return re.search(r"-?\d+(?:/\d+)?", ans).group(0)


def check_solution(y: dict, ans: str) -> bool:
    """Tənlik: SymPy həll edir və cavabdakı kökləri müqayisə edir."""
    import re
    syms = [sp.Symbol(n) for n in y["deyisenler"]]
    sol = sp.solve([sp.sympify(e) for e in y["tenlikler"]], syms, dict=True)
    got = [sp.Rational(Fraction(v)) for v in re.findall(r"=\s*(-?\d+(?:/\d+)?)", ans)]
    if len(syms) == 1:
        return sorted({d[syms[0]] for d in sol}) == sorted(set(got))
    return len(sol) == 1 and [sol[0][s] for s in syms] == got


def make_example(rng, kind: str, big=False, held_out=False, verify=True):
    func = TYPES[kind][0]
    q, steps, ans, spec = func(rng, big, held_out)
    if verify and not check_with_sympy(spec):
        raise ValueError(f"SymPy yoxlaması keçmədi: {q} → {ans}")
    body = "".join(f"Addım {i}: {s}\n" for i, s in enumerate(steps, 1)) + f"Cavab: {ans}"
    proof = ({"tip": "ifade", "ifade": spec[1]} if spec[0] == "expr"
             else {"tip": "tenlik", "tenlikler": spec[1], "deyisenler": spec[2]})
    return {"nov": kind, "sual": q, "hell": body, "cavab": ans, "yoxlama": proof}


# Telefonla sınanan 20 real misalın riyazi hissəsi — bunlar öyrətməyə heç vaxt düşmür
REAL20_CORES = [
    "12 + 7 · 3", "(48 - 18) : 6", "2^3 + √49", "125 - 5 · (8 + 4)", "1/3 + 1/4", "3/4 - 2/3",
    "2/5 · 15/4", "7/8 : 7/16", "2x + 3 = 11", "3x - 4 = 2x + 6", "5(x - 2) = 3x + 4", "x/3 + 2 = 6",
    "x^2 - 5x + 6 = 0", "x^2 - 9 = 0", "2x^2 + 3x - 2 = 0", "x + y = 10, x - y = 4",
    "4 dəftər və 5 qələm", "3 saatda 240 km", "30 şagird var. Onların 40%",
]


def is_real20(question: str) -> bool:
    return any(core in question for core in REAL20_CORES)


def generate(n: int, seed: int, big=False, held_out=False):
    """Növlərin payı saxlanılır. Sual təkrarlanmır; kiçik növdə yeni sual tapılmasa (200 cəhd),
    təkrar qəbul olunur (yalnız öyrətmə dəstində mümkündür, testlər ayrıca süzülür)."""
    rng = random.Random(seed)
    kinds = list(TYPES)
    weights = [TYPES[k][1] for k in kinds]
    out, seen = [], set()
    while len(out) < n:
        kind = rng.choices(kinds, weights)[0]
        for _ in range(200):  # əvvəl ucuz yoxlama (təkrar?), SymPy yalnız seçilən misal üçün
            ex = make_example(rng, kind, big, held_out, verify=False)
            if ex["sual"] not in seen and not is_real20(ex["sual"]):
                break
        if is_real20(ex["sual"]):
            continue
        y = ex["yoxlama"]
        spec = ("expr", y["ifade"], Fraction(answer_number(ex["cavab"]))) if y["tip"] == "ifade" else None
        if spec and not check_with_sympy(spec):
            raise ValueError(f"SymPy yoxlaması keçmədi: {ex['sual']}")
        if not spec and not check_solution(y, ex["cavab"]):
            raise ValueError(f"SymPy yoxlaması keçmədi: {ex['sual']}")
        seen.add(ex["sual"])
        out.append(ex)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200_000)
    ap.add_argument("--out", default="data")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(exist_ok=True)
    train_all = generate(int(args.n * 0.95), seed=1)
    test_a_pool = generate(int(args.n * 0.05) * 3, seed=2)
    train_q = {e["sual"] for e in train_all}
    test_a = [e for e in test_a_pool if e["sual"] not in train_q][: int(args.n * 0.05)]
    test_b = generate(int(args.n * 0.05), seed=3, big=True, held_out=True)
    for name, data in (("train", train_all), ("testA", test_a), ("testB", test_b)):
        with open(out / f"{name}.jsonl", "w", encoding="utf-8") as f:
            for e in data:
                f.write(json.dumps(e, ensure_ascii=False) + "\n")
        print(f"{name}: {len(data)} nümunə")


if __name__ == "__main__":
    main()
