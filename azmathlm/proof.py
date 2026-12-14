"""Sübut qatı: modelin cavabını SymPy ilə riyazi yoxlayır.

Tənlik üçün: modelin tapdığı x (və y) tənliyə yerinə qoyulur → sol tərəf − sağ tərəf = 0 olmalıdır.
Həmçinin SymPy tənliyi özü həll edir: model bütün kökləri tapıbmı?
İfadə üçün: SymPy ifadəni dəqiq (kəsrlərlə) hesablayır və modelin ədədi ilə müqayisə edir.
"""

import re
from fractions import Fraction

import sympy as sp


def answer_values(answer: str) -> dict:
    """'x1 = -5, x2 = 6' → {'x': [-5, 6]};  '46 manat' → {'_': [46]}."""
    out = {}
    pairs = re.findall(r"([a-z])\d*\s*=\s*(-?\d+(?:/\d+)?)", answer)
    if pairs:
        for name, val in pairs:
            out.setdefault(name, []).append(sp.Rational(Fraction(val)))
        return out
    nums = re.findall(r"-?\d+(?:/\d+)?", answer)
    return {"_": [sp.Rational(Fraction(n)) for n in nums]}


def prove(yoxlama: dict, answer: str) -> dict:
    """Qaytarır: {"ok": bool, "izah": [sübut sətirləri]}."""
    vals = answer_values(answer)
    lines = []
    if yoxlama["tip"] == "ifade":
        exact = sp.nsimplify(sp.sympify(yoxlama["ifade"], locals={"Rational": sp.Rational, "sqrt": sp.sqrt}))
        got = vals.get("_", [])
        ok = len(got) == 1 and got[0] == exact
        lines.append(f"SymPy dəqiq hesabladı: {yoxlama['ifade']} = {exact}")
        lines.append(f"Modelin cavabı: {got[0] if got else '—'} → {'eynidir ✓' if ok else 'fərqlidir ✗'}")
        return {"ok": ok, "izah": lines}

    names = yoxlama["deyisenler"]
    syms = [sp.Symbol(n) for n in names]
    eqs = [sp.sympify(e) for e in yoxlama["tenlikler"]]   # hər biri "= 0" formasında
    if any(n not in vals for n in names):
        return {"ok": False, "izah": ["Modelin cavabında dəyişən tapılmadı ✗"]}
    if len(names) == 1:                       # bir dəyişən: hər kökü yerinə qoy
        roots = vals[names[0]]
        ok = True
        for r in roots:
            res = sp.simplify(eqs[0].subs(syms[0], r))
            lines.append(f"{names[0]} = {r} yerinə qoyuldu → sol − sağ = {res} {'✓' if res == 0 else '✗'}")
            ok &= res == 0
        true_roots = sorted(set(sp.solve(eqs[0], syms[0])))
        full = sorted(set(roots)) == true_roots
        lines.append(f"SymPy-nin tapdığı bütün köklər: {true_roots} → {'model hamısını tapıb ✓' if full else 'uyğun deyil ✗'}")
        return {"ok": ok and full, "izah": lines}
    sub = {s: vals[n][0] for s, n in zip(syms, names)}   # sistem
    ok = True
    for e in eqs:
        res = sp.simplify(e.subs(sub))
        lines.append(f"{e} = 0 tənliyində {', '.join(f'{n} = {vals[n][0]}' for n in names)} → {res} {'✓' if res == 0 else '✗'}")
        ok &= res == 0
    return {"ok": ok, "izah": lines}
