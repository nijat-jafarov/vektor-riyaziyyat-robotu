# AzMathLM — sıfırdan öyrədilən riyaziyyat dil modeli

Hazır model istifadə olunmur. Çəkilər təsadüfi başlayır və yalnız bizim yaratdığımız verilənlərlə öyrədilir.

| Fayl | Nə edir |
|---|---|
| `generator.py` | 7 növ məsələ + Azərbaycan dilində addım-addım həll; hər cavab SymPy ilə yoxlanılır. Train / Test A / Test B |
| `model.py` | Simvol tokenizatoru (101 simvol) və GPT tipli Transformer (6 qat, 6 baş, d=384, ≈10.7M parametr) |
| `train.py` | AdamW, ısınma + kosinus, itki yalnız həll hissəsində; `checkpoints/loss_log.csv` |
| `evaluate.py` | Test A, Test B və 20 real misal üzrə düz cavab faizi (növ üzrə) |
| `proof.py` | Sübut qatı: cavab tənliyə yerinə qoyulur və ya SymPy ilə dəqiq hesablanır |
| `AzMathLM_subut.ipynb` | Hər şeyi bir yerdə göstərən notebook (kod içindədir). Colab-da Run all |
| `solve.py` | Öyrədilmiş modellə həll: `python solve.py "2x + 3 = 11 tənliyini həll edin."` |

## Öyrətmə
- **Kompüterdə (RTX 4050):** `azmathlm_oyret.bat` faylını iki dəfə klikləyin.
- **Colab (T4):** `AzMathLM_Colab.ipynb` faylını açın.

## Sınaq qeydi (13.12.2026)
Kod sandbox-da CPU ilə yoxlanıldı: kiçik model (0.41M), 1500 addım, 19 000 misal, 7.5 dəq.
İtki 4.64 → 0.24 düşdü. Model formanı öyrəndi, hesablamanı öyrənmədi: Test A 1/100, real20 2/20.
Bu, yalnız kodun işlədiyini göstərir. Əsl nəticələr tam öyrətmədən sonra yazılacaq.

## Sübut notebook-u (14.12.2026)
`AzMathLM_subut_CPU_sinaq.ipynb` — notebook-un CPU-da tam icrası (kiçik nümayiş modeli, 0.41M, 8.5 dəq):
verilənlərin 4000/4000-i SymPy ilə düz; Test/Train kəsişməsi 0; Real 20 sızması 0;
sübut qatı 418/418 səhv cavabı tutdu; dəqiqlik 0.5% — kiçik model hesablamağı öyrənmədi.
Real dəqiqlik rəqəmləri yalnız tam model GPU-da öyrədiləndən sonra.
