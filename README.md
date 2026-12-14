# Vektor LLM layihəsi

## Qovluqlar

| Qovluq | Nə üçündür |
| --- | --- |
| `ocr/` | Kamera: səhifəni tapır, misalı oxuyur (OCR / VLM), SymPy ilə yoxlayır, səslə izah edir |
| `azmathlm/` | **AzMathLM** — sıfırdan öyrədilən riyaziyyat dil modeli + sübut notebook-u |
| `tutor/` | Dərslik köməkçisi: 5–11-ci sinif PDF-ləri, BM25 axtarış, veb interfeys |
| `sim/` | Simulyasiya: sual bankı, süni şagird |
| `policy/` | Qərar siyasətləri və müqayisə |
| `asr/` | Nitq tanıma |
| `llm/` | LLM fine-tune |
| `robot/` | Vektor + wire-pod + Jetson |
| `docs/` | Sənədlər, kömək jurnalı |
| `data/` | Yalnız açıq datasetlərin linkləri |

## Quraşdırma (Windows, bir dəfə)

1. **Tesseract OCR** proqramını quraşdırın:
   https://github.com/UB-Mannheim/tesseract/wiki
   Standart yer: `C:\Program Files\Tesseract-OCR\` — skript onu özü tapır.
2. VS Code-da bu qovluğu açın: **File → Open Folder → Vektor_LLM_layihesi**
3. Terminalda (Ctrl + `) Python paketlərini quraşdırın:

```
pip install -r requirements.txt
```

## İşə salmaq

### İzahlı rejim (Claude) — istənilən misal, addım-addım izah

1. https://console.anthropic.com saytında API açarı yaradın (ödənişlidir, claude.ai abunəliyindən ayrıdır).
2. PowerShell terminalında açarı təyin edin (hər yeni terminalda):

```
$env:ANTHROPIC_API_KEY = "sk-ant-..."
```

3. İşə salın:

```
cd ocr
python solve_math.py --camera                       # kamera: yaşıl çərçivə görünəndə SPACE
python solve_math.py --image samples/misallar.png   # şəkildən
```

### Offline rejim (internetsiz, izahsız)

```
python solve_math.py --camera --engine ocr
```

Testlər: `python -m pytest tests`

## Skript necə işləyir (addım-addım)

1. **Kamera / şəkil.** Kamerada kağız və ya ekran real vaxtda axtarılır və yaşıl çərçivə ilə göstərilir.
2. **Skaner** — `math_ocr/scanner.py`: ən böyük dördbucaqlı tapılır, perspektiv düzəldilir, kontrast artırılır (CLAHE).
3. **Həll:**
   - `ai` rejimi — `math_ocr/ai_solver.py`: şəkil Claude-a göndərilir; Claude misalı oxuyur, Azərbaycan dilində addım-addım həll edir və JSON qaytarır.
   - `ocr` rejimi — `preprocess.py` + `recognize.py` + `solver.py`: Tesseract oxuyur, SymPy hesablayır.
4. **Yoxlama** — `math_ocr/verify.py`: AI-ın cavabı SymPy ilə ayrıca hesablanır. Eyni çıxsa `✓`, fərqli çıxsa `⚠` göstərilir.
5. **Nəticə** terminalda addım-addım, kamerada isə qısa cavab ekranın aşağısında görünür. Hər həll `ocr/results/` qovluğuna yazılır.

## Qeydlər

- Model `CLAUDE_MODEL` mühit dəyişəni ilə dəyişdirilə bilər (standart: `claude-sonnet-5-5`).
- Sabahın alimləri üçün: layihədə Claude API istifadə olunursa, bu Forma 2A-da göstərilməlidir.
- Offline rejim əl yazısını və qüvvətləri (a²) zəif oxuyur.

## Offline izahlı rejim: `--engine latex` (pix2tex + SymPy)

API açarı və internet lazım deyil (yalnız ilk dəfə model yüklənir, ~100 MB).

**Quraşdırma (bir dəfə):**
```powershell
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install pix2tex
```
Python 3.8-də `pip install pix2tex` xəta versə, Python 3.10+ quraşdırın (və ya `conda create -n vektor python=3.10`).

**İşlətmək:**
```powershell
cd ocr
python solve_math.py --text "x^2-5x+6=0"                 # kamerasız yoxlama (pix2tex lazım deyil)
python solve_math.py --image samples/misallar.png --engine latex
python solve_math.py --camera --engine latex             # SPACE = həll et, Q = çıx
```

**Necə işləyir:**
1. `scanner.py` — kağızı/ekranı tapır, düzəldir
2. `latex_ocr.py` — sətirlərə bölür, pix2tex hər sətri LaTeX-ə çevirir (`a^{2}+b^{2}=10`)
3. `latex_to_sympy.py` — LaTeX → SymPy (`a**2+b**2 = 10`)
4. `steps.py` — misalın növünü tapır, həll edir, addım-addım izah yazır

**İzahlı növlər:** hesab və kəsrlər, xətti tənlik, kvadrat tənlik (diskriminant), xətti sistem,
qüvvət cəmləri (Nyuton düsturları, məs. a+b+c=4 … a⁴+b⁴+c⁴=?), sadələşdirmə.
Başqa növlərdə SymPy cavab tapır, amma izah qısa olur. Mətnli məsələləri (sözlə yazılmış) bu rejim başa düşmür.

## Lokal AI rejimi: `--engine local` (məsələlər üçün, Ollama + Qwen3-VL)

Sözlə yazılmış məsələləri də həll edir. Model öz kompüterinizdə işləyir: pulsuz, API açarı lazım deyil.

```powershell
winget install Ollama.Ollama
ollama pull qwen3-vl:8b          # 6 GB. RAM azdırsa: qwen3-vl:4b və  $env:OLLAMA_MODEL = "qwen3-vl:4b"
cd ocr
python solve_math.py --camera --engine local
```
Ollama açıqdırsa, `--engine` yazmasanız da bu rejim avtomatik seçilir.
Ekran kartı (GPU) yoxdursa, bir cavab 1–3 dəqiqə çəkə bilər. Cavab SymPy ilə ayrıca yoxlanılır (✓ / ⚠).
Bu, layihənin "öz LLM" hissəsi üçün də ilk addımdır: eyni model sonra Jetson Orin-də işlədilə bilər.

## Kamera + izah pəncərəsi və test dəsti (12.12.2026)

**Kamera (iki dəfə klik):** `kamera_basla.bat` — Ollama ilə işləyir. Kağızı göstər, yaşıl çərçivə görünəndə SPACE.
Həll "Izah" pəncərəsində Azərbaycan hərfləri ilə addım-addım görünür (Pillow lazımdır: `pip install pillow`).

**Test dəsti — "Nəticələr" bölməsi üçün faktiki rəqəmlər:**
1. Misalların şəkillərini `ocr/benchmark/sekiller/` qovluğuna qoy (01.jpg, 02.jpg, ...).
2. `ocr/benchmark/cavablar.csv` faylına hər şəklin növünü və düz cavabını yaz (indiki sətirlər nümunədir).
3. `test_destini_islet.bat` (və ya `python benchmark.py`) — bütün işləyən rejimlərdə həll edir.
4. Nəticə: `ocr/results/benchmark_<tarix>.csv` (hər misal) və `_xulase.txt` (rejim/növ üzrə düz cavab %, orta vaxt).

## Səsli rejim

1. `ses_qurasdir.bat` — paketləri quraşdırır (edge-tts, sounddevice, SpeechRecognition) və səsi yoxlayır.
2. `sesli_kamera.bat` — kamera + səs: **SPACE** = kameradakı məsələni həll et, **V** = səslə sual ver. Cavab Azərbaycan dilində səsləndirilir.
3. `sesli_sual.bat` — yalnız səs: Enter bas, sualı de, cavabı eşit.

Səs: Microsoft Edge az-AZ səsi (Banu; kişi səsi üçün `TTS_VOICE=az-AZ-BabekNeural`) — internet lazımdır.
Nitq tanıma: Google az-AZ (internet). Offline üçün: `pip install faster-whisper` (Whisper "small", GPU-da işləyir).

## İstifadə olunan açıq mənbəli layihələr

AzMathLM-in kodu bu layihə üçün yazılıb; hazır dil modeli istifadə olunmur. Kamera ilə oxuma hissəsində hazır VLM (Qwen3-VL) işlədilir.

| Layihə | Harada istifadə olunur |
|---|---|
| [karpathy/nanoGPT](https://github.com/karpathy/nanoGPT) | AzMathLM arxitekturası üçün nümunə (kod yenidən yazılıb) |
| [pytorch/pytorch](https://github.com/pytorch/pytorch) | AzMathLM-in öyrədilməsi |
| [sympy/sympy](https://github.com/sympy/sympy) | Verilənlərin yoxlanması, sübut qatı, addım-addım həll |
| [opencv/opencv](https://github.com/opencv/opencv) | Səhifənin tapılması, perspektiv, CLAHE |
| [tesseract-ocr/tesseract](https://github.com/tesseract-ocr/tesseract) | Klassik OCR |
| [lukas-blecher/LaTeX-OCR](https://github.com/lukas-blecher/LaTeX-OCR) | Düstur OCR (pix2tex) |
| [ollama/ollama](https://github.com/ollama/ollama) | Modelin kompüterdə lokal işlədilməsi |
| [QwenLM/Qwen3-VL](https://github.com/QwenLM/Qwen3-VL) | Şəkildən oxuma (VLM-OCR), hazır model |
| [rany2/edge-tts](https://github.com/rany2/edge-tts) | Azərbaycan dilində səsləndirmə |
| [Uberi/speech_recognition](https://github.com/Uberi/speech_recognition) | Səsli sualın mətnə çevrilməsi |
| [SYSTRAN/faster-whisper](https://github.com/SYSTRAN/faster-whisper) | Oflayn nitq tanıma (əlavə) |
| [spatialaudio/python-sounddevice](https://github.com/spatialaudio/python-sounddevice) | Mikrofondan yazma |
| [nateshmbhat/pyttsx3](https://github.com/nateshmbhat/pyttsx3) | Oflayn səsləndirmə (ehtiyat) |
| [py-pdf/pypdf](https://github.com/py-pdf/pypdf) | Dərslik PDF-lərindən mətn çıxarma |

## GitHub-a yükləmək
1. github.com-da boş repozitoriya yaradın (README əlavə etmədən).
2. `github_yukle.bat` faylını iki dəfə klikləyin və repozitoriyanın linkini yapışdırın.
