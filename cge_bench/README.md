# CGE-Bench — Автономний застосунок порівняння LLM (`CGE-Studio`)

`cge-bench` — автономний Linux-застосунок із **2-віконним веб-інтерфейсом** (`FastAPI` + `uvicorn` + zero-build офлайн SPA на ES2022/HTML/CSS/SVG, **нуль зовнішніх CDN**, мова за замовчуванням — **UK** із перемикачем **UK / EN**) та **headless CLI** (`serve`, `doctor`, `models`, `catalog`, `run`, `report`, `upload`).

Застосунок індексує **усі 192 тести з `tspitbull1/CGE-Studio`** (`135` `scripts/run_*.py` + `11` додаткових eval/audit скриптів + `46` `tests/test_*.py`), автоматично визначає сумісність під обрані моделі та локальні активи й розділяє дві осі оцінювання: **виконання процесу (`ExecutionStatus`) ≠ науковий вердикт (`ScientificVerdict`)**.

> **Статус гілки / PR:** пакет `cge_bench/` наразі розміщений у гілці **`feat/standalone-bench-app`** (відкритий PR `#140`, поверх змерджених аудит-фіксів PR `#139`). До злиття PR `#140` у `main` використовуйте прапорець `--branch feat/standalone-bench-app` під час автономного встановлення або клонування цієї гілки.

---

## Зміст

- [Встановлення через термінал (Linux)](#встановлення-через-термінал-linux)
- [Команди CLI](#команди-cli)
- [Два вікна інтерфейсу](#два-вікна-інтерфейсу)
- [Принципи роботи та порівняння моделей](#принципи-роботи-та-порівняння-моделей)
- [Двоосьова система вердиктів](#двоосьова-система-вердиктів)
- [Передумови локальних активів і чесні обмеження](#передумови-локальних-активів-і-чесні-обмеження)
- [Завантаження результатів у GitHub (тільки власник)](#завантаження-результатів-у-github-тільки-власник)
- [Діагностика, тести та усунення несправностей](#діагностика-тести-та-усунення-несправностей)

---

## Встановлення через термінал (Linux)

### З клонованого репозиторію

```bash
git clone --branch feat/standalone-bench-app https://github.com/tspitbull1/CGE-Studio.git
cd CGE-Studio
bash cge_bench/install.sh
```

*(Після злиття PR `#140` у `main` достатньо `git clone https://github.com/tspitbull1/CGE-Studio.git`.)*

### Усі підтримувані прапорці `cge_bench/install.sh`

| Прапорець | Призначення |
| :--- | :--- |
| `--dry-run` | Показати план встановлення (шляхи, пристрій PyTorch, менеджер оточення) без змін на диску |
| `--cpu` | Примусово встановити CPU-only колесо PyTorch (`https://download.pytorch.org/whl/cpu`) |
| `--cuda` | Примусово встановити CUDA-колесо PyTorch (`cu124`: `https://download.pytorch.org/whl/cu124`) |
| `--branch <ref>` | Вказати гілку/тег для `git clone --depth 1` при автономному встановленні поза репозиторієм |
| `--repo <path>` | Явно вказати шлях до локального чекауту `CGE-Studio` |
| `--uninstall` | Видалити `venv` і лаунчер `~/.local/bin/cge-bench`, зберігаючи історію запусків і моделі |
| `--purge` | Разом із `--uninstall` також очистити дані, кеш і конфігурацію XDG |
| `-h`, `--help` | Показати довідку |

Приклади:

```bash
bash cge_bench/install.sh --dry-run
bash cge_bench/install.sh --cpu
bash cge_bench/install.sh --cuda
bash cge_bench/install.sh --branch feat/standalone-bench-app --repo ~/CGE-Studio
bash cge_bench/install.sh --uninstall
bash cge_bench/install.sh --uninstall --purge
```

Що робить інсталятор:
- автоматично визначає `CUDA` або `CPU` (за `nvidia-smi` / `/usr/local/cuda/bin/nvcc`, із можливістю перевизначення через `--cpu`/`--cuda`);
- використовує **`uv`** (з автоматичним fallback на **`python3 -m venv`**);
- створює ізольоване середовище у `$XDG_DATA_HOME/cge-bench/venv` (типово **`~/.local/share/cge-bench/venv`**) і встановлює залежності (`torch`, `fastapi`, `uvicorn`, `pydantic`, `psutil`, `httpx`, `numpy`, `transformers`, `huggingface_hub`, `tokenizers`, `pytest`, `cryptography`);
- створює виконуваний лаунчер **`~/.local/bin/cge-bench`** із прив'язаними `CGE_STUDIO_ROOT` та `PYTHONPATH`.

> **Порада:** для ізоляції стану (моделей, запусків, кешу HF, конфігу) підтримується змінна `CGE_BENCH_HOME=/abs/path`, а для зовнішніх активів — `CGE_STUDIO_ROOT` (`CGE_REPO_ROOT`), `CGE_DATA_DIR`, `GUPPYLM_DIR` та `HF_HOME`.

---

## Команди CLI

```bash
cge-bench doctor                                     # Діагностика CPU/RAM/GPU/активів та статусу GitHub
cge-bench doctor --json

cge-bench catalog                                    # Зведення по всіх 192 тестах каталогу
cge-bench catalog --model <id1>,<id2> --json         # Перевірка сумісності під конкретні моделі

cge-bench models list                                # Зареєстровані моделі
cge-bench models presets                             # Кураторські CPU-friendly пресети (6 моделей)
cge-bench models download sshleifer/tiny-gpt2        # Завантаження з HuggingFace Hub
cge-bench models register-local /path/to/model --name my-llm
cge-bench models register-api http://127.0.0.1:11434 llama3.2:1b --api-key "$KEY"
cge-bench models delete <model_id> [--remove-files]

cge-bench serve                                      # Локальний веб-сервер http://127.0.0.1:8765/
cge-bench serve --no-browser --host 127.0.0.1 --port 8765

cge-bench run --mode fast --device cpu --timeout 120 # Автоматично підібрані сумісні тести
cge-bench run --models <id1>,<id2> --mode standard --tests <test_id1>,<test_id2> --json

cge-bench report latest --fmt md --lang uk           # Друк у stdout: json | md | html | all
cge-bench report <run_id> --out-dir ./out --lang uk  # Повний бандл експорту (JSON / MD / HTML)

cge-bench upload latest --branch benchmark-results --dry-run
cge-bench upload <run_id> --branch benchmark-results # Тільки для власника tspitbull1
```

*Примітка щодо `models register-api`:* якщо endpoint недоступний (`probe_status != "ok"`), CLI відхиляє реєстрацію з кодом виходу `1`, а API-ключ ніколи не зберігається на диску і не потрапляє в логи.

---

## Два вікна інтерфейсу

Веб-інтерфейс працює локально без зовнішніх CDN, шрифтів чи аналітики; усі динамічні поля екрановані, а інтерфейс за замовчуванням відкривається **українською (`UK`)** із миттєвим перемиканням **`UK / EN`**.

1. **Вікно 1 (`#models` — Моделі та залізо):**
   - Проба середовища (`CPU`, `SIMD`, `RAM`, `disk`, `GPU/CUDA`, версії `PyTorch` і `transformers`) і локальних активів (`CGE_DATA`, `guppylm`, `MorbLM`).
   - 6 кураторських CPU-friendly пресетів:
     - `sshleifer/tiny-gpt2` (`0.1M`, `~0.2 GB`)
     - `HuggingFaceTB/SmolLM2-135M-Instruct` (`135M`, `~0.8 GB`)
     - `HuggingFaceTB/SmolLM2-360M-Instruct` (`360M`, `~1.6 GB`)
     - `Qwen/Qwen2.5-0.5B-Instruct` (`0.5B`, `~2.2 GB` — еталонна незалежна архітектура `CGE-Studio`)
     - `TinyLlama/TinyLlama-1.1B-Chat-v1.0` (`1.1B`, `~4.2 GB`)
     - `Qwen/Qwen2.5-1.5B-Instruct` (`1.5B`, `~6.0 GB`)
   - Пошук і завантаження будь-якої моделі з **HuggingFace Hub** із прогресом SSE.
   - Реєстрація локальних HuggingFace-директорій (`config.json`), чекпойнтів `.pt`/`.pth`, `.gguf` файлів і зовнішніх **OpenAI-сумісних / Ollama API**.
   - Автоматичне визначення архітектури та глибини доступу (`model.layers`, `transformer.h`, `model.decoder.layers`, `gpt_neox.layers`, `blocks`, white-box hooks / hidden states / gradients vs black-box API).

2. **Вікно 2 (`#arena` — Арена тестів і звіт):**
   - Матриця сумісності всіх **192 тестів** із фільтрами (`all` / `compatible` / `incompatible` / `stub`) та двомовними поясненнями причин пропуску.
   - Режими `fast` / `standard`, вибір `cpu` / `cuda`, налаштовуваний таймаут, живий журнал **SSE**, прогрес-бар і чисте скасування запуску (із коректним завершенням групи процесів та HTTP `404`/`200` семантикою).
   - Картки підсумків окремо для виконання (`PASSED`) та наукових осей (`POSITIVE`, `INCONCLUSIVE`, `NEGATIVE`, `RECORDED`, `STUB_EXCLUDED`).
   - Вбудовані офлайн SVG-графіки: розподіл двоосьових вердиктів, **порівняння всіх обраних моделей поруч (`pass / positive / latency / throughput`)**, теплова карта за сімействами.
   - Детальна таблиця результатів із колонкою моделі, автоматичний двомовний аналітичний висновок (`UK`/`EN`) із `head_to_head` дельтами й локальними експортами **JSON / Markdown / HTML** (standalone HTML без `<script>` і без CDN).

---

## Принципи роботи та порівняння моделей

### 1. Порівняння кількох локальних HF-моделей (`UniversalModelAdapter`)

Коли вибрано 1 або кілька локальних white-box HuggingFace-моделей (до **4** моделей одночасно), `UniversalModelAdapter` виконує паралельно-зіставний прогін **усіх обраних моделей** (як для `hf_adapted_pair`, так і для `hf_adapted_single`):

- **Токенізовані промпти:** використовується реальний набір `_PROBE_PROMPTS`, токенізований через локальний `AutoTokenizer.from_pretrained(..., local_files_only=True)` (`input_mode: "tokenizer_prompts"`). Детермінований fallback-ввід (`input_mode: "deterministic_fallback"`) активується **лише** тоді, коли синтетична або мінімальна директорія моделі не містить файлів токенізатора.
- **Вимірювані метрики (через forward hooks на 3 блоках `{0, N//2, N-1}`):**
  - час завантаження (`load_sec`), час forward-проходу (`forward_sec`) і пропускна здатність (`throughput_tok_s`);
  - ентропія розподілу останніх логітів (`mean_entropy`) і запас між top-1 та top-2 (`mean_logit_margin`);
  - анізотропія останніх прихованих станів (`hidden_anisotropy`, середня попарна косинусна подібність) і ефективний ранг (`hidden_effective_rank` через SVD);
  - стабільність косинусної подібності логітів після симетричного INT8-округлення (`int8_logit_cosine` — це округлення **логітів**, а не квантування ваг);
  - середні норми активацій на вибіркових шарах (`layer_mean_norms`) і перевірка скінченності виходів (`finite_outputs`).
- **Чесна атрибуція:**
  - кожен запис зберігає власні метрики кожної моделі у `metrics["per_model"][model_id]`, а `summary["by_model"]`, `model_comparison`, `head_to_head` (дельти `B - A` і `B / A`) та SVG-графіки відображають **усі порівнювані моделі без перенесення метрик Моделі A на Модель B**;
  - модель-агностичні тести (`NO_LLM` / `pytest`) та `stub`-записи лишаються з `model_id = None` (`no_llm`), щоб не спотворювати статистику моделей;
  - кожен адаптований HF-прогін явно позначається тегом **`HF_ADAPTED_NON_CANONICAL`** — він **не відтворює** канонічні алгоритми експериментів `GuppyLM`/`MorbLM` (SAE, ROME, TTT, Procrustes, верифікатори пам'яті), а дає відтворюваний white-box геометричний профіль довільної локальної LLM.

### 2. Black-box API (OpenAI-сумісні та Ollama)

- Для зовнішніх API-моделей (`black_box_only=True`) тести з білою скринькою (`WHITEBOX_HOOKS`, `WHITEBOX_GRAD`, `LOGITS_FSM`) чесно пропускаються з двомовним поясненням (`black_box_skipped`).
- Записи рівня **`TEXT_GEN_ONLY`** проходять реальний **HTTP-зонд генерації тексту** (`/v1/chat/completions` → fallback `/v1/completions` → Ollama `/api/generate`) на `_PROBE_PROMPTS` для вимірювання доступності, затримки та базової швидкості відповіді (без хуків, логітів і градієнтів).
- API-ключ використовується лише в оперативній пам'яті під час запиту, **ніколи** не записується в `llm_registry.json`, звіти чи логи.

### 3. Ізоляція репозиторію

Усі тести виконуються в окремій директорії артефактів із `PYTHONPATH`, ізольованим `HOME` (для скриптів, які звертаються до `~/CGE-Studio/reports/...`) і механізмом snapshot/restore для файлів під `reports/`, тому трековані звіти та залочені файли репозиторію не мутують. Результати фіксуються маніфестом **SHA-256** (включно з `compared_model_ids`).

---

## Двоосьова система вердиктів

Процес може успішно завершитись із кодом `0`, але наукова гіпотеза при цьому може бути спростована або невизначена. `cge-bench` завжди показує обидві осі окремо:

### Вісь 1 — Виконання (`ExecutionStatus`)

`PASSED` · `FAILED` · `ERROR` · `TIMEOUT` · `SKIPPED_INCOMPATIBLE` · `SKIPPED_MISSING_ASSET` · `EXCLUDED_STUB` · `CANCELLED`

### Вісь 2 — Науковий вердикт (`ScientificVerdict`)

| Вердикт | Значення |
| :--- | :--- |
| **`POSITIVE_SUPPORTED`** | Наукова гіпотеза підтримана згідно зі схемою звіту/порогами |
| **`POSITIVE_PASS`** | Тест/гейт із бінарним критерієм пройшов (`PASS` / `gate_pass=true`) |
| **`CONTRACT_VERIFIED`** | Пройдена перевірка контракту/інваріанта (`pytest`, lock, auditor `PASS` без помилок) |
| **`PARTIAL`** | Часткова підтримка (змішані під-вердикти або прогін `HF_ADAPTED_NON_CANONICAL`) |
| **`INCONCLUSIVE`** | Результат невизначений, або виявлено `CALIBRATION_FAILED` / нескінченні виходи |
| **`RECORDED_NO_THRESHOLD`** | Описовий скрипт без пререєстрованого порогу — пороги не вигадуються |
| **`ORACLE_CEILING_ONLY`** | Позитивний результат під `oracle_ceiling` / `verifier_slot_locked` (не компетенція читача LLM!) |
| **`NEGATIVE_FALSIFIED`** | Наукова гіпотеза спростована |
| **`NEGATIVE_FAIL`** | Провалений критерій `FAIL` або `pytest` (`exit 1`) |
| **`STUB_EXCLUDED`** | Заглушка (наприклад, `run:mem_reader_benchmark`) чесно виключена без вигаданих чисел |
| **`NOT_APPLICABLE`** | Науковий вердикт не застосовується (помилка, таймаут, скасування або пропуск) |

---

## Передумови локальних активів і чесні обмеження

Каталог налічує **192 тести** (`135` `run_script` + `11` `extra_eval` + `46` `pytest_suite`), із яких **1** — `STUB_EXCLUDED`. Не всі тести запускаються на "голому" Linux-хості без приватних артефактів проєкту:

| Ресурс / залежність | Скільки тестів потребує | Вплив за відсутності |
| :--- | :---: | :--- |
| `CGE_DATA` (`~/CGE_DATA` або `CGE_DATA_DIR`) | **122 / 192** | Канонічні прогони з датасетами/чекпойнтами позначаються як несумісні (`MISSING_CGE_DATA` / `MISSING_DATASET`) |
| `guppylm` (`~/guppylm` або `GUPPYLM_DIR`) | **113 / 192** | Канонічні `GuppyLM`/`MorbLM` скрипти пропускаються (`MISSING_GUPPYLM`) |
| `FGL locks` (`docs/FGL_PREREGISTRATION.json` / кеш) | **31 / 192** | Частина інваріантів `FGL-00..04` і залежних тестів потребує локального FGL-кешу |
| `writes_repo_report=True` | **147 / 192** | Працюють через ізольований runner із snapshot/restore та захопленням артефактів |
| `supports_multi_model=True` | **36 / 192** | Лише частина каталогу є крос-модельною; решта — одно-модельні або модель-агностичні |
| `torch` / `tokenizers` / `transformers` / `numpy` | `156` / `146` / `88` / `52` | Встановлюються автоматично через `install.sh` |
| `scipy` / `onnxruntime` | **18** / **1** | Опційні пакети; не встановлюються за замовчуванням у базовому `install.sh` (потрібні для відповідних спеціалізованих тестів) |

Додаткові чесні обмеження:
- **CPU RAM на FP32:** `_probe_single_hf_model` завантажує ваги в `float32`; великі моделі можуть швидко вичерпати RAM на CPU-only машинах (починайте з `tiny-gpt2`, `SmolLM2-135M/360M` або `Qwen2.5-0.5B`).
- **Адаптер vs канон:** `HF_ADAPTED_NON_CANONICAL` не замінює канонічні прогони `GuppyLM`/`MorbLM` на `CGE_DATA`; натомість `NO_LLM` (20) та портативні `pytest` (41–45 залежно від активів) виконуються напряму.
- **`hf_direct`:** передає `--model <local_path>` для скриптів, які підтримують прапорець (наприклад `run_v190_reader_audit.py`); скрипти з жорстко зашитими локальними артефактами `Qwen`/`Guppy` не підміняються мовчки і явно тегуються `HF_ADAPTED_NON_CANONICAL`, коли застосовується універсальний адаптер.
- **Конфлікти локальних шляхів:** деякі історичні скрипти `CGE-Studio` містять власні очікування щодо `datasets/*.jsonl` або локальних чекпойнтів — у такому разі `cge-bench` чесно повертає `SKIPPED_MISSING_ASSET` або `ERROR` замість підробки результатів.

---

## Завантаження результатів у GitHub (тільки власник)

Застосунок **повністю універсальний для будь-якого користувача Linux**: пошук і завантаження моделей, порівняння, аналіз, SVG-графіки та локальні експорти (**JSON / Markdown / HTML**) працюють без жодного GitHub-токена.

Пряме завантаження результатів у **`tspitbull1/CGE-Studio`** (гілка **`benchmark-results`**, ніколи не `main`/`master` і без `force: true`) захищене **потрійною серверною перевіркою власника**:
- `login.lower() == "tspitbull1"`
- `id == 353578039`
- `permissions.push == true`

Для всіх інших користувачів кнопка завантаження в UI заблокована, а сервер і CLI повертають **HTTP `403` / `FORBIDDEN`**. Токен зберігається локально з правами **`0600`** (`$XDG_CONFIG_HOME/cge-bench/github_token.json`) і ніколи не повертається в UI чи логи.

До завантажуваного бандлу `benchmarks/<run_id>/` входять:
- `run.json`
- `report_uk.md` та `report_en.md`
- `report_uk.html` та `report_en.html`
- `manifest.json` (із `manifest_sha256`, версією та комітом репозиторію)

---

## Діагностика, тести та усунення несправностей

| Симптом | Рішення |
| :--- | :--- |
| `cge-bench: command not found` | Додайте `~/.local/bin` до `PATH`: `export PATH="$HOME/.local/bin:$PATH"` |
| `ModuleNotFoundError: No module named 'cge_bench'` при запуску pytest | Запускайте з `PYTHONPATH=.`, наприклад: `PYTHONPATH=. ~/.local/share/cge-bench/venv/bin/pytest -v cge_bench/tests/` |
| Автономний `install.sh` не знаходить `cge_bench/` | До злиття PR `#140` передайте `--branch feat/standalone-bench-app` |
| Помилка завантаження HF-моделі офлайн | Вимкніть `HF_HUB_OFFLINE=1` або зареєструйте вже скачану директорію через `cge-bench models register-local` |
| Пропущено більшість тестів (`MISSING_CGE_DATA` / `MISSING_GUPPYLM`) | Це очікувано без приватних активів проєкту; вкажіть `CGE_DATA_DIR` та `GUPPYLM_DIR`, якщо вони є локально |
| Тест `scipy`/`onnxruntime` позначено `MISSING_DEPS` | Довстановіть у venv: `pip install scipy` або `pip install onnxruntime` |
| Нестача пам'яті на CPU | Оберіть менший пресет (`tiny-gpt2`, `SmolLM2-135M-Instruct`) або запустіть `--mode fast` |

Перевірка самого пакета `cge_bench`:

```bash
PYTHONPATH=. ~/.local/share/cge-bench/venv/bin/pytest -v cge_bench/tests/
bash cge_bench/e2e/run_e2e.sh --self-check
bash -n cge_bench/install.sh && bash cge_bench/install.sh --dry-run
```

> **Документація проєкту:** [`../README.md`](../README.md) · [`../docs/RESEARCH_ROADMAP.md`](../docs/RESEARCH_ROADMAP.md) · [`../docs/RESEARCH_GAP_REGISTER.md`](../docs/RESEARCH_GAP_REGISTER.md) · [`../REPRODUCIBILITY.md`](../REPRODUCIBILITY.md)
