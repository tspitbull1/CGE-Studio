# CGE-Bench — Автономний застосунок порівняння LLM (`CGE-Studio`)

`cge-bench` — це автономний Linux-застосунок із **2 вікнами** (веб-інтерфейс без зовнішніх CDN + CLI), який об’єднує **всі 192 тести з `tspitbull1/CGE-Studio`** (`135` `scripts/run_*.py` + `11` додаткових eval/audit скриптів + `46` `tests/test_*.py`), автоматично підбирає сумісні тести під обрані мовні моделі та формує двоосьовий звіт (**Execution `PASSED` ≠ Scientific `POSITIVE`**).

## Швидке встановлення через термінал (Linux)

```bash
git clone https://github.com/tspitbull1/CGE-Studio.git
cd CGE-Studio
bash cge_bench/install.sh
```

Перевірка без внесення змін (`--dry-run`) і видалення (`--uninstall`):

```bash
bash cge_bench/install.sh --dry-run
bash cge_bench/install.sh --uninstall        # зберігає історію запусків та моделі
bash cge_bench/install.sh --uninstall --purge
```

Інсталятор автоматично:
- визначає `CUDA` або `CPU` версію PyTorch;
- використовує `uv` (з fallback на `python3 -m venv`);
- створює ізольоване середовище у `$XDG_DATA_HOME/cge-bench/venv` (`~/.local/share/cge-bench/venv`);
- додає виконуваний лаунчер `~/.local/bin/cge-bench`.

## Запуск

```bash
cge-bench doctor          # перевірка CPU/RAM/GPU/активів та статусу GitHub
cge-bench catalog         # перегляд усіх 192 тестів каталогу
cge-bench serve           # запуск 2-віконного інтерфейсу на http://127.0.0.1:8765/
cge-bench serve --no-browser --port 8765   # headless / SSH
cge-bench run --mode fast # запуск підібраних тестів у терміналі
cge-bench report <run_id> --out-dir ./out --lang uk
```

## Два вікна застосунку

1. **Вікно 1 (`#models` — Моделі та залізо):**
   - Проба заліза (`CPU`, `SIMD`, `RAM`, `disk`, `GPU/CUDA`) і локальних активів (`CGE_DATA`, `guppylm`, `MorbLM`).
   - Кураторські CPU-friendly пресети (`sshleifer/tiny-gpt2`, `SmolLM2-135M/360M`, `Qwen2.5-0.5B/1.5B`, `TinyLlama-1.1B`).
   - Пошук і завантаження будь-якої моделі з **HuggingFace Hub** із прогресом SSE та скасуванням.
   - Реєстрація локальних HF директорій, `.pt`/`.pth` чекпойнтів, `.gguf` файлів і зовнішніх **OpenAI/Ollama API**.
   - Автоматичне визначення архітектури та глибини доступу (`model.layers`, `transformer.h`, `hooks`, `HS`, `grad`, `black-box`).

2. **Вікно 2 (`#arena` — Арена тестів і звіт):**
   - Автоматична фільтрація та вибір сумісних тестів зі 192 із двомовними поясненнями причин пропуску.
   - Запуск порівняння 1 або кількох моделей із живим журналом SSE, таймаутами та чистим скасуванням.
   - Двоосьова оцінка: окремо **PASSED (виконання)** та **POSITIVE / INCONCLUSIVE / NEGATIVE / RECORDED / CONTRACT_VERIFIED / STUB_EXCLUDED**.
   - Вбудовані офлайн SVG-графіки, детальні логи, двомовний висновок (`UK` / `EN`) та локальні експорти **JSON / Markdown / HTML**.

## Завантаження результатів у GitHub (тільки власник)

Застосунок **повністю універсальний для будь-якого користувача Linux**: завантаження моделей, порівняння, аналіз, графіки та локальні експорти працюють без жодних облікових даних GitHub.

Пряме завантаження результатів у `tspitbull1/CGE-Studio` (гілка `benchmark-results`, ніколи не `main`/`master` і без force-push) **заблоковано потрійною перевіркою власника**:
- `login.lower() == "tspitbull1"`
- `user_id == 353578039`
- `permissions.push == true`

Для всіх інших користувачів кнопка завантаження заблокована в інтерфейсі, а сервер повертає `HTTP 403`. Токен зберігається локально з правами `0600` і ніколи не повертається в UI чи логи.
