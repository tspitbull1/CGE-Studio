import json
from datetime import datetime
from pathlib import Path

DATA_DIR = Path.home() / "CGE_DATA"

def _r(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}

def build_master_report() -> Path:
    base = _r(DATA_DIR / "experiments/EXP-BASE-001/summary.json")
    geom = _r(DATA_DIR / "experiments/EXP-DIAG-001/geometry_summary.json")
    it_r = _r(DATA_DIR / "experiments/EXP-ITER-001/iterative_summary.json")
    lab = _r(DATA_DIR / "experiments/EXP-LAB-001/lab_summary.json")
    adv = _r(DATA_DIR / "experiments/EXP-ADV-001/advanced_summary.json")
    don = _r(DATA_DIR / "donor_analysis/EXP-DONOR-001/donor_summary.json")
    plato = _r(DATA_DIR / "donor_analysis/EXP-PLATO-001/platos_key.json")
    opt = _r(DATA_DIR / "experiments/EXP-OPT-002/opt_summary.json")
    spar_md = DATA_DIR / "knowledge_base/Sparring_Report_v02.md"

    lines = [
        "# 📘 Повний лабораторний звіт CGE Studio v1.1 (GuppyLM → MorbLM)",
        f"- **Оновлено:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "",
        "---",
        "## 1. Базова оцінка (Baseline Evaluation)",
        "- **Що це за тест:** Перевірка еталонної `GuppyLM` на 240 українських завданнях (180 із рідного домену `eval.jsonl` + 60 загального контролю) без жодних змін ваг.",
        f"- **Результат:** Точність **{base.get('overall_accuracy', '—')}%**, швидкість **{base.get('avg_tok_per_sec', '—')} tok/s**.",
        "",
        "## 2. Геометрична діагностика та LASER (SVD-очищення)",
        "- **Що це за тест:** Вимірює норми активацій, ефективний ранг (скільки вимірів із 384 реально використовує модель) та перевіряє **LASER** — відкидання шумових сингулярних компонент в останньому FFN без навчання.",
        f"- **Результат:** Base loss = `{geom.get('base_loss_20', '—')}`, LASER 50% = `{geom.get('laser_last_ffn_down', {}).get('keep_50pct', {}).get('loss', '—')}`.",
        "",
        "## 3. Iterative Computation (ідея Basil / рекурентний прохід)",
        "- **Що це за тест:** Повторно пропускає прихований стан через останній Transformer-блок зі збереженням норми вектора (принцип `Eq. 4`), щоб перевірити, чи допомагає моделі «подумати двічі» без навчання.",
        f"- **Результат:** R1 (стандарт) = `{it_r.get('runs', {}).get('R1_standard', {}).get('avg_loss', '—')}`, R2 (+1 прохід + норма) = `{it_r.get('runs', {}).get('R2_1extra_norm', {}).get('avg_loss', '—')}`.",
        "",
        "## 4. Лабораторія без навчання (LASER, Norm Calibration Eq. 4, Angular De-collapse)",
        "- **Що це за тест:** Порівнює 4 методи втручання в активації та ваги на валідаційній вибірці без донавчання.",
        f"- **Результат:** Найкращий метод — **`{lab.get('best_intervention', {}).get('method', '—')}`** (Δ loss = `{lab.get('best_intervention', {}).get('delta', '—')}`).",
        "",
        "## 5. Розширені методи v1.1 (LoReFT, BOFT/OFT, DoRA, Adaptive Angular Steering, Sparse Feature Circuits)",
        "- **Що це за тест:** Тестує хірургічне навчання представлень (**LoReFT**), ортогональне обертання ваг (**BOFT/OFT**), роздільну адаптацію кута й норми (**DoRA**), 2D-обертання активацій (**Adaptive Angular Steering**) та приглушення шумових каналів (**Sparse Feature Circuits**) за `assistant-only loss` (практика **Lyra**).",
        f"- **Базовий assistant-only val loss:** `{adv.get('base_val_loss', '—')}`",
        "",
        "| Метод | Навчених параметрів | Val Loss | Δ vs Base |",
        "| :--- | :---: | :---: | :---: |",
    ]
    for r in adv.get("results", []):
        lines.append(f"| {r['method']} | {r['params_trained']} | {r['val_loss']} | {r['delta']:+.4f} |")

    lines += [
        "",
        "## 6. Порівняння з донором (LapaLM) та Plato's Key (CKA + Orthogonal Procrustes)",
        "- **Що це за тест:** Рівень 1 — порівняння точності відповідей `GuppyLM` vs `lapa:latest`. Рівень 2 (**Plato's Key**) — вимірювання геометричної схожості (**CKA**) та похибки ортогонального вирівнювання (**Procrustes**) на відкладених прикладах.",
        f"- **Результат (поведінка):** GuppyLM = **{don.get('guppy_accuracy', '—')}%** | Донор `{don.get('donor_model', 'lapa:latest')}` = **{don.get('donor_accuracy', '—')}%**.",
        f"- **Результат (Plato's Key):** Пара `{plato.get('pair', '—')}` → **CKA = `{plato.get('cka_linear', '—')}`**, Procrustes held-out residual = **`{plato.get('procrustes_heldout_residual', '—')}`**.",
        "",
        "## 7. Фінальний спаринг: GuppyLM vs MorbLM v0.2",
        "- **Що це за тест:** Чесне порівняння еталонної `GuppyLM` та оптимізованої `MorbLM v0.2` на всіх 240 завданнях (включно з закритими 60 `held-out`).",
    ]
    if spar_md.exists():
        lines.append("")
        lines.append(spar_md.read_text(encoding="utf-8"))

    out_path = DATA_DIR / "knowledge_base/Full_Research_Report.md"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path
