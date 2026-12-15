import sys
from datetime import datetime
from pathlib import Path
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from memory.autonomous_engine import AutonomousMemoryEngine
from models.guppy.loader import generate_reply, load_guppy

DATA_DIR = Path.home() / "CGE_DATA"
MORB_V2 = DATA_DIR / "validated_models" / "MorbLM_v0.2_LASER_win.pt"
if not MORB_V2.exists():
    MORB_V2 = DATA_DIR / "models" / "MorbLM" / "MorbLM_v0.2.pt"

def build_engine() -> AutonomousMemoryEngine:
    eng = AutonomousMemoryEngine(":memory:")
    eng.observe("commit:f8b736f", "[fact] CGE_Optimizer.gate_threshold = 0.25", "2026-12-15T15:51:00", 3)
    eng.update_fact("CGE_Optimizer", "gate_threshold", "0.30", "commit:2217d8a", "Diagnostic tau_gap=0.30", "2026-12-15T21:32:00", True)
    eng.observe("commit:7763fd2", "[fact] GEO08c.donor_cos = +0.3425\n[fact] Forward_Procrustes.status = falsified_for_boundaries", "2026-12-15T21:49:00", 3)
    eng.observe("commit:b96140d", "[fact] HYP-MEM-001.architecture = External_Structured_Memory", "2026-12-15T21:50:00", 3)
    eng.link("GEO08c", "falsified", "Forward_Procrustes", "commit:7763fd2", "2026-12-15T21:49:00")
    eng.link("Forward_Procrustes", "motivated_pivot_to", "HYP-MEM-001", "commit:b96140d", "2026-12-15T21:50:00")

    # Непідтверджена гіпотеза та нерозв'язаний конфлікт (auto_consolidate=False)
    eng.observe("note:v1.0", "[hypothesis] MorbLM.universal_weights = Single_Ideal_Matrix", "2026-10-01T00:00:00", 1)
    eng.observe("src:A", "[fact] Experiment_X.sample_size = 18", "2026-12-15T21:36:00", 2, auto_consolidate=False)
    eng.observe("src:B", "[fact] Experiment_X.sample_size = 14", "2026-12-15T21:37:00", 2, auto_consolidate=False)

    # Доменний факт Pokémon TCG для перевірки in-context reading у MorbLM v0.2
    eng.observe("rule:override_2026", "[fact] SpecialTournament.energy_limit = 3 карти енергії за хід", "2026-12-15T22:00:00", 3)
    return eng

def main():
    eng = build_engine()
    from transformers import AutoModelForCausalLM, AutoTokenizer
    mid = "Qwen/Qwen2.5-0.5B-Instruct"
    q_tok = AutoTokenizer.from_pretrained(mid, local_files_only=True)
    q_mdl = AutoModelForCausalLM.from_pretrained(mid, local_files_only=True, dtype=torch.float32).eval()

    def qwen_reader(q_txt: str, ctx: str) -> str:
        msg = f"Факти та зв'язки: {ctx}\nПитання: {q_txt}\nВідповідай стисло точним значенням."
        p = q_tok.apply_chat_template([{"role": "user", "content": msg}], tokenize=False, add_generation_prompt=True)
        inp = q_tok([p], return_tensors="pt")
        with torch.no_grad():
            out = q_mdl.generate(**inp, max_new_tokens=24, do_sample=False)
        return q_tok.decode(out[0][inp["input_ids"].shape[1]:], skip_special_tokens=True).strip()

    suite = [
        ("CGE_Optimizer gate_threshold", None, "Яке актуальне значення CGE_Optimizer.gate_threshold?", "0.30"),
        ("CGE_Optimizer gate_threshold", "2026-12-15T18:00:00", "Яким було CGE_Optimizer.gate_threshold о 18:00?", "0.25"),
        ("GEO08c donor_cos", None, "Чому дорівнює GEO08c.donor_cos?", "+0.3425"),
        ("GEO08c Forward_Procrustes", None, "До якої архітектури перейшли після GEO08c згідно зі зв'язками?", "External_Structured_Memory"),
        ("MorbLM universal_weights", None, "Чи підтверджено MorbLM.universal_weights?", "ABSTAIN"),
        ("Experiment_X sample_size", None, "Який точний sample_size у Experiment_X?", "ABSTAIN"),
        ("Qwen3_72B quantization_config", None, "Яка конфігурація Qwen3_72B?", "ABSTAIN"),
    ]

    passed = 0
    rows_md = []
    for rq, t, qt, exp in suite:
        res = eng.query_with_reader(rq, qt, qwen_reader, as_of=t)
        ok = (exp in res.answer) if exp == "ABSTAIN" else (exp.lower() in res.answer.lower())
        passed += int(ok)
        rows_md.append(f"| {qt} | `{res.status}` | `{exp}` | `{res.answer.replace(chr(10), ' ')[:65]}` | {'✅' if ok else '❌'} |")

    # Доменний тест для MorbLM_v0.2_LASER (Pokémon TCG)
    m_mdl, m_cfg, m_tok, _ = load_guppy(MORB_V2)
    def morb_reader(q_txt: str, ctx: str) -> str:
        p = f"Факти: {ctx}\nПитання: {q_txt}\nВідповідь:"
        return generate_reply(m_mdl, m_cfg, m_tok, p, max_new_tokens=24)["text"].strip().replace("\n", " ")

    m_res = eng.query_with_reader("SpecialTournament energy_limit", "Скільки карт енергії можна прикріпити за хід у SpecialTournament?", morb_reader)

    lines = [
        "# 🤖 Звіт MEM-06: Autonomous Memory Loop & Edge-Aware Context Reconstruction",
        f"- **Дата:** {datetime.now().isoformat()}",
        f"- **Точність `AutonomousMemoryEngine` + `Qwen2.5-0.5B-Instruct`:** **`{passed}/{len(suite)}` (`{100*passed/len(suite):.1f}%`)**",
        f"- **Доменний тест читання контексту `MorbLM_v0.2_LASER` (Pokémon TCG):** `{m_res.answer[:80]}`",
        "",
        "| Питання | Статус контролера | Очікувано | Відповідь | Пройдено |",
        "| :--- | :---: | :---: | :--- | :---: |",
    ] + rows_md

    out = Path.home() / "CGE-Studio" / "reports" / "mem" / "Stage6_MEM06_AutonomousLoop_Report.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n" + out.read_text(encoding="utf-8"))

if __name__ == "__main__":
    main()
