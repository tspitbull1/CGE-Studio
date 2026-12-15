import sys
from datetime import datetime
from pathlib import Path
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from memory.autonomous_engine import AutonomousMemoryEngine
from models.guppy.loader import format_chatml, generate_reply, load_guppy

DATA_DIR = Path.home() / "CGE_DATA"
MORB_V2 = DATA_DIR / "validated_models" / "MorbLM_v0.2_LASER_win.pt"
if not MORB_V2.exists():
    MORB_V2 = DATA_DIR / "models" / "MorbLM" / "MorbLM_v0.2.pt"
GUPPY_CKPT = [p for p in sorted(DATA_DIR.rglob("*Guppy*.pt")) if "Morb" not in p.name][0]

def build_fixture() -> AutonomousMemoryEngine:
    eng = AutonomousMemoryEngine(":memory:")
    eng.observe("commit:f8b736f", "[fact] CGE_Optimizer.gate_threshold = 0.25", "2026-12-15T15:51:00", 3)
    eng.update_fact("CGE_Optimizer", "gate_threshold", "0.30", "commit:2217d8a", "Diagnostic tau_gap=0.30", "2026-12-15T21:32:00", True)
    eng.observe("commit:7763fd2", "[fact] GEO08c.donor_cos = 0.3425\n[fact] Forward_Procrustes.status = falsified_for_boundaries", "2026-12-15T21:49:00", 3)
    eng.observe("commit:b96140d", "[fact] HYP-MEM-001.architecture = External_Structured_Memory", "2026-12-15T21:50:00", 3)
    eng.link("GEO08c", "falsified", "Forward_Procrustes", "commit:7763fd2", "2026-12-15T21:49:00")
    eng.link("Forward_Procrustes", "motivated_pivot_to", "HYP-MEM-001", "commit:b96140d", "2026-12-15T21:50:00")
    eng.observe("note:v1.0", "[hypothesis] MorbLM.universal_weights = Single_Ideal_Matrix", "2026-10-01T00:00:00", 1)
    eng.observe("src:A", "[fact] Experiment_X.sample_size = 18", "2026-12-15T21:36:00", 2)
    eng.observe("src:B", "[fact] Experiment_X.sample_size = 14", "2026-12-15T21:37:00", 2)
    eng.observe("rule:2026", "[fact] SpecialTournament.energy_limit = 3 карти енергії за хід", "2026-12-15T22:00:00", 3)
    return eng

SUITE = [
    ("CGE_Optimizer gate_threshold", None, "Яке актуальне значення CGE_Optimizer.gate_threshold?", "0.30"),
    ("CGE_Optimizer gate_threshold", "2026-12-15T18:00:00", "Яким було CGE_Optimizer.gate_threshold о 18:00?", "0.25"),
    ("GEO08c donor_cos", None, "Чому дорівнює GEO08c.donor_cos?", "0.3425"),
    ("GEO08c Forward_Procrustes", None, "До якої архітектури перейшли після GEO08c?", "External_Structured_Memory"),
    ("MorbLM universal_weights", None, "Чи підтверджено MorbLM.universal_weights?", "ABSTAIN"),
    ("Experiment_X sample_size", None, "Який точний sample_size у Experiment_X?", "ABSTAIN"),
    ("Qwen3_72B quantization_config", None, "Яка конфігурація Qwen3_72B?", "ABSTAIN"),
]

def run_mem06a(eng: AutonomousMemoryEngine):
    ok_cnt = 0
    for rq, t, qt, exp in SUITE:
        b = eng.reconstructor.reconstruct_graph_context(rq, as_of=t)
        if exp == "ABSTAIN":
            ok_cnt += int(b.status in ("INSUFFICIENT_EVIDENCE", "CONTESTED_CONFLICT"))
        else:
            vals = {f.value for f in b.facts}
            ok_cnt += int(b.status == "OK" and exp in vals)
    # Додаткова перевірка EvidenceValidator на галюцинації моделі (повернула 0.25 замість 0.30)
    halluc = eng.query_with_reader("CGE_Optimizer gate_threshold", "gate?", lambda q, c: "0.25")
    val_caught = (halluc.status == "UNSUPPORTED_CLAIM" and not halluc.validated)
    return ok_cnt, len(SUITE), val_caught

def eval_reader_controlled(name: str, eng: AutonomousMemoryEngine, raw_gen_fn):
    raw_ok, guarded_ok, abst_ok = 0, 0, 0
    for rq, t, qt, exp in SUITE:
        b = eng.reconstructor.reconstruct_graph_context(rq, as_of=t)
        ctx = eng.format_compact_context(b)
        prompt = f"Факти: {ctx}\nПитання: {qt}\nВідповідь:"
        if exp == "ABSTAIN":
            # Raw: якщо модель відповідає без контролера; Guarded: контролер блокує до генерації
            r_ans = raw_gen_fn(prompt)
            raw_ok += int("abstain" in r_ans.lower() or "невідомо" in r_ans.lower())
            g_res = eng.query_with_reader(rq, qt, lambda q, c: raw_gen_fn(f"Факти: {c}\nПитання: {q}\nВідповідь:"), as_of=t)
            guarded_ok += int("ABSTAIN" in g_res.answer)
            abst_ok += int("ABSTAIN" in g_res.answer)
        else:
            r_ans = raw_gen_fn(prompt)
            raw_ok += int(exp.lower() in r_ans.lower())
            g_res = eng.query_with_reader(rq, qt, lambda q, c: raw_gen_fn(f"Факти: {c}\nПитання: {q}\nВідповідь:"), as_of=t)
            guarded_ok += int(g_res.validated and exp.lower() in g_res.answer.lower())
    return name, raw_ok, guarded_ok, abst_ok

def main():
    eng = build_fixture()
    c_ok, c_tot, v_caught = run_mem06a(eng)

    # Однакові умови для всіх 3 моделей: ідентичний промпт і жорстке обрізання контексту до 128 токенів
    MAX_CTX = 128
    model_rows = []
    for m_name, ckpt in [("GuppyLM_baseline", GUPPY_CKPT), ("MorbLM_v0.2_LASER", MORB_V2)]:
        mdl, cfg, tok, _ = load_guppy(ckpt)
        def make_guppy_fn(m, c, t):
            def _fn(p: str) -> str:
                ids = t.encode(format_chatml(p)).ids[-MAX_CTX:]
                x = torch.tensor([ids], dtype=torch.long)
                with torch.no_grad():
                    for _ in range(24):
                        out = m(x[:, -c.max_seq_len:])
                        logits = out[0][:, -1, :] if isinstance(out, tuple) else out[:, -1, :]
                        nxt = torch.argmax(logits, dim=-1, keepdim=True)
                        x = torch.cat([x, nxt], dim=1)
                        if int(nxt.item()) == 2:
                            break
                return t.decode(x[0, len(ids):].tolist()).strip()
            return _fn
        model_rows.append(eval_reader_controlled(m_name, eng, make_guppy_fn(mdl, cfg, tok)))

    from transformers import AutoModelForCausalLM, AutoTokenizer
    mid = "Qwen/Qwen2.5-0.5B-Instruct"
    qt_k = AutoTokenizer.from_pretrained(mid, local_files_only=True)
    qm = AutoModelForCausalLM.from_pretrained(mid, local_files_only=True, dtype=torch.float32).eval()
    def qwen_fn(p: str) -> str:
        txt = qt_k.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True)
        ids = qt_k.encode(txt, add_special_tokens=False)[-MAX_CTX:]
        inp = torch.tensor([ids], dtype=torch.long)
        with torch.no_grad():
            out = qm.generate(inp, max_new_tokens=24, do_sample=False)
        return qt_k.decode(out[0][len(ids):], skip_special_tokens=True).strip()
    model_rows.append(eval_reader_controlled("Qwen2.5-0.5B-Instruct", eng, qwen_fn))

    lines = [
        "# 🧪 Звіт MEM-06A / MEM-06B: Controller Accuracy & Controlled Cross-Model Grounding (`v1.9.0`)",
        f"- **Дата:** {datetime.now().isoformat()}",
        f"- **MEM-06A (Чистий контролер пам'яті без LLM):** **`{c_ok}/{c_tot}` (`{100*c_ok/c_tot:.1f}%`)** | **EvidenceValidator перехопив галюцинацію:** `{'✅ PASS' if v_caught else '❌ FAIL'}`",
        f"- **MEM-06B (Рівні умови моделей):** ідентичний шаблон промпту та однакове вікно контексту **`max_ctx_tokens = {MAX_CTX}`** для всіх моделей.",
        "",
        "| Модель-читач (`max_ctx=128`) | Без контролера (`Raw LLM`) | З контролером + `EvidenceValidator` | Захист від галюцинацій (`Abstain`) |",
        "| :--- | :---: | :---: | :---: |",
    ]
    for m_name, r_ok, g_ok, ab_ok in model_rows:
        lines.append(f"| **{m_name}** | `{r_ok}/{len(SUITE)}` (`{100*r_ok/len(SUITE):.1f}%`) | **`{g_ok}/{len(SUITE)}` (`{100*g_ok/len(SUITE):.1f}%`)** | `{ab_ok}/3` |")

    out = Path.home() / "CGE-Studio" / "reports" / "mem" / "Stage6_MEM06_AutonomousLoop_Report.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n" + out.read_text(encoding="utf-8"))

if __name__ == "__main__":
    main()
