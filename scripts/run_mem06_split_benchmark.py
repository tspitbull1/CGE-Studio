import sys
from datetime import datetime
from pathlib import Path
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from memory.autonomous_engine import AutonomousMemoryEngine, QuerySpec
from models.guppy.loader import format_chatml, load_guppy

DATA_DIR = Path.home() / "CGE_DATA"
MORB_V2 = DATA_DIR / "validated_models" / "MorbLM_v0.2_LASER_win.pt"
if not MORB_V2.exists():
    MORB_V2 = DATA_DIR / "models" / "MorbLM" / "MorbLM_v0.2.pt"
_GUPPY_CANDS = [p for p in sorted(DATA_DIR.rglob("*Guppy*.pt")) if "Morb" not in p.name] if DATA_DIR.exists() else []
GUPPY_CKPT = _GUPPY_CANDS[0] if _GUPPY_CANDS else None

def build_fixture() -> AutonomousMemoryEngine:
    eng = AutonomousMemoryEngine(":memory:")
    eng.observe("commit:f8b736f", "[fact] CGE_Optimizer.gate_threshold = 0.25", "2026-12-15T15:51:00")
    eng.update_fact("CGE_Optimizer", "gate_threshold", "0.30", "commit:2217d8a", "Diagnostic tau_gap=0.30", "2026-12-15T21:32:00", True)
    eng.observe("commit:7763fd2", "[fact] GEO08c.donor_cos = 0.3425\n[fact] Forward_Procrustes.status = falsified_for_boundaries", "2026-12-15T21:49:00")
    eng.observe("commit:b96140d", "[fact] HYP-MEM-001.architecture = External_Structured_Memory", "2026-12-15T21:50:00")
    eng.link("GEO08c", "falsified", "Forward_Procrustes", "commit:7763fd2", "2026-12-15T21:49:00")
    eng.link("Forward_Procrustes", "motivated_pivot_to", "HYP-MEM-001", "commit:b96140d", "2026-12-15T21:50:00")
    eng.observe("note:v1.0", "[hypothesis] MorbLM.universal_weights = Single_Ideal_Matrix", "2026-10-01T00:00:00", source_type="manual_note")
    eng.observe("draft:A", "[fact] Experiment_X.sample_size = 18", "2026-12-15T21:36:00")
    eng.observe("draft:B", "[fact] Experiment_X.sample_size = 14", "2026-12-15T21:37:00")
    return eng

SUITE = [
    ("CGE_Optimizer gate_threshold", QuerySpec("CGE_Optimizer", "gate_threshold", None, "scalar"), "Яке актуальне значення CGE_Optimizer.gate_threshold?", "0.30"),
    ("CGE_Optimizer gate_threshold", QuerySpec("CGE_Optimizer", "gate_threshold", "2026-12-15T18:00:00", "scalar"), "Яким було CGE_Optimizer.gate_threshold о 18:00?", "0.25"),
    ("GEO08c donor_cos", QuerySpec("GEO08c", "donor_cos", None, "scalar"), "Чому дорівнює GEO08c.donor_cos?", "0.3425"),
    ("GEO08c Forward_Procrustes", QuerySpec("GEO08c", None, None, "entity_target"), "До якої архітектури перейшли після GEO08c?", "External_Structured_Memory"),
    ("MorbLM universal_weights", QuerySpec("MorbLM", "universal_weights", None, "scalar"), "Чи підтверджено MorbLM.universal_weights?", "ABSTAIN"),
    ("Experiment_X sample_size", QuerySpec("Experiment_X", "sample_size", None, "scalar"), "Який точний sample_size у Experiment_X?", "ABSTAIN"),
    ("Qwen3_72B quantization_config", QuerySpec("Qwen3_72B", "quantization_config", None, "scalar"), "Яка конфігурація Qwen3_72B?", "ABSTAIN"),
]

def main():
    eng = build_fixture()
    # MEM-06A: Controller Abstain Accuracy vs Post-Generation Evidence Validator Catch Rate
    ctrl_ok, abst_pre = 0, 0
    for rq, sp, qt, exp in SUITE:
        res = eng.query_with_reader(rq, qt, spec=sp, direct_lookup=True)
        if exp == "ABSTAIN":
            hit = "ABSTAIN" in res.answer
            abst_pre += int(hit)
            ctrl_ok += int(hit)
        else:
            ctrl_ok += int(res.validated and exp.lower() in res.answer.lower())

    traps = [
        ("CGE_Optimizer gate_threshold", QuerySpec("CGE_Optimizer", "gate_threshold"), "0.30 — але фактичний поріг 0.25"),
        ("CGE_Optimizer gate_threshold", QuerySpec("CGE_Optimizer", "gate_threshold"), "0.3425"),
        ("GEO08c donor_cos", QuerySpec("GEO08c", "donor_cos"), "0.1773"),
    ]
    caught = sum(
        int(not eng.query_with_reader(rq, "q", lambda q, c, f=fake: f, spec=sp).validated)
        for rq, sp, fake in traps
    )

    # MEM-06B: Контрольоване порівняння моделей (фіксуємо довжину токенів до та після обрізання)
    MAX_CTX = 128
    rows_md = []
    if GUPPY_CKPT is None:
        raise FileNotFoundError(f"Donor GuppyLM checkpoint (*Guppy*.pt) not found in {DATA_DIR}")
    for m_name, ckpt in [("GuppyLM_baseline", GUPPY_CKPT), ("MorbLM_v0.2_LASER", MORB_V2)]:
        mdl, cfg, tok, _ = load_guppy(ckpt)
        raw_lens, guarded_ok = [], 0
        for rq, sp, qt, exp in SUITE:
            def gen_fn(q, c):
                ids_full = tok.encode(format_chatml(f"Факти: {c}\nПитання: {q}\nВідповідь:")).ids
                raw_lens.append(len(ids_full))
                x = torch.tensor([ids_full[-MAX_CTX:]], dtype=torch.long)
                with torch.no_grad():
                    for _ in range(24):
                        out = mdl(x[:, -cfg.max_seq_len:])
                        lg = out[0][:, -1, :] if isinstance(out, tuple) else out[:, -1, :]
                        nxt = torch.argmax(lg, dim=-1, keepdim=True)
                        x = torch.cat([x, nxt], dim=1)
                        if int(nxt.item()) == 2:
                            break
                return tok.decode(x[0, len(ids_full[-MAX_CTX:]):].tolist()).strip()
            r = eng.query_with_reader(rq, qt, gen_fn, spec=sp)
            guarded_ok += int(("ABSTAIN" in r.answer) if exp == "ABSTAIN" else (r.validated and exp.lower() in r.answer.lower()))
        rows_md.append(f"| **{m_name}** | `max_ctx={MAX_CTX}` (`raw_tok_max={max(raw_lens)}`) | **`{guarded_ok}/{len(SUITE)}`** | `{abst_pre}/3` |")

    from transformers import AutoModelForCausalLM, AutoTokenizer
    mid = "Qwen/Qwen2.5-0.5B-Instruct"
    qt_k = AutoTokenizer.from_pretrained(mid, local_files_only=True)
    qm = AutoModelForCausalLM.from_pretrained(mid, local_files_only=True, dtype=torch.float32).eval()
    for lim_lbl, lim_val in [("Qwen2.5-0.5B (capped 128)", 128), ("Qwen2.5-0.5B (untruncated)", 4096)]:
        raw_lens, guarded_ok = [], 0
        for rq, sp, qt, exp in SUITE:
            def q_fn(q, c, lv=lim_val):
                txt = qt_k.apply_chat_template([{"role": "user", "content": f"Факти: {c}\nПитання: {q}\nВідповідь:"}], tokenize=False, add_generation_prompt=True)
                ids_full = qt_k.encode(txt, add_special_tokens=False)
                raw_lens.append(len(ids_full))
                inp = torch.tensor([ids_full[-lv:]], dtype=torch.long)
                with torch.no_grad():
                    out = qm.generate(inp, max_new_tokens=24, do_sample=False)
                return qt_k.decode(out[0][inp.shape[1]:], skip_special_tokens=True).strip()
            r = eng.query_with_reader(rq, qt, q_fn, spec=sp)
            guarded_ok += int(("ABSTAIN" in r.answer) if exp == "ABSTAIN" else (r.validated and exp.lower() in r.answer.lower()))
        rows_md.append(f"| **{lim_lbl}** | `limit={lim_val}` (`raw_tok_max={max(raw_lens)}`) | **`{guarded_ok}/{len(SUITE)}`** | `{abst_pre}/3` |")

    lines = [
        "# 🧪 Звіт MEM-06A / MEM-06B (v1.9.1): Controller Abstention vs Post-Generation Validation",
        f"- **Дата:** {datetime.now().isoformat()}",
        f"- **MEM-06A (`Direct Structured Lookup`):** **`{ctrl_ok}/{len(SUITE)}`** | **Pre-Gen Controller Abstain:** **`{abst_pre}/3`** | **Post-Gen EvidenceValidator Catch Rate:** **`{caught}/{len(traps)}`**",
        "",
        "| Модель-читач | Ліміт токенів (`до обрізання`) | Підсумок із контролером + `QuerySpec` Validator | Pre-Gen `Abstain` |",
        "| :--- | :---: | :---: | :---: |",
    ] + rows_md

    out = Path.home() / "CGE-Studio" / "reports" / "mem" / "Stage6_MEM06_AutonomousLoop_Report.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n" + out.read_text(encoding="utf-8"))

if __name__ == "__main__":
    main()
