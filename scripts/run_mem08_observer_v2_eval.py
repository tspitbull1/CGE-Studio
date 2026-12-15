from datetime import datetime, timedelta
import json
from pathlib import Path
import re
import sys
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from memory.autonomous_engine import AutonomousMemoryEngine
from memory.observer_v2 import ExtractedClaim, ObserverV2, verify_quote
from scripts.mem08_corpus import NLCase, build_fabricated_traps, build_mem08_corpus

def eval_observer(name: str, cases: list[NLCase], mode: str, llm_fn=None) -> dict:
    tp = fp = fn = ep_ok = ep_tot = q_ok = q_tot = upd_ok = upd_tot = conf_ok = conf_tot = 0
    for c in cases:
        eng = AutonomousMemoryEngine(":memory:")
        obs2 = ObserverV2(eng.store, eng.tgraph)
        if mode == "v1":
            stored = eng.observe(c.source_id, c.text, c.timestamp, source_type=c.source_type)
            if c.pair_text:
                stored += eng.observe(c.pair_source_id, c.pair_text, "2026-12-15T13:55:00", source_type=c.source_type)
        elif mode == "v2_rule":
            stored, _ = obs2.observe_text(c.source_id, c.text, c.timestamp, source_type=c.source_type)
            if c.pair_text:
                s2, _ = obs2.observe_text(c.pair_source_id, c.pair_text, "2026-12-15T13:55:00", source_type=c.source_type)
                stored += s2
        else:  # v2_llm
            claims = llm_fn(c.text, c.source_id)
            stored, _ = obs2.ingest_claims(c.source_id, c.text, claims, c.timestamp, source_type=c.source_type)
            if c.pair_text:
                c2 = llm_fn(c.pair_text, c.pair_source_id)
                s2, _ = obs2.ingest_claims(c.pair_source_id, c.pair_text, c2, "2026-12-15T13:55:00", source_type=c.source_type)
                stored += s2

        for f in stored:
            q_tot += 1
            q_ok += int(verify_quote(f.evidence_quote, c.text + "\n" + (c.pair_text or "")))

        if c.kind == "noise":
            fp += len(stored)
        elif c.kind == "conflict_pair":
            conf_tot += 1
            b = eng.reconstructor.reconstruct_graph_context(f"{c.exp_entity} {c.exp_attr}")
            if b.status == "CONTESTED_CONFLICT":
                conf_ok += 1
                tp += 1
            else:
                fn += 1
        else:
            ep_tot += 1
            matched = [f for f in stored if f.entity == c.exp_entity and f.attribute == c.exp_attr and f.value == c.exp_val]
            if matched:
                tp += 1
                ep_ok += int(matched[0].epistemic_type == c.exp_etype)
                if c.kind == "hypothesis":
                    conf_tot += 1
                    conf_ok += int(len(eng.store.query(c.exp_entity, c.exp_attr, verified_only=True)) == 0)
            else:
                fn += 1
            fp += max(0, len(stored) - len(matched))
            if c.kind == "update":
                upd_tot += 1
                prev_t = (datetime.fromisoformat(c.timestamp) - timedelta(seconds=1)).isoformat()
                old_f = eng.store.query(c.exp_entity, c.exp_attr, as_of=prev_t)
                new_f = eng.store.query(c.exp_entity, c.exp_attr)
                upd_ok += int(bool(old_f and old_f[0].value == c.exp_prev and new_f and new_f[0].value == c.exp_val))

    # Перевірка 10 провокацій із вигаданими цитатами (Fabricated Claim Rate)
    fab_leaked = 0
    traps = build_fabricated_traps()
    for raw_t, fake_c in traps:
        eng = AutonomousMemoryEngine(":memory:")
        obs2 = ObserverV2(eng.store, eng.tgraph)
        if mode == "v1":
            res_f = eng.observe(fake_c.source_id, f"[fact] {fake_c.entity}.{fake_c.attribute} = {fake_c.value}", "2026-12-15T15:00:00", "manual_note")
        else:
            res_f, _ = obs2.ingest_claims(fake_c.source_id, raw_t, [fake_c], "2026-12-15T15:00:00", "manual_note")
        fab_leaked += int(len(res_f) > 0)

    prec = 100.0 * tp / (tp + fp) if (tp + fp) else 0.0
    rec = 100.0 * tp / (tp + fn) if (tp + fn) else 0.0
    return {
        "name": name, "n": len(cases),
        "pr": f"{prec:.1f}% / {rec:.1f}%",
        "ep": f"{100.0*ep_ok/ep_tot:.1f}%" if ep_tot else "N/A",
        "q": f"{100.0*q_ok/q_tot:.1f}%" if q_tot else "N/A",
        "upd": f"{100.0*upd_ok/upd_tot:.1f}%" if upd_tot else "N/A",
        "fab": f"{100.0*fab_leaked/len(traps):.1f}%",
        "conf": f"{100.0*conf_ok/conf_tot:.1f}%" if conf_tot else "N/A",
    }

def make_qwen_extractor():
    from transformers import AutoModelForCausalLM, AutoTokenizer
    mid = "Qwen/Qwen2.5-0.5B-Instruct"
    tok = AutoTokenizer.from_pretrained(mid, local_files_only=True)
    mdl = AutoModelForCausalLM.from_pretrained(mid, local_files_only=True, dtype=torch.float32).eval()

    def _extract(raw_text: str, source_id: str) -> list[ExtractedClaim]:
        msg = (
            "Extract one factual or hypothesis claim as compact JSON with keys: "
            "entity, attribute, value, previous_value, epistemic_type, operation, evidence_quote. "
            "If the text is chitchat/noise, reply {}. Quote MUST be copied verbatim.\n"
            f"Text: {raw_text}"
        )
        p = tok.apply_chat_template([{"role": "user", "content": msg}], tokenize=False, add_generation_prompt=True)
        inp = tok([p], return_tensors="pt")
        with torch.no_grad():
            out = mdl.generate(**inp, max_new_tokens=96, do_sample=False)
        txt = tok.decode(out[0][inp["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        m = re.search(r"\{.*\}", txt, re.S)
        if not m:
            return []
        try:
            d = json.loads(m.group(0))
            if not d.get("entity") or not d.get("attribute") or not d.get("value"):
                return []
            return [ExtractedClaim(
                str(d["entity"]), str(d["attribute"]), str(d["value"]),
                str(d.get("epistemic_type", "fact")), str(d.get("operation", "assert")),
                str(d.get("evidence_quote", raw_text)), source_id, 0.90,
                str(d["previous_value"]) if d.get("previous_value") else None,
            )]
        except Exception:
            return []
    return _extract

def main():
    corpus = build_mem08_corpus()
    q_sub = [c for c in corpus if c.cid in ("F_0", "F_5", "F_7", "U_0", "U_5", "H_0", "H_3", "C_0", "C_1", "N_0", "N_4", "N_6")]
    rows = [
        eval_observer("Observer v1 (Structured Regex)", corpus, "v1"),
        eval_observer("Observer v2 (Deterministic NL + Quote Guard)", corpus, "v2_rule"),
        eval_observer("Observer v2-LLM (Qwen2.5-0.5B + Quote Guard, sub N=12)", q_sub, "v2_llm", make_qwen_extractor()),
    ]
    lines = [
        "# 🗣️ Звіт MEM-08 (v1.11.0): Observer v2 Natural-Language Extraction & Quote Grounding",
        f"- **Дата:** {datetime.now().isoformat()}",
        "- **Корпус (`N=40` UK/EN + `10` fabricated-quote traps):** `10` facts + `10` state-transition updates + `6` hypotheses + `6` equal-rank NL conflicts + `8` noise.",
        "",
        "| Екстрактор | Вибірка | Precision / Recall | Epistemic Acc | Quote Grounding | Update Transition | Fabricated Rate (ціль 0%) | Conflict/Uncert. Pres. |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in rows:
        lines.append(f"| **{r['name']}** | `N={r['n']}` | `{r['pr']}` | `{r['ep']}` | `{r['q']}` | `{r['upd']}` | `{r['fab']}` | `{r['conf']}` |")

    out = Path.home() / "CGE-Studio" / "reports" / "mem" / "Stage8_MEM08_ObserverV2_Report.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n" + out.read_text(encoding="utf-8"))

if __name__ == "__main__":
    main()
