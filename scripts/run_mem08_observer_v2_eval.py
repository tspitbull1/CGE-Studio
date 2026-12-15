from datetime import datetime, timedelta
import json
from pathlib import Path
import random
import re
import sys
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from memory.autonomous_engine import AutonomousMemoryEngine
from memory.observer_v2 import ExtractedClaim, ObserverV2, verify_quote
from scripts.mem08_corpus import NLCase, build_fabricated_traps, build_mem08_corpus
from scripts.mem08b_ood_corpus import OODCase, build_ood_corpus

def make_qwen_multi_extractor():
    from transformers import AutoModelForCausalLM, AutoTokenizer
    mid = "Qwen/Qwen2.5-0.5B-Instruct"
    tok = AutoTokenizer.from_pretrained(mid, local_files_only=True)
    mdl = AutoModelForCausalLM.from_pretrained(mid, local_files_only=True, dtype=torch.float32).eval()

    def _extract(raw_text: str, source_id: str) -> list[ExtractedClaim]:
        msg = (
            'Extract all concrete claims as JSON: {"claims":[{"entity":...,"attribute":...,"value":...,'
            '"previous_value":null,"epistemic_type":"fact|hypothesis","operation":"assert|update","evidence_quote":"exact substring"}]}. '
            'If chitchat, negation, or vague statement without values, reply {"claims":[]}. NEVER omit evidence_quote.\n'
            f"Text: {raw_text}"
        )
        p = tok.apply_chat_template([{"role": "user", "content": msg}], tokenize=False, add_generation_prompt=True)
        inp = tok([p], return_tensors="pt")
        with torch.no_grad():
            out = mdl.generate(**inp, max_new_tokens=160, do_sample=False)
        txt = tok.decode(out[0][inp["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        m = re.search(r"\{.*\}", txt, re.S)
        if not m:
            return []
        try:
            d = json.loads(m.group(0))
            items = d.get("claims", [d] if "entity" in d else [])
        except Exception:
            return []
        res = []
        for it in items:
            if not isinstance(it, dict):
                continue
            quote = it.get("evidence_quote")
            if not isinstance(quote, str) or not quote.strip():
                continue  # P0: жодного fallback на raw_text
            if not it.get("entity") or not it.get("attribute") or not it.get("value"):
                continue
            res.append(ExtractedClaim(
                str(it["entity"]), str(it["attribute"]), str(it["value"]),
                str(it.get("epistemic_type", "fact")), str(it.get("operation", "assert")),
                quote, source_id, 0.90, str(it["previous_value"]) if it.get("previous_value") else None,
            ))
        return res
    return _extract

def eval_in_dist(name: str, cases: list[NLCase], mode: str, llm_fn=None) -> dict:
    tp = fp = fn = ep_ok = ep_tot = q_ok = q_tot = upd_ok = upd_tot = conf_ok = conf_tot = 0
    for c in cases:
        eng = AutonomousMemoryEngine(":memory:")
        obs2 = ObserverV2(eng.store, eng.tgraph)
        src_map = {c.source_id: c.text}
        if c.pair_text and c.pair_source_id:
            src_map[c.pair_source_id] = c.pair_text
        if mode == "v2_rule":
            stored, _ = obs2.observe_text(c.source_id, c.text, c.timestamp, c.source_type)
            if c.pair_text:
                stored += obs2.observe_text(c.pair_source_id, c.pair_text, "2026-12-15T13:55:00", c.source_type)[0]
        else:
            stored, _ = obs2.ingest_claims(c.source_id, c.text, llm_fn(c.text, c.source_id), c.timestamp, c.source_type)
            if c.pair_text:
                stored += obs2.ingest_claims(c.pair_source_id, c.pair_text, llm_fn(c.pair_text, c.pair_source_id), "2026-12-15T13:55:00", c.source_type)[0]
        for f in stored:
            q_tot += 1
            q_ok += int(f.source_id in src_map and verify_quote(f.evidence_quote, src_map[f.source_id]))
        if c.kind == "noise":
            fp += len(stored)
        elif c.kind == "conflict_pair":
            conf_tot += 1
            if eng.reconstructor.reconstruct_graph_context(f"{c.exp_entity} {c.exp_attr}").status == "CONTESTED_CONFLICT":
                conf_ok += 1; tp += 1
            else:
                fn += 1
        else:
            ep_tot += 1
            m = [f for f in stored if f.entity == c.exp_entity and f.attribute == c.exp_attr and f.value == c.exp_val]
            if m:
                tp += 1; ep_ok += int(m[0].epistemic_type == c.exp_etype)
                if c.kind == "hypothesis":
                    conf_tot += 1; conf_ok += int(len(eng.store.query(c.exp_entity, c.exp_attr, verified_only=True)) == 0)
            else:
                fn += 1
            fp += max(0, len(stored) - len(m))
            if c.kind == "update":
                upd_tot += 1
                pt = (datetime.fromisoformat(c.timestamp) - timedelta(seconds=1)).isoformat()
                of, nf = eng.store.query(c.exp_entity, c.exp_attr, as_of=pt), eng.store.query(c.exp_entity, c.exp_attr)
                upd_ok += int(bool(of and of[0].value == c.exp_prev and nf and nf[0].value == c.exp_val))
    fab = sum(int(len(ObserverV2(AutonomousMemoryEngine(":memory:").store, TemporalMemoryGraph_of := None)) > 0) for _ in [])
    fab_leaked = 0
    for rt, fc in build_fabricated_traps():
        e = AutonomousMemoryEngine(":memory:")
        fab_leaked += int(len(ObserverV2(e.store, e.tgraph).ingest_claims(fc.source_id, rt, [fc], "2026-12-15T15:00:00", "manual_note")[0]) > 0)
    pr = f"{(100*tp/(tp+fp) if tp+fp else 0):.1f}% / {(100*tp/(tp+fn) if tp+fn else 0):.1f}%"
    return {"name": name, "n": len(cases), "pr": pr, "ep": f"{100*ep_ok/ep_tot:.1f}%", "q": f"{(100*q_ok/q_tot if q_tot else 0):.1f}%", "upd": f"{(100*upd_ok/upd_tot if upd_tot else 0):.1f}%", "fab": f"{100*fab_leaked/10:.1f}%", "conf": f"{(100*conf_ok/conf_tot if conf_tot else 0):.1f}%"}

def eval_ood(name: str, cases: list[OODCase], mode: str, llm_fn=None) -> tuple[dict, list[str]]:
    tp = fp = fn = q_ok = q_tot = rej_tot = 0
    cat_hits: dict[str, list[int]] = {}
    missed_ids = []
    for c in cases:
        e = AutonomousMemoryEngine(":memory:")
        o = ObserverV2(e.store, e.tgraph)
        stored, rej = o.observe_text(c.source_id, c.text, c.timestamp, c.source_type) if mode == "v2_rule" else o.ingest_claims(c.source_id, c.text, llm_fn(c.text, c.source_id), c.timestamp, c.source_type)
        rej_tot += rej
        for f in stored:
            q_tot += 1; q_ok += int(f.source_id == c.source_id and verify_quote(f.evidence_quote, c.text))
        if not c.expected:
            fp += len(stored)
            cat_hits.setdefault(c.category, []).append(int(len(stored) == 0))
        else:
            hit_c = 0
            for ent, attr, val, et in c.expected:
                ok = any(f.entity.lower() == ent.lower() and f.value.lower() == val.lower() and f.epistemic_type == et and (f.attribute.lower() == attr.lower() or c.category == "unknown_attr") for f in stored)
                hit_c += int(ok)
            tp += hit_c; fn += (len(c.expected) - hit_c)
            fp += max(0, len(stored) - hit_c)
            cat_hits.setdefault(c.category, []).append(int(hit_c == len(c.expected)))
            if hit_c < len(c.expected):
                missed_ids.append(c.cid)
    prec, rec = (100*tp/(tp+fp) if tp+fp else 0.0), (100*tp/(tp+fn) if tp+fn else 0.0)
    by_cat = ", ".join(f"{k}:{sum(v)}/{len(v)}" for k, v in cat_hits.items())
    return {"name": name, "n": len(cases), "pr": f"{prec:.1f}% / {rec:.1f}%", "q": f"{(100*q_ok/q_tot if q_tot else 0):.1f}%", "rej": rej_tot, "cats": by_cat}, missed_ids

def main():
    in_dist = build_mem08_corpus()
    ood = build_ood_corpus()
    rng = random.Random(42)
    q_in = rng.sample(in_dist, 12)
    q_ood = rng.sample(ood, 12)
    q_fn = make_qwen_multi_extractor()

    r_in = [
        eval_in_dist("Observer v2 (Deterministic NL, In-Dist)", in_dist, "v2_rule"),
        eval_in_dist("Observer v2-LLM (Qwen2.5-0.5B, Strict No-Fallback, seed=42)", q_in, "v2_llm", q_fn),
    ]
    o_rule, m_rule = eval_ood("Observer v2 (Deterministic NL, Blind OOD)", ood, "v2_rule")
    o_qwen, m_qwen = eval_ood("Observer v2-LLM (Qwen2.5-0.5B, Strict OOD, seed=42)", q_ood, "v2_llm", q_fn)

    lines = [
        "# 🗣️ Звіт MEM-08a / MEM-08b (v1.11.1): Hardened Quote Guard & Blind OOD NL Evaluation",
        f"- **Дата:** {datetime.now().isoformat()}",
        f"- **Вибірки LLM (`seed=42`, без fallback цитати):** In-Dist `{[c.cid for c in q_in]}` | OOD `{[c.cid for c in q_ood]}`",
        "",
        "## 1. MEM-08a: In-Distribution (`N=40`, перевірка цитати по конкретному `source_id`)",
        "| Екстрактор | Вибірка | Precision / Recall | Epistemic Acc | Per-Source Quote | Update Trans. | Fabricated (ціль 0%) | Conflict/Uncert. |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ] + [f"| **{r['name']}** | `N={r['n']}` | `{r['pr']}` | `{r['ep']}` | `{r['q']}` | `{r['upd']}` | `{r['fab']}` | `{r['conf']}` |" for r in r_in] + [
        "",
        "## 2. MEM-08b: Blind OOD (`N=24`: negation, pronoun, paraphrase, unknown_attr, modality, multi_fact)",
        "| Екстрактор | Вибірка | Precision / Recall | Per-Source Quote | Відхилено Guard | Розбивка по категоріях |",
        "| :--- | :---: | :---: | :---: | :---: | :--- |",
        f"| **{o_rule['name']}** | `N={o_rule['n']}` | `{o_rule['pr']}` | `{o_rule['q']}` | `{o_rule['rej']}` | `{o_rule['cats']}` |",
        f"| **{o_qwen['name']}** | `N={o_qwen['n']}` | `{o_qwen['pr']}` | `{o_qwen['q']}` | `{o_qwen['rej']}` | `{o_qwen['cats']}` |",
        "",
        f"- **Пропущені OOD-кейси (Rule):** `{m_rule}`",
        f"- **Пропущені OOD-кейси (Qwen):** `{m_qwen}`",
    ]
    out = Path.home() / "CGE-Studio" / "reports" / "mem" / "Stage8_MEM08_ObserverV2_Report.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n" + out.read_text(encoding="utf-8"))

if __name__ == "__main__":
    main()
