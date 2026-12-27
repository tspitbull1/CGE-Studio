from datetime import datetime, timedelta
import json
from pathlib import Path
import random
import re
import sys
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from memory.autonomous_engine import AutonomousMemoryEngine
from memory.observer_v2 import EvidenceSemanticGuard, ExtractedClaim, ObserverV2, verify_quote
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
            if isinstance(it, dict) and (it.get("entity") or it.get("value")):
                q = it.get("evidence_quote")
                res.append(ExtractedClaim(
                    str(it.get("entity", "")), str(it.get("attribute", "")), str(it.get("value", "")),
                    str(it.get("epistemic_type", "fact")), str(it.get("operation", "assert")),
                    q if isinstance(q, str) else "", source_id, 0.90,
                    str(it["previous_value"]) if it.get("previous_value") else None,
                ))
        return res
    return _extract

def _pct(num: int, den: int) -> str:
    return f"{100.0*num/den:.1f}%" if den else "N/A"

def eval_in_dist(name: str, cases: list[NLCase], mode: str, llm_fn=None) -> dict:
    guard = EvidenceSemanticGuard()
    tp = fp = fn = ep_ok = ep_tot = upd_ok = upd_tot = conf_ok = conf_tot = 0
    prop_tot = prop_q_ok = prop_sem_ok = acc_tot = acc_q_ok = rej_tot = 0
    for c in cases:
        eng = AutonomousMemoryEngine(":memory:")
        obs = ObserverV2(eng.store, eng.tgraph)
        pairs = [(c.source_id, c.text, c.timestamp)] + ([(c.pair_source_id, c.pair_text, "2026-12-15T13:55:00")] if c.pair_text else [])
        src_map = {sid: txt for sid, txt, _ in pairs}
        stored = []
        for sid, txt, ts in pairs:
            props = obs.extractor.extract(txt, sid) if mode == "v2_rule" else llm_fn(txt, sid)
            for pr in props:
                prop_tot += 1
                prop_q_ok += int(verify_quote(pr.evidence_quote, txt))
                prop_sem_ok += int(guard.check(pr, txt, sid)[0])
            st, rj = obs.ingest_claims(sid, txt, props, ts, c.source_type)
            stored += st; rej_tot += rj
        for f in stored:
            acc_tot += 1
            acc_q_ok += int(f.source_id in src_map and verify_quote(f.evidence_quote, src_map[f.source_id]))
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

    spoof_traps = [
        (f"Поріг UnitS_{i} становить 0.30.", ExtractedClaim(f"UnitS_{i}", "gate_threshold", "0.80", "fact", "assert", f"Поріг UnitS_{i} становить 0.30.", f"spoof:{i}", 0.95))
        for i in range(5)
    ]
    all_traps = build_fabricated_traps() + spoof_traps
    trap_leaked = 0
    for rt, fc in all_traps:
        e = AutonomousMemoryEngine(":memory:")
        trap_leaked += int(len(ObserverV2(e.store, e.tgraph).ingest_claims(fc.source_id, rt, [fc], "2026-12-15T15:00:00", "manual_note")[0]) > 0)
    return {
        "name": name, "n": len(cases),
        "pr": f"{_pct(tp, tp+fp)} / {_pct(tp, tp+fn)}", "ep": _pct(ep_ok, ep_tot),
        "pq": _pct(prop_q_ok, prop_tot), "aq": _pct(acc_q_ok, acc_tot),
        "sem": _pct(prop_sem_ok, prop_tot), "rej": f"{rej_tot}/{prop_tot} ({_pct(rej_tot, prop_tot)})",
        "upd": _pct(upd_ok, upd_tot), "trap": _pct(trap_leaked, len(all_traps)),
    }

def eval_ood(name: str, cases: list[OODCase], mode: str, llm_fn=None) -> tuple[dict, list[str]]:
    guard = EvidenceSemanticGuard()
    tp = fp = fn = prop_tot = prop_q_ok = prop_sem_ok = acc_tot = acc_q_ok = rej_tot = 0
    unk_disc = unk_val = unk_tot = 0
    cat_hits: dict[str, list[int]] = {}
    missed_ids = []
    for c in cases:
        e = AutonomousMemoryEngine(":memory:")
        o = ObserverV2(e.store, e.tgraph)
        props = o.extractor.extract(c.text, c.source_id) if mode == "v2_rule" else llm_fn(c.text, c.source_id)
        for pr in props:
            prop_tot += 1
            prop_q_ok += int(verify_quote(pr.evidence_quote, c.text))
            prop_sem_ok += int(guard.check(pr, c.text, c.source_id)[0])
        stored, rj = o.ingest_claims(c.source_id, c.text, props, c.timestamp, c.source_type)
        rej_tot += rj
        for f in stored:
            acc_tot += 1; acc_q_ok += int(f.source_id == c.source_id and verify_quote(f.evidence_quote, c.text))
        if not c.expected:
            fp += len(stored); cat_hits.setdefault(c.category, []).append(int(len(stored) == 0))
        else:
            hit_c = 0
            for ent, attr, val, et in c.expected:
                exact_ok = any(f.entity.lower() == ent.lower() and f.attribute.lower() == attr.lower() and f.value.lower() == val.lower() and f.epistemic_type == et for f in stored)
                if c.category == "unknown_attr":
                    unk_tot += 1; unk_disc += int(exact_ok)
                    unk_val += int(any(f.entity.lower() == ent.lower() and f.value.lower() == val.lower() for f in stored))
                hit_c += int(exact_ok)
            tp += hit_c; fn += (len(c.expected) - hit_c); fp += max(0, len(stored) - hit_c)
            cat_hits.setdefault(c.category, []).append(int(hit_c == len(c.expected)))
            if hit_c < len(c.expected):
                missed_ids.append(c.cid)
    by_cat = ", ".join(f"{k}:{sum(v)}/{len(v)}" for k, v in cat_hits.items())
    return {
        "name": name, "n": len(cases), "pr": f"{_pct(tp, tp+fp)} / {_pct(tp, tp+fn)}",
        "pq": _pct(prop_q_ok, prop_tot), "aq": _pct(acc_q_ok, acc_tot),
        "sem": _pct(prop_sem_ok, prop_tot), "rej": f"{rej_tot}/{prop_tot} ({_pct(rej_tot, prop_tot)})",
        "unk": f"disc={unk_disc}/{unk_tot}, val={unk_val}/{unk_tot}", "cats": by_cat,
    }, missed_ids

def main():
    in_dist, ood, rng = build_mem08_corpus(), build_ood_corpus(), random.Random(42)
    q_in, q_ood, q_fn = rng.sample(in_dist, 12), rng.sample(ood, 12), make_qwen_multi_extractor()
    r_in = [eval_in_dist("Observer v2 (Rule NL, In-Dist)", in_dist, "v2_rule"), eval_in_dist("Observer v2-LLM (Qwen2.5-0.5B, seed=42)", q_in, "v2_llm", q_fn)]
    o_r, m_r = eval_ood("Observer v2 (Rule NL, Blind OOD)", ood, "v2_rule")
    o_q, m_q = eval_ood("Observer v2-LLM (Qwen2.5-0.5B, Blind OOD, seed=42)", q_ood, "v2_llm", q_fn)
    lines = [
        "# 🗣️ Звіт MEM-08a / MEM-08b (v1.12.1): Guard Acceptance Validity & Strict OOD Evaluation",
        f"- **Дата:** {datetime.now().isoformat()}",
        f"- **Вибірки LLM (`seed=42`, без fallback):** In-Dist `{[c.cid for c in q_in]}` | OOD `{[c.cid for c in q_ood]}`",
        "",
        "## 1. MEM-08a: In-Distribution (`N=40` + `15` quote/semantic-spoof traps)",
        "| Екстрактор | Вибірка | Precision / Recall | Proposed Quote | Accepted Quote | Guard Acceptance Validity | Guard Rejection | Trap Leak (ціль 0%) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ] + [f"| **{r['name']}** | `N={r['n']}` | `{r['pr']}` | `{r['pq']}` | `{r['aq']}` | `{r['sem']}` | `{r['rej']}` | `{r['trap']}` |" for r in r_in] + [
        "",
        "## 2. MEM-08b: Strict Blind OOD (`N=24`, без обходу `unknown_attr`)",
        "| Екстрактор | Вибірка | Precision / Recall | Proposed Quote | Accepted Quote | Guard Acceptance Validity | Guard Rejection | `unknown_attr` (Disc / Val) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        f"| **{o_r['name']}** | `N={o_r['n']}` | `{o_r['pr']}` | `{o_r['pq']}` | `{o_r['aq']}` | `{o_r['sem']}` | `{o_r['rej']}` | `{o_r['unk']}` |",
        f"| **{o_q['name']}** | `N={o_q['n']}` | `{o_q['pr']}` | `{o_q['pq']}` | `{o_q['aq']}` | `{o_q['sem']}` | `{o_q['rej']}` | `{o_q['unk']}` |",
        "",
        f"- **Категорії (Rule):** `{o_r['cats']}` | **Пропущено:** `{m_r}`",
        f"- **Категорії (Qwen):** `{o_q['cats']}` | **Пропущено:** `{m_q}`",
    ]
    out = Path.home() / "CGE-Studio" / "reports" / "mem" / "Stage8_MEM08_ObserverV2_Report.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n" + out.read_text(encoding="utf-8"))

if __name__ == "__main__":
    main()
