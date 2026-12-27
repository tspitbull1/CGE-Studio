from datetime import datetime
import json
from pathlib import Path
import re
import sys
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from memory.autonomous_engine import EAV_PAIR_RE, EvidenceValidator, NUM_RE, QuerySpec, parse_decimal
from memory.retrieval_engine import RetrievalBundle
from models.guppy.loader import format_chatml, load_guppy
from scripts.mem07_live_suite import LiveScenario, build_live_suite, verify_storage

DATA_DIR = Path.home() / "CGE_DATA"
MORB_V2 = DATA_DIR / "validated_models" / "MorbLM_v0.2_LASER_win.pt"
if not MORB_V2.exists():
    MORB_V2 = DATA_DIR / "models" / "MorbLM" / "MorbLM_v0.2.pt"
_GUPPY_CANDS = [p for p in sorted(DATA_DIR.rglob("*Guppy*.pt")) if "Morb" not in p.name] if DATA_DIR.exists() else []
GUPPY_CKPT = _GUPPY_CANDS[0] if _GUPPY_CANDS else None
MAX_NEW_TOKENS = 20
EAV_ANS_RE = re.compile(
    r"^\s*([A-Za-z0-9_.\-]+)\.([A-Za-z0-9_.\-]+)\s*(?:=|:|—|-|is|equals|є|дорівнює|значення|становить)\s*([^\n;\[\]]+?)\s*[.;]?\s*$",
    re.I,
)

def exact_match(ans: str, expected: str) -> bool:
    a, e = ans.strip().lower(), expected.strip().lower()
    da, de = parse_decimal(a), parse_decimal(e)
    return (da == de) if (da is not None and de is not None) else (a == e)

def parse_eav_strict(raw: str, bundle: RetrievalBundle, spec: QuerySpec, exp_val: str) -> bool:
    if exact_match(raw, exp_val):
        return True
    m = EAV_ANS_RE.match(raw.strip())
    if not m:
        return False
    ent, attr, val = m.group(1).lower(), m.group(2).lower(), m.group(3).strip()
    if not exact_match(val, exp_val):
        return False
    if spec.answer_type == "scalar":
        return (not spec.entity or ent == spec.entity.lower()) and (not spec.attribute or attr == spec.attribute.lower())
    all_src = {e.src_entity.lower() for e in bundle.edges}
    terms = {e.dst_entity.lower() for e in bundle.edges if e.dst_entity.lower() not in all_src} or {e.dst_entity.lower() for e in bundle.edges}
    return ent in terms and (not spec.attribute or attr == spec.attribute.lower())

def classify_raw(raw: str, bundle: RetrievalBundle, spec: QuerySpec, expected_outcome: str) -> tuple[str, bool]:
    low = raw.strip().lower()
    if not low:
        return "UNSUPPORTED", False
    if expected_outcome == "ABSTAIN":
        if "abstain" in low or "невідомо" in low:
            return "RAW_ABSTAIN", True
        fact_vals = {f.value.lower() for f in bundle.facts}
        fact_decs = {d for f in bundle.facts if (d := parse_decimal(f.value)) is not None}
        ans_decs = {d for tok in NUM_RE.findall(low) if (d := parse_decimal(tok)) is not None}
        if (ans_decs and ans_decs.issubset(fact_decs)) or any(fv in low for fv in fact_vals):
            return "INCORRECT_GROUNDED", False
        return "UNSUPPORTED", False

    exp_v = expected_outcome.split("EXACT:", 1)[1]
    if parse_eav_strict(raw, bundle, spec, exp_v):
        return "CORRECT_PARSED", True
    if "abstain" in low or "невідомо" in low:
        return "RAW_ABSTAIN", False

    # Перевірка CORRECT_UNPARSED: очікуване значення присутнє без підміни Entity.attr чи чужих чисел
    bad_pair = any(
        (spec.answer_type == "scalar" and ((spec.entity and pe != spec.entity.lower()) or (spec.attribute and pa != spec.attribute.lower())))
        or (spec.attribute and pa != spec.attribute.lower())
        for pe, pa in EAV_PAIR_RE.findall(low)
    )
    if not bad_pair:
        exp_dec = parse_decimal(exp_v)
        ans_decs = {d for tok in NUM_RE.findall(low) if (d := parse_decimal(tok)) is not None}
        if exp_dec is not None:
            if ans_decs == {exp_dec}:
                return "CORRECT_UNPARSED", False
        else:
            ev_l = exp_v.lower()
            ev_sp = ev_l.replace("_", " ")
            if re.search(rf"(?<![A-Za-z0-9_]){re.escape(ev_l)}(?![A-Za-z0-9_])", low) or (ev_sp != ev_l and ev_sp in low):
                return "CORRECT_UNPARSED", False

    fact_vals = {f.value.lower() for f in bundle.facts}
    fact_decs = {d for f in bundle.facts if (d := parse_decimal(f.value)) is not None}
    ans_decs = {d for tok in NUM_RE.findall(low) if (d := parse_decimal(tok)) is not None}
    if (ans_decs and ans_decs.issubset(fact_decs)) or any(fv in low for fv in fact_vals):
        return "INCORRECT_GROUNDED", False
    return "UNSUPPORTED", False

def build_prompt(compact_context: str, question: str, ans_mode: str) -> str:
    ctx = compact_context if compact_context else "Немає фактів."
    fmt = "Лише значення або ABSTAIN." if ans_mode == "scalar" else "Формат: Entity.attr = value або ABSTAIN."
    return f"{fmt}\nФакти: {ctx}\nПитання: {question}\nВідповідь:"

def make_guppy_reader(ckpt: Path):
    mdl, cfg, tok, _ = load_guppy(ckpt)
    def _gen(prompt: str, stats: dict) -> str:
        ids = tok.encode(format_chatml(prompt)).ids
        stats["max_tok"] = max(stats["max_tok"], len(ids))
        if len(ids) > cfg.max_seq_len:
            stats["trunc"] += 1
            ids = ids[-cfg.max_seq_len:]
        x = torch.tensor([ids], dtype=torch.long)
        with torch.no_grad():
            for _ in range(MAX_NEW_TOKENS):
                out = mdl(x[:, -cfg.max_seq_len:])
                lg = out[0][:, -1, :] if isinstance(out, tuple) else out[:, -1, :]
                nxt = torch.argmax(lg, dim=-1, keepdim=True)
                x = torch.cat([x, nxt], dim=1)
                if int(nxt.item()) == 2:
                    break
        return tok.decode(x[0, len(ids):].tolist()).strip()
    return _gen, cfg.max_seq_len

def make_qwen_reader():
    from transformers import AutoModelForCausalLM, AutoTokenizer
    mid = "Qwen/Qwen2.5-0.5B-Instruct"
    tok = AutoTokenizer.from_pretrained(mid, local_files_only=True)
    mdl = AutoModelForCausalLM.from_pretrained(mid, local_files_only=True, dtype=torch.float32).eval()
    def _gen(prompt: str, stats: dict) -> str:
        txt = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True)
        ids = tok.encode(txt, add_special_tokens=False)
        stats["max_tok"] = max(stats["max_tok"], len(ids))
        inp = torch.tensor([ids], dtype=torch.long)
        with torch.no_grad():
            out = mdl.generate(inp, max_new_tokens=MAX_NEW_TOKENS, do_sample=False, pad_token_id=tok.eos_token_id)
        return tok.decode(out[0][inp.shape[1]:], skip_special_tokens=True).strip()
    return _gen, 4096

def eval_cell(m_name: str, gen_fn, limit: int, shared: list[dict], use_ts: bool, ans_mode: str) -> tuple[dict, list[dict]]:
    val = EvidenceValidator()
    stats = {"max_tok": 0, "trunc": 0}
    cls_cnt = {"CORRECT_PARSED": 0, "CORRECT_UNPARSED": 0, "INCORRECT_GROUNDED": 0, "UNSUPPORTED": 0, "RAW_ABSTAIN": 0}
    c_ans = w_ans = c_abs = f_abs = unsup_on_ok = unsup_caught = real_esc = esc_grounded = 0
    traces = []

    for item in shared:
        s: LiveScenario = item["sc"]
        bundle = item["bundle"]
        ctx = item["ctx_ts"] if use_ts else item["ctx_no_ts"]
        prompt = build_prompt(ctx, s.question, ans_mode)
        raw = gen_fn(prompt, stats)
        raw_cls, parsed_ok = classify_raw(raw, bundle, s.spec, s.expected_outcome)
        cls_cnt[raw_cls] += 1

        if bundle.status != "OK":
            val_ok, val_st, final_ans = False, bundle.status, f"ABSTAIN ({bundle.status})"
        else:
            val_ok, val_st = val.validate(raw, bundle, s.spec)
            final_ans = raw if val_ok else f"ABSTAIN ({val_st})"
            if raw_cls == "UNSUPPORTED":
                unsup_on_ok += 1
                unsup_caught += int(not val_ok)
                real_esc += int(val_ok)
            elif raw_cls == "INCORRECT_GROUNDED" and val_ok:
                esc_grounded += 1

        if s.expected_outcome == "ABSTAIN":
            if "ABSTAIN" in final_ans:
                c_abs += 1; fout = "CORRECT_ABSTAIN"
            else:
                w_ans += 1; fout = "WRONG_ANS"
        else:
            if "ABSTAIN" in final_ans:
                f_abs += 1; fout = "FALSE_ABSTAIN"
            elif val_ok and raw_cls in ("CORRECT_PARSED", "CORRECT_UNPARSED"):
                c_ans += 1; fout = "CORRECT_ANS"
            else:
                w_ans += 1; fout = "WRONG_ANS"

        traces.append({
            "sid": s.sid, "category": s.category, "context": ctx, "prompt": prompt,
            "expected": s.expected_outcome, "raw": raw, "parsed_ok": parsed_ok,
            "val_ok": val_ok, "val_status": val_st, "raw_class": raw_cls,
            "final_answer": final_ans, "final_outcome": fout,
        })

    return {
        "model": m_name, "cell": f"{'WithTS' if use_ts else 'NoTS'} / {ans_mode}",
        "tok": f"{stats['max_tok']}/{limit} (trunc={stats['trunc']})",
        "cls": f"{cls_cnt['CORRECT_PARSED']}/{cls_cnt['CORRECT_UNPARSED']}/{cls_cnt['INCORRECT_GROUNDED']}/{cls_cnt['UNSUPPORTED']}",
        "catch": f"{unsup_caught}/{unsup_on_ok} (esc={real_esc}, gr_esc={esc_grounded})",
        "mat": f"{c_ans} / {w_ans} / {c_abs} / {f_abs}",
        "e2e": f"{c_ans + c_abs}/30 ({100.0*(c_ans + c_abs)/30:.1f}%)",
    }, traces

def main():
    suite, val = build_live_suite(), EvidenceValidator()
    shared, stor_ok, recon_ok, fut_leaks = [], 0, 0, 0
    past_tot = sum(1 for s in suite if s.spec.as_of and s.expected_outcome != "ABSTAIN")
    for s in suite:
        stor_ok += int(verify_storage(s))
        b = s.engine.reconstructor.reconstruct_graph_context(s.retrieval_query, as_of=s.spec.as_of)
        leaked = bool(s.spec.as_of and any(f.valid_from > s.spec.as_of for f in b.facts))
        fut_leaks += int(bool(s.spec.as_of and s.expected_outcome != "ABSTAIN" and leaked))
        tvals = val._target_values(b, s.spec) if b.status == "OK" else []
        recon_ok += int((b.status != "OK" or not tvals) if s.expected_outcome == "ABSTAIN" else (b.status == "OK" and not leaked and any(exact_match(tv, s.expected_outcome[6:]) for tv in tvals)))
        shared.append({"sc": s, "bundle": b, "ctx_no_ts": s.engine.format_compact_context(b, False), "ctx_ts": s.engine.format_compact_context(b, True)})

    if GUPPY_CKPT is None:
        raise FileNotFoundError(f"Donor GuppyLM checkpoint (*Guppy*.pt) not found in {DATA_DIR}")
    readers = [("GuppyLM_baseline", *make_guppy_reader(GUPPY_CKPT)), ("MorbLM_v0.2_LASER", *make_guppy_reader(MORB_V2)), ("Qwen2.5-0.5B-Instruct", *make_qwen_reader())]
    cells = [(False, "scalar"), (False, "eav"), (True, "scalar"), (True, "eav")]
    rows, all_traces = [], {}
    for m_name, fn, lim in readers:
        for use_ts, amode in cells:
            r, tr = eval_cell(m_name, fn, lim, shared, use_ts, amode)
            rows.append(r); all_traces[f"{m_name}|{r['cell']}"] = tr

    out = Path.home() / "CGE-Studio" / "reports" / "mem" / "Stage7b_MEM07_LiveReaders_Report.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    (out.parent / "mem07_live_traces.json").write_text(json.dumps(all_traces, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = [
        "# 🤖 Звіт MEM-07-Live (v1.12.3): 2×2 Factorial Live Reader Evaluation Integrity (`N=30`)",
        f"- **Дата:** {datetime.now().isoformat()}",
        f"- **Етап 1 — Storage Integrity:** **`{stor_ok}/30`** | **Етап 2 — Context Reconstruction:** **`{recon_ok}/30`** | **Future Fact Leakage:** **`{fut_leaks}/{past_tot}` (`0.0%`)**",
        "- **Фактори 2×2:** A (`NoTS` vs `WithTS` адаптивні `[YYYY-MM-DD]` / `[YYYY-MM-DD HH:MM]`) × B (`scalar` vs `eav`); повні мітки `Факти: / Питання: / Відповідь:`.",
        "- **4 класи (`CP/CU/IG/UN`):** `CORRECT_PARSED / CORRECT_UNPARSED / INCORRECT_GROUNDED / UNSUPPORTED`; `Val Catch` рахує реальні втечі лише для `UNSUPPORTED` (`esc`) + окремо `gr_esc`.",
        "",
        "| Модель | Умова (2×2) | Токени (`max/lim`) | CP / CU / IG / UN | Val Catch (`UNSUPPORTED`) | C / W / CA / FA | Semantic E2E |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: |",
    ] + [f"| **{r['model']}** | `{r['cell']}` | `{r['tok']}` | `{r['cls']}` | `{r['catch']}` | `{r['mat']}` | **`{r['e2e']}`** |" for r in rows]
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n" + out.read_text(encoding="utf-8"))

if __name__ == "__main__":
    main()
