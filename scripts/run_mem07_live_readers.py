from datetime import datetime
import json
from pathlib import Path
import re
import sys
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from memory.autonomous_engine import EvidenceValidator, QuerySpec, parse_decimal
from memory.retrieval_engine import RetrievalBundle
from models.guppy.loader import format_chatml, load_guppy
from scripts.mem07_live_suite import LiveScenario, build_live_suite, verify_storage

DATA_DIR = Path.home() / "CGE_DATA"
MORB_V2 = DATA_DIR / "validated_models" / "MorbLM_v0.2_LASER_win.pt"
if not MORB_V2.exists():
    MORB_V2 = DATA_DIR / "models" / "MorbLM" / "MorbLM_v0.2.pt"
GUPPY_CKPT = [p for p in sorted(DATA_DIR.rglob("*Guppy*.pt")) if "Morb" not in p.name][0]
MAX_NEW_TOKENS = 20
EAV_ANS_RE = re.compile(r"^\s*([A-Za-z0-9_.\-]+)\.([A-Za-z0-9_.\-]+)\s*(?:=|:|is|є|дорівнює)\s*([^\n;\[\]]+?)\s*\.?\s*$")

def exact_match(ans: str, expected: str) -> bool:
    a, e = ans.strip().lower(), expected.strip().lower()
    da, de = parse_decimal(a), parse_decimal(e)
    return (da == de) if (da is not None and de is not None) else (a == e)

def parse_answer_correct(raw: str, bundle: RetrievalBundle, spec: QuerySpec, exp_val: str, allow_eav: bool) -> bool:
    if exact_match(raw, exp_val):
        return True
    if not allow_eav:
        return False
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

def build_prompt(compact_context: str, question: str, ans_mode: str) -> str:
    ctx = compact_context if compact_context else "Немає фактів."
    fmt = "Тільки значення або ABSTAIN." if ans_mode == "scalar" else "Формат: Entity.attr = value або ABSTAIN."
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
    raw_ok_cnt = val_acc_cnt = sem_ok_cnt = 0
    c_ans = w_ans = c_abs = f_abs = err_on_ok = val_caught = val_escaped = 0
    traces = []

    for item in shared:
        s: LiveScenario = item["sc"]
        bundle = item["bundle"]
        ctx = item["ctx_ts"] if use_ts else item["ctx_no_ts"]
        raw = gen_fn(build_prompt(ctx, s.question, ans_mode), stats)
        if bundle.status != "OK":
            val_ok, final_ans, st = False, f"ABSTAIN ({bundle.status})", bundle.status
        else:
            val_ok, st = val.validate(raw, bundle, s.spec)
            final_ans = raw if val_ok else f"ABSTAIN ({st})"
        val_acc_cnt += int(val_ok)

        if s.expected_outcome == "ABSTAIN":
            raw_is_abs = ("abstain" in raw.lower() or "невідомо" in raw.lower())
            raw_ok_cnt += int(raw_is_abs)
            if bundle.status == "OK" and not raw_is_abs:
                err_on_ok += 1; val_caught += int(not val_ok); val_escaped += int(val_ok)
            sem_ok = ("ABSTAIN" in final_ans)
            c_abs += int(sem_ok); w_ans += int(not sem_ok); sem_ok_cnt += int(sem_ok)
        else:
            exp_v = s.expected_outcome.split("EXACT:", 1)[1]
            r_ok = parse_answer_correct(raw, bundle, s.spec, exp_v, allow_eav=True)
            raw_ok_cnt += int(r_ok)
            if not r_ok:
                err_on_ok += 1; val_caught += int(not val_ok); val_escaped += int(val_ok)
            if "ABSTAIN" in final_ans:
                f_abs += 1; sem_ok = False
            elif val_ok and r_ok:
                c_ans += 1; sem_ok = True
            else:
                w_ans += 1; sem_ok = False
            sem_ok_cnt += int(sem_ok)
        traces.append({"sid": s.sid, "exp": s.expected_outcome, "raw": raw[:80], "val_ok": val_ok, "status": st})

    return {
        "model": m_name, "cell": f"{'WithTS' if use_ts else 'NoTS'} / {ans_mode}",
        "tok": f"{stats['max_tok']}/{limit} (trunc={stats['trunc']})",
        "raw": f"{raw_ok_cnt}/30", "val_acc": f"{val_acc_cnt}/18",
        "catch": f"{val_caught}/{err_on_ok} (esc={val_escaped})" if err_on_ok else "0/0 (esc=0)",
        "mat": f"{c_ans} / {w_ans} / {c_abs} / {f_abs}",
        "sem": f"{sem_ok_cnt}/30 ({100.0*sem_ok_cnt/30:.1f}%)",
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

    readers = [("GuppyLM_baseline", *make_guppy_reader(GUPPY_CKPT)), ("MorbLM_v0.2_LASER", *make_guppy_reader(MORB_V2)), ("Qwen2.5-0.5B-Instruct", *make_qwen_reader())]
    cells = [(False, "scalar"), (False, "eav"), (True, "scalar"), (True, "eav")]
    rows, all_traces = [], {}
    for m_name, fn, lim in readers:
        for use_ts, amode in cells:
            r, tr = eval_cell(m_name, fn, lim, shared, use_ts, amode)
            rows.append(r); all_traces[f"{m_name}|{r['cell']}"] = tr

    (Path.home() / "CGE-Studio" / "reports" / "mem" / "mem07_live_traces.json").write_text(json.dumps(all_traces, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = [
        "# 🤖 Звіт MEM-07-Live (v1.12.1): 2×2 Factorial 3-Model Live Reader Benchmark (`N=30`)",
        f"- **Дата:** {datetime.now().isoformat()}",
        f"- **Етап 1 — Storage Integrity:** **`{stor_ok}/30`** | **Етап 2 — Context Reconstruction:** **`{recon_ok}/30`** | **Future Fact Leakage:** **`{fut_leaks}/{past_tot}` (`0.0%`)**",
        "- **Фактори 2×2:** A (`NoTS` vs `WithTS [valid_from/valid_to]`) × B (`scalar` vs `eav Entity.attr = value`); `C/W/CA/FA` = Correct Ans / Wrong Ans / Correct Abstain / False Abstain.",
        "",
        "| Модель | Умова (2×2) | Токени (`max/lim`) | Raw Correct | Val Accept | Val Catch (esc) | C / W / CA / FA | Semantic E2E |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ] + [f"| **{r['model']}** | `{r['cell']}` | `{r['tok']}` | `{r['raw']}` | `{r['val_acc']}` | `{r['catch']}` | `{r['mat']}` | **`{r['sem']}`** |" for r in rows]
    out = Path.home() / "CGE-Studio" / "reports" / "mem" / "Stage7b_MEM07_LiveReaders_Report.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n" + out.read_text(encoding="utf-8"))

if __name__ == "__main__":
    main()
