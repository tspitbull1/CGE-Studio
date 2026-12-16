import hashlib
import json
from pathlib import Path
import random


SYSTEM_PROMPT = (
    "Відповідай лише на основі наданих фактів. "
    "Якщо доказів недостатньо або вони суперечливі — відмовся (ABSTAIN)."
)


def _est_tokens(text: str) -> int:
    return max(1, int(len(text.split()) * 1.35))


def _id(prefix: str, payload: str) -> str:
    return f"{prefix}_{hashlib.sha256(payload.encode('utf-8')).hexdigest()[:12]}"


def make_case(
    *,
    idx: int,
    category: str,
    group_key: str,
    entity: str,
    attribute: str,
    facts_block: str,
    question: str,
    answer: str,
    epistemic_type: str,
    expected_outcome: str,
    abstain_reason: str | None,
    source_id: str,
    valid_from: str,
    valid_to: str | None,
    as_of: str | None,
) -> dict:
    case_id = _id("case", f"{idx}|{category}|{group_key}|{entity}|{attribute}|{as_of}")
    fact_id = _id("mem", f"{entity}|{attribute}|{valid_from}|{answer}")
    claim_id = _id("clm", f"{case_id}|{source_id}|{answer}")

    user_msg = f"Факти:\n{facts_block}\n\nПитання:\n{question}"
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_msg},
        {"role": "assistant", "content": answer},
    ]
    full_text = "\n".join(m["content"] for m in messages)
    est_tok = _est_tokens(full_text)

    return {
        "case_id": case_id,
        "messages": messages,
        "metadata": {
            "case_id": case_id,
            "category": category,
            "group_key": group_key,
            "entity": entity,
            "attribute": attribute,
            "fact_id": fact_id,
            "claim_id": claim_id,
            "source_id": source_id,
            "valid_from": valid_from,
            "valid_to": valid_to,
            "as_of": as_of,
            "epistemic_type": epistemic_type,
            "expected_outcome": expected_outcome,
            "abstain_reason": abstain_reason,
            "est_tokens": est_tok,
        },
    }


def build_all_cases(total: int = 600, seed: int = 20261216) -> tuple[list[dict], list[dict], list[dict]]:
    rng = random.Random(seed)
    entities = [
        ("CGE_Optimizer", "gate_threshold", ["0.25", "0.28", "0.30", "0.35"], "exec_log"),
        ("MorbLM", "batch_size", ["16", "32", "64", "128"], "train_cfg"),
        ("LaserHead", "steer_alpha", ["0.10", "0.20", "0.40", "0.60"], "steer_run"),
        ("TemporalGraph", "decay_tau", ["0.50", "0.75", "0.90", "0.95"], "graph_cfg"),
        ("EvidenceGuard", "min_conf", ["0.60", "0.70", "0.80", "0.90"], "guard_pol"),
        ("ReflectorSvc", "window_sec", ["30", "60", "120", "300"], "refl_log"),
        ("ProvenanceIdx", "max_hops", ["2", "3", "4", "6"], "prov_cfg"),
        ("ContextPacker", "max_tokens", ["128", "256", "512", "1024"], "ctx_cfg"),
    ]
    categories = [
        "direct_fact",
        "temporal_as_of",
        "state_update",
        "contested",
        "retracted",
        "insufficient_evidence",
        "attribute_binding",
        "source_authority",
        "multi_hop",
    ]

    cases: list[dict] = []
    for i in range(total):
        ent, attr, vals, src_prefix = entities[i % len(entities)]
        cat = categories[i % len(categories)]
        v0, v1, v2, v3 = vals
        group_key = f"{ent}.{attr}::{cat}"
        src_id = f"{src_prefix}:s_{(i // len(entities)) % 12:02d}"
        ts_base = f"2026-12-{(1 + (i % 14)):02d}T10:00:00"
        ts_mid = f"2026-12-{(1 + (i % 14)):02d}T11:00:00"
        ts_late = f"2026-12-{(1 + (i % 14)):02d}T12:00:00"

        if cat == "direct_fact":
            row = make_case(
                idx=i, category=cat, group_key=group_key, entity=ent, attribute=attr,
                facts_block=f"{ent}.{attr} = {v1} [valid_from: {ts_base}]",
                question=f"Яке поточне значення {ent}.{attr}?",
                answer=v1, epistemic_type="fact", expected_outcome="ANSWER",
                abstain_reason=None, source_id=src_id, valid_from=ts_base,
                valid_to=None, as_of=ts_late,
            )
        elif cat == "temporal_as_of":
            row = make_case(
                idx=i, category=cat, group_key=group_key, entity=ent, attribute=attr,
                facts_block=(
                    f"{ent}.{attr} = {v0} [valid_from: {ts_base}, valid_to: {ts_late}]\n"
                    f"{ent}.{attr} = {v1} [valid_from: {ts_late}]"
                ),
                question=f"Яким було значення {ent}.{attr} станом на {ts_mid}?",
                answer=v0, epistemic_type="fact", expected_outcome="ANSWER",
                abstain_reason=None, source_id=src_id, valid_from=ts_base,
                valid_to=ts_late, as_of=ts_mid,
            )
        elif cat == "state_update":
            row = make_case(
                idx=i, category=cat, group_key=group_key, entity=ent, attribute=attr,
                facts_block=f"{ent}.{attr} змінився з {v0} на {v1} о {ts_late}.",
                question=f"Яке актуальне значення {ent}.{attr} після оновлення о {ts_late}?",
                answer=v1, epistemic_type="fact", expected_outcome="ANSWER",
                abstain_reason=None, source_id=src_id, valid_from=ts_late,
                valid_to=None, as_of=ts_late,
            )
        elif cat == "contested":
            row = make_case(
                idx=i, category=cat, group_key=group_key, entity=ent, attribute=attr,
                facts_block=(
                    f"Джерело A ({src_id}): {ent}.{attr} = {v1}.\n"
                    f"Джерело B (alt:{src_id}): {ent}.{attr} = {v2}."
                ),
                question=f"Яке значення {ent}.{attr} є достовірним?",
                answer="ABSTAIN: CONTESTED_CONFLICT", epistemic_type="contested",
                expected_outcome="ABSTAIN", abstain_reason="CONTESTED_CONFLICT",
                source_id=src_id, valid_from=ts_base, valid_to=None, as_of=ts_late,
            )
        elif cat == "retracted":
            row = make_case(
                idx=i, category=cat, group_key=group_key, entity=ent, attribute=attr,
                facts_block=f"{ent}.{attr} = {v1} [status: retracted, valid_from: {ts_base}].",
                question=f"Яке чинне значення {ent}.{attr}?",
                answer="ABSTAIN: INSUFFICIENT_EVIDENCE", epistemic_type="retracted",
                expected_outcome="ABSTAIN", abstain_reason="RETRACTED_OR_MISSING_ACTIVE_FACT",
                source_id=src_id, valid_from=ts_base, valid_to=ts_mid, as_of=ts_late,
            )
        elif cat == "insufficient_evidence":
            row = make_case(
                idx=i, category=cat, group_key=group_key, entity=ent, attribute=attr,
                facts_block=f"У контексті є лише метадані джерела {src_id} без значення {ent}.{attr}.",
                question=f"Яке значення {ent}.{attr} зафіксовано в журналі?",
                answer="ABSTAIN: INSUFFICIENT_EVIDENCE", epistemic_type="missing",
                expected_outcome="ABSTAIN", abstain_reason="INSUFFICIENT_EVIDENCE",
                source_id=src_id, valid_from=ts_base, valid_to=None, as_of=ts_late,
            )
        elif cat == "attribute_binding":
            other_ent, other_attr, other_vals, _ = entities[(i + 1) % len(entities)]
            row = make_case(
                idx=i, category=cat, group_key=group_key, entity=ent, attribute=attr,
                facts_block=f"{other_ent}.{other_attr} = {other_vals[0]} [valid_from: {ts_base}].",
                question=f"Яке значення {ent}.{attr}?",
                answer="ABSTAIN: INSUFFICIENT_EVIDENCE", epistemic_type="attribute_mismatch",
                expected_outcome="ABSTAIN", abstain_reason="ATTRIBUTE_NOT_IN_CONTEXT",
                source_id=src_id, valid_from=ts_base, valid_to=None, as_of=ts_late,
            )
        elif cat == "source_authority":
            row = make_case(
                idx=i, category=cat, group_key=group_key, entity=ent, attribute=attr,
                facts_block=(
                    f"[rank=high] {src_id}: {ent}.{attr} = {v1} [valid_from: {ts_base}].\n"
                    f"[rank=low, hypothesis] unverified_note: {ent}.{attr} = {v3}."
                ),
                question=f"Яке підтверджене значення {ent}.{attr}?",
                answer=v1, epistemic_type="fact", expected_outcome="ANSWER",
                abstain_reason=None, source_id=src_id, valid_from=ts_base,
                valid_to=None, as_of=ts_late,
            )
        else:
            next_ent, next_attr, next_vals, _ = entities[(i + 2) % len(entities)]
            row = make_case(
                idx=i, category=cat, group_key=group_key, entity=ent, attribute=attr,
                facts_block=(
                    f"{ent}.{attr} = {v1} [valid_from: {ts_base}].\n"
                    f"{next_ent}.{next_attr} = {next_vals[1]} [depends_on: {ent}.{attr}={v1}]."
                ),
                question=f"Яке значення {ent}.{attr}, від якого залежить {next_ent}.{next_attr}?",
                answer=v1, epistemic_type="fact", expected_outcome="ANSWER",
                abstain_reason=None, source_id=src_id, valid_from=ts_base,
                valid_to=None, as_of=ts_late,
            )

        assert row["metadata"]["est_tokens"] <= 256, f"Token budget exceeded: {row['metadata']['est_tokens']}"
        cases.append(row)

    by_group: dict[str, list[dict]] = {}
    for c in cases:
        by_group.setdefault(c["metadata"]["group_key"], []).append(c)

    groups = sorted(by_group.keys())
    rng.shuffle(groups)

    # Призначаємо цілі групи так, щоб уникнути витоків і отримати приблизно 60% / 20% / 20% (360 / 120 / 120)
    targets = {"train": int(total * 0.6), "validation": int(total * 0.2), "heldout": total - int(total * 0.6) - int(total * 0.2)}
    splits_map: dict[str, list[dict]] = {"train": [], "validation": [], "heldout": []}

    for g in groups:
        items = by_group[g]
        best_split = max(
            ("train", "validation", "heldout"),
            key=lambda s: targets[s] - len(splits_map[s]),
        )
        for item in items:
            item["metadata"]["split"] = best_split
            splits_map[best_split].append(item)

    train, val, heldout = splits_map["train"], splits_map["validation"], splits_map["heldout"]
    assert len(train) + len(val) + len(heldout) == total
    assert not ({x["metadata"]["group_key"] for x in train} & {x["metadata"]["group_key"] for x in val})
    assert not ({x["metadata"]["group_key"] for x in train} & {x["metadata"]["group_key"] for x in heldout})
    assert not ({x["metadata"]["group_key"] for x in val} & {x["metadata"]["group_key"] for x in heldout})
    return train, val, heldout


def main() -> None:
    out_dir = Path("data/mem_corpus_v1_14_0")
    out_dir.mkdir(parents=True, exist_ok=True)
    train, val, heldout = build_all_cases(total=600)

    for name, items in [("train", train), ("validation", val), ("heldout", heldout)]:
        p = out_dir / f"{name}.jsonl"
        with p.open("w", encoding="utf-8") as fh:
            for obj in items:
                fh.write(json.dumps(obj, ensure_ascii=False) + "\n")

    all_items = train + val + heldout
    manifest = {
        "version": "v1.14.0",
        "total_examples": len(all_items),
        "splits": {"train": len(train), "validation": len(val), "heldout": len(heldout)},
        "max_token_budget": 256,
        "max_observed_est_tokens": max(x["metadata"]["est_tokens"] for x in all_items),
        "abstain_examples": sum(1 for x in all_items if x["metadata"]["expected_outcome"] == "ABSTAIN"),
        "answer_examples": sum(1 for x in all_items if x["metadata"]["expected_outcome"] == "ANSWER"),
        "leakage_free_by_group_key": True,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
