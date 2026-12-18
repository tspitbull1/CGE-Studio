import json
from pathlib import Path

s15 = json.loads(Path("reports/mem/Stage15e_Full_Model_Comparison.json").read_text(encoding="utf-8"))
s23 = json.loads(Path("reports/mem/Stage23_MEM10_BlindBenchmark.json").read_text(encoding="utf-8"))

baseline = {
    "stage": "Stage 1 — Behavioral Baseline",
    "sources": [
        "reports/mem/Stage15e_Full_Model_Comparison.json",
        "reports/mem/Stage23_MEM10_BlindBenchmark.json",
    ],
    "validation_heldout": s15,
    "blind_mem10_360": s23.get("models", {}),
}

Path("audit/stage1_baseline.json").write_text(
    json.dumps(baseline, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
)

lines = [
    "# MorbLM Evolution Lab — Stage 1: Behavioral Baseline",
    "",
    "**Статус:** Зафіксовано базові метрики до будь-якого нового навчання.",
    "",
    "## 1. Validation & Heldout (`Stage15e_Full_Model_Comparison.json`)",
    "| Model | Val strict | Val value | Val abstain_pref | Heldout strict | Heldout abstain_pref | Top pred (val) |",
    "|---|---:|---:|---:|---:|---:|---|",
]

for name, data in s15.items():
    if not isinstance(data, dict) or "validation" not in data:
        continue
    v = data.get("validation", {})
    h = data.get("heldout", {})
    pred = str(v.get("top_pred", "")).replace("|", "/")[:28]
    lines.append(
        f"| `{name}` | {v.get('strict_exact', 0):.2f} | {v.get('value_exact', 0):.2f} | "
        f"{v.get('abstain_prefix', 0):.2f} | {h.get('strict_exact', 0):.2f} | "
        f"{h.get('abstain_prefix', 0):.2f} | `{pred}` |"
    )

lines += [
    "",
    "## 2. Blind Benchmark — 360 сценаріїв (`Stage23_MEM10_BlindBenchmark.json`)",
    "| Model | strict_exact | value_exact | abstain_prefix | validator_e2e | numeric_direct | temporal_transition | wall_sec |",
    "|---|---:|---:|---:|---:|---:|---:|---:|",
]

for name, m in s23.get("models", {}).items():
    cats = m.get("by_category", {})
    num_e = cats.get("numeric_direct", {}).get("exact", 0.0)
    tmp_e = cats.get("temporal_transition", {}).get("exact", 0.0)
    lines.append(
        f"| `{name}` | {m.get('strict_exact', 0):.4f} | {m.get('value_exact', 0):.4f} | "
        f"{m.get('abstain_prefix', 0):.4f} | {m.get('validator_e2e', 0):.4f} | "
        f"{num_e:.4f} | {tmp_e:.4f} | {m.get('wall_sec', 0):.2f}s |"
    )

lines += [
    "",
    "## 3. Головні цілі покращення (Stage 2+)",
    "1. Прибрати дегенеративне повторення (`v0.3_sft`) та перенавчання на validation (`v0.3b_sft`).",
    "2. Підняти `numeric_direct` і `temporal_transition` з `0.0000` на Blind-наборі без втрати `abstain_prefix`.",
    "3. Зберегти `GuppyLM_baseline` незмінним як науковий контроль.",
]

Path("reports/stage1_baseline.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
print("Wrote audit/stage1_baseline.json and reports/stage1_baseline.md")
