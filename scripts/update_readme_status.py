import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parent.parent
README = ROOT / "README.md"

START_MARKER = "<!-- CGE_RELEASES_START -->"
END_MARKER = "<!-- CGE_RELEASES_END -->"


def _git(args: list[str]) -> str:
    res = subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=False)
    return res.stdout.strip()


def _read_json(rel_path: str) -> dict:
    p = ROOT / rel_path
    if not p.exists():
        return {}
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return {}


def build_block() -> str:
    head_short = _git(["rev-parse", "--short", "HEAD"])
    branch = _git(["rev-parse", "--abbrev-ref", "HEAD"])
    geo_diff = _git(["diff", "--stat", "v1.7.0..HEAD", "--", "causal/", "models/", "benchmark/", "donors/", "reports/v15/", "reports/v16/", "reports/v17/"])
    geo_status = "без змін (заморожено з `v1.7.0`)" if not geo_diff else "є зміни (перевірити)"

    r14 = _read_json("reports/mem/Stage14_MEM141_ReaderBenchmark.json")
    r15 = _read_json("reports/mem/Stage15_MEM150_MorbLM_v03_SFT.json")
    r16 = _read_json("reports/mem/Stage16_MEM160_Baselines.json")
    r17 = _read_json("reports/mem/Stage17_MEM170_GEO09_Suite.json")

    val_before = r15.get("validation_before", {}).get("eval_loss", "—")
    val_after = r15.get("validation_after", {}).get("eval_loss", "—")
    held_before = r15.get("heldout_before", {}).get("eval_loss", "—")
    held_after = r15.get("heldout_after", {}).get("eval_loss", "—")

    g16_val = r16.get("validation", {}).get("temporal_graph_baseline", {}).get("grounded_accuracy", "—")
    g17_val_b = r17.get("validation", {}).get("GEO-09D_evidence_boundary", {}).get("boundary_alignment_rate", "—")
    g17_held_b = r17.get("heldout", {}).get("GEO-09D_evidence_boundary", {}).get("boundary_alignment_rate", "—")
    n14 = r14.get("total_cases", 123)

    lines = [
        START_MARKER,
        "## Актуальний стан та релізи",
        "",
        f"- **Актуальна гілка та коміт:** `{branch}` (`{head_short}`)",
        f"- **Заморожений GEO-стек (`v1.7.0..HEAD`):** {geo_status}",
        "",
        "| Версія | Що зроблено | Ключова метрика / результат | Звіт / скрипт |",
        "| :--- | :--- | :--- | :--- |",
        "| **`v1.13.3`** | Явні `event_id`/`claim_id` у `_log_trans`, єдиний власник транзакції та відкат після збою | Атомарний відкат у `MemoryAuditService` | `memory/audit_service.py` |",
        "| **`v1.14.0`** | Корпус заземлення 600 прикладів (`361` train / `123` val / `116` heldout, ≤256 токенів) | `600/600` перевірено в ізольованих інстансах | `data/mem_corpus_v1_14_0/` |",
        f"| **`v1.14.1`** | Каркас бенчмарку читачів (`GuppyLM`, `MorbLM-v0.2`, `Qwen`) | Валідаційний звіт на `{n14}` кейсах | `reports/mem/Stage14_MEM141_ReaderBenchmark.json` |",
        f"| **`v1.15.0`** | SFT копії `MorbLM_v0.3_sft.pt` (2 епохи, 182 кроки) | Val loss `{val_before} -> {val_after}`, Heldout loss `{held_before} -> {held_after}` | `reports/mem/Stage15_MEM150_MorbLM_v03_SFT.json` |",
        f"| **`v1.16.0`** | Контрольні baseline: темпоральний граф і лінійний зсув активацій (`alpha=0.05`) | Graph grounded acc: `{g16_val}` | `reports/mem/Stage16_MEM160_Baselines.json` |",
        f"| **`v1.17.0`** | Пакет `GEO-09A..D` з matched-KL та random-direction контролями | Boundary alignment: val `{g17_val_b}`, heldout `{g17_held_b}` | `reports/mem/Stage17_MEM170_GEO09_Suite.json` |",
        END_MARKER,
    ]
    return "\n".join(lines)


def main() -> None:
    block = build_block()
    current = README.read_text(encoding="utf-8") if README.exists() else "# CGE-Studio\n"
    if START_MARKER in current and END_MARKER in current:
        pre = current.split(START_MARKER, 1)[0].rstrip()
        post = current.split(END_MARKER, 1)[1].lstrip()
        updated = f"{pre}\n\n{block}\n\n{post}" if post else f"{pre}\n\n{block}\n"
    else:
        updated = f"{current.rstrip()}\n\n{block}\n"
    README.write_text(updated, encoding="utf-8")
    print("✓ Updated README.md release status block")


if __name__ == "__main__":
    main()
