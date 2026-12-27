import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from memory.atomic_memory import AtomicMemoryStore

def main():
    store = AtomicMemoryStore(":memory:")

    # 1. Запис підтверджених фактів із часовою еволюцією без втрати історії
    f1 = store.record_claim(
        "MorbLM", "architecture", "6 transformer layers (d_model=384)",
        "fact", "REPRODUCIBILITY.md#L1", "MorbLM v0.2, L3/6", "2026-10-01", 1.0,
    )
    f2 = store.record_claim(
        "CGE_Optimizer", "gate_threshold", "tau_gap = 0.25",
        "fact", "commit:f8b736f", "tau_gap: float = 0.25", "2026-12-15T15:51:00", 1.0,
    )
    f3 = store.record_claim(
        "CGE_Optimizer", "gate_threshold", "tau_gap = 0.30",
        "fact", "commit:2217d8a", "τ_gap = 0.30 обрано тільки на Diagnostic", "2026-12-15T21:32:00", 1.0,
        supersede_existing=True,
    )

    # 2. Запис інтерпретації та гіпотези (не мають змішуватися з фактами)
    h1 = store.record_claim(
        "MorbLM", "transfer_mechanism", "Orthogonal Procrustes aligns decision boundaries",
        "hypothesis", "GEO-08_plan", "Initial hypothesis before GEO-08b", "2026-12-15T21:30:00", 0.99,
    )
    i1 = store.record_claim(
        "MorbLM", "transfer_mechanism", "Forward activation Procrustes destroys readout alignment (cos=-0.0038)",
        "interpretation", "reports/v17/Stage3_GEO08c_ControlledTransfer_Report.md",
        "Subspace Procrustes (k=16): Mean cos = -0.0038", "2026-12-15T21:49:00", 0.95,
    )

    # Перевірки 6 метрик MEM-01
    provenance_rejected = False
    try:
        store.record_claim("MorbLM", "fake", "val", "fact", "", "", "2026-12-15")
    except ValueError:
        provenance_rejected = True

    hist_val = store.query("CGE_Optimizer", "gate_threshold", as_of="2026-12-15T18:00:00")
    curr_val = store.query("CGE_Optimizer", "gate_threshold")
    verified_arch = store.query("MorbLM", "transfer_mechanism", verified_only=True)
    all_arch = store.query("MorbLM", "transfer_mechanism", verified_only=False)
    missing_q = store.query("UnknownModel", "nonexistent_attr")

    checks = [
        ("Provenance Guard (відхилення запису без першоджерела)", provenance_rejected, "Rejected empty source/quote"),
        ("Epistemic Cap (гіпотеза обмежена до confidence ≤ 0.75)", h1.confidence <= 0.75, f"conf={h1.confidence:.2f}"),
        ("Epistemic Isolation (verified_only не пропускає гіпотези)", len(verified_arch) == 0 and len(all_arch) == 2, f"verified={len(verified_arch)}, total={len(all_arch)}"),
        ("Temporal Point-in-Time Query (стан на 18:00 = tau_gap 0.25)", len(hist_val) == 1 and hist_val[0].value == "tau_gap = 0.25", hist_val[0].value),
        ("Update Integrity (актуальний = 0.30, старий = superseded)", len(curr_val) == 1 and store.get_by_id(f2.fact_id).status == "superseded", f"curr={curr_val[0].value}, old_status={store.get_by_id(f2.fact_id).status}"),
        ("Abstain on Missing Knowledge (порожній результат замість галюцинації)", len(missing_q) == 0, "Returned []"),
    ]

    lines = [
        "# 🧠 Звіт MEM-01: Atomic Memory Engine & Epistemic Provenance Audit",
        f"- **Дата:** {datetime.now().isoformat()}",
        f"- **Модуль:** `memory/atomic_memory.py` (`SQLite` + `AtomicFact`)",
        "",
        "| Перевірка архітектури пам'яті | Результат | Деталі верифікації |",
        "| :--- | :---: | :--- |",
    ]
    for name, ok, det in checks:
        lines.append(f"| {name} | {'✅ PASS' if ok else '❌ FAIL'} | `{det}` |")

    out = Path.home() / "CGE-Studio" / "reports" / "mem" / "Stage1_MEM01_AtomicAudit_Report.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n" + out.read_text(encoding="utf-8"))

if __name__ == "__main__":
    main()
