#!/usr/bin/env python3
"""
Issue #96: Research Evidence Graph, Hypothesis & Negative Results Registry, and Independent Auditor.
Builds reports/audit/Research_Evidence_Graph.json linking:
  Hypothesis -> Experiment Script (SHA-256) -> Report Artifact (SHA-256) -> Verdict.
Preserves negative/inconclusive results explicitly and runs automated integrity checks.
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import fgl_protocol as fp


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()


EXPERIMENTS = [
    {
        "id": "H-FGL10",
        "stage": "FGL-10",
        "hypothesis": "Top causal SAE features generalize to blind HeldOutVault for safe weight updates.",
        "falsification_rule": "AmpTop8 < randP95 or blind vault failure -> NO_GO_WEIGHT_UPDATE",
        "script": "scripts/run_fgl10_blind_vault_validation.py",
        "report": "reports/fgl/FGL10_Blind_Vault_Validation.json",
        "verdict_key": "overall_verdict",
    },
    {
        "id": "H-FGL11",
        "stage": "FGL-11 (Stage 23)",
        "hypothesis": "AuxK or BatchTopK SAE reduces L4 dead_ratio below 10% at R^2>=0.93 and KL<=0.02.",
        "falsification_rule": "dead_ratio >= 0.10 across all variants -> INCONCLUSIVE/FALSIFIED",
        "script": "scripts/run_fgl11_dead_feature_cure.py",
        "report": "reports/fgl/FGL11_DeadFeature_Cure.json",
        "verdict_key": "overall_verdict",
    },
    {
        "id": "H-MEM12C",
        "stage": "MEM-12c",
        "hypothesis": "Structured evidence store transfers across frozen GuppyLM, MorbLM, and Qwen via VALUE | SRC (oracle_ceiling under Stage 29 audit; see H-ST29).",
        "falsification_rule": "Any model fails Val/Prov/Temp/Con >= 0.95 or Unsup > 0.05",
        "script": "scripts/run_mem12c_cross_model_transfer.py",
        "report": "reports/mem/MEM12c_CrossModel_Evidence_Transfer.json",
        "verdict_key": "overall_verdict",
    },
    {
        "id": "H-MEM12D",
        "stage": "Stage 19 / MEM-12d",
        "hypothesis": "MEM Graph + Verifier + Slot-Lock solves Multi-hop and separates Retrieval from Reader Competence (oracle_ceiling under Stage 29 audit; see H-ST29).",
        "falsification_rule": "Multi-hop or E2E < 0.95 under verifier_locked",
        "script": "scripts/run_mem12d_reader_competence.py",
        "report": "reports/mem/MEM12d_Reader_Competence_MultiHop.json",
        "verdict_key": "overall_verdict",
    },
    {
        "id": "H-ST20",
        "stage": "Stage 20",
        "hypothesis": "Procrustes / Shared Latent transfers a functional organ across frozen models above Random/Shuffled controls.",
        "falsification_rule": "Best transfer <= best control + 0.15",
        "script": "scripts/run_stage20_portable_organ_transfer2.py",
        "report": "reports/transfer/Stage20_Portable_Organ_Transfer2.json",
        "verdict_key": "overall_verdict",
    },
    {
        "id": "H-ST21",
        "stage": "Stage 21",
        "hypothesis": "Linear semantic organ trained on basic templates generalizes to unseen OOD negation structures.",
        "falsification_rule": "OOD accuracy < 0.85 or class collapse (TPR/TNR < 0.70)",
        "script": "scripts/run_stage21_semantic_generalization.py",
        "report": "reports/semantic/Stage21_Semantic_Generalization.json",
        "verdict_key": "overall_verdict",
    },
    {
        "id": "H-ST22",
        "stage": "Stage 22",
        "hypothesis": "iWSP Decimal Router + Independent Verifier achieves 100% on compositional arithmetic & prose guard.",
        "falsification_rule": "Accuracy < 1.0 or false-trigger on prose",
        "script": "scripts/run_stage22_iwsp_generalization.py",
        "report": "reports/iwsp/Stage22_iWSP_Compositional_Arithmetic.json",
        "verdict_key": "overall_verdict",
    },
    {
        "id": "H-ST24",
        "stage": "Stage 24",
        "hypothesis": "32B int8 latent packet preserves answer, uncertainty, provenance, and causality vs Random 32B.",
        "falsification_rule": "Any channel < 0.95 or CausalFlip < 0.90",
        "script": "scripts/run_stage24_organ_comm_protocol.py",
        "report": "reports/transfer/Stage24_Organ_Communication_Protocol.json",
        "verdict_key": "overall_verdict",
    },
    {
        "id": "H-ST21B",
        "stage": "Stage 21b",
        "hypothesis": "Structured Semantic Verifier resolves Stage 21 OOD negation failure without weight updates.",
        "falsification_rule": "OOD accuracy < 0.95 or TPR/TNR < 0.95",
        "script": "scripts/run_stage21b_structured_semantic_verifier.py",
        "report": "reports/semantic/Stage21b_Structured_Semantic_Verifier.json",
        "verdict_key": "overall_verdict",
    },
    {
        "id": "H-FGL11B",
        "stage": "FGL-11b",
        "hypothesis": "Scaling AuxK & JumpReLU SAE to full FGL-00 L4 cache (14,036 tokens) cures dead features.",
        "falsification_rule": "dead_ratio >= 0.10 or R^2 < 0.93 or KL > 0.02 across all variants",
        "script": "scripts/run_fgl11b_full_cache_sae.py",
        "report": "reports/fgl/FGL11b_FullCache_SAE.json",
        "verdict_key": "overall_verdict",
    },
    {
        "id": "H-ST29",
        "stage": "Stage 29 (P0 Audit)",
        "hypothesis": "Frozen readers select exact VALUE | SRC without oracle gold leakage (candidate_set_fsm).",
        "falsification_rule": "Exact < 0.85 or Val/Abst < 0.80 under non-leaky candidate_set_fsm -> FALSIFIED",
        "script": "scripts/run_stage29_mem_gold_leakage_audit.py",
        "report": "reports/mem/Stage29_MEM_Gold_Leakage_Audit.json",
        "verdict_key": "overall_verdict",
    },
    {
        "id": "H-MEM13",
        "stage": "MEM-13 (P1 Rerun)",
        "hypothesis": "Calibrating abstain_bias yields high selective accuracy at low risk without gold leakage.",
        "falsification_rule": "Selective accuracy remains low or high risk across coverage curve -> INCONCLUSIVE",
        "script": "scripts/run_mem13_selective_reader.py",
        "report": "reports/mem/MEM13_Selective_Reader_Coverage_Risk.json",
        "verdict_key": "overall_verdict",
    },
    {
        "id": "H-ST30",
        "stage": "Stage 30 (P1)",
        "hypothesis": "Bidirectional organ transfer (GuppyLM <-> MorbLM <-> Qwen) beats Random/Shuffled controls.",
        "falsification_rule": "Best Procrustes/CCA accuracy <= best control + 0.20",
        "script": "scripts/run_stage30_bidirectional_causal_portability.py",
        "report": "reports/transfer/Stage30_Bidirectional_Causal_Portability.json",
        "verdict_key": "overall_verdict",
    },
    {
        "id": "H-ST32",
        "stage": "Stage 32 (P2)",
        "hypothesis": "Activation/Fisher pruning outperforms random pruning at 75%-90% organ sparsity.",
        "falsification_rule": "Importance pruning <= random pruning + 0.05 at 90% sparsity -> INCONCLUSIVE",
        "script": "scripts/run_stage32_functional_organ_compression.py",
        "report": "reports/compression/Stage32_Functional_Organ_Compression.json",
        "verdict_key": "overall_verdict",
    },
    {
        "id": "H-ST34",
        "stage": "Stage 34 / GEO-12A (Audited Fix)",
        "hypothesis": "Quantized Representation & Organ Transfer (fake quant, orthogonal Hadamard padding) preserves accuracy.",
        "falsification_rule": "TransferAcc < 0.90 (BF16/Q8/Q4) or < 0.85 (Ternary_Rotated)",
        "script": "scripts/run_stage34_geo12_quantization_transfer.py",
        "report": "reports/quant/Stage34_GEO12_Quantization_Transfer.json",
        "verdict_key": "overall_verdict",
    },
    {
        "id": "H-JEPA01",
        "stage": "CGE-JEPA-01 (P0)",
        "hypothesis": "Action-conditioned JEPA latent predictor generalizes to OOD transitions without collapse.",
        "falsification_rule": "OOD top-1 < 0.70 or std_min < 0.05 -> INCONCLUSIVE",
        "script": "scripts/run_cge_jepa01_predictive_latent.py",
        "report": "reports/jepa/CGE_JEPA01_Predictive_Latent_Geometry.json",
        "verdict_key": "overall_verdict",
    },
    {
        "id": "H-MEM14",
        "stage": "MEM-14 (P0)",
        "hypothesis": "MemKernel compact binary store (<=128KB) matches MEM Graph accuracy at <25% size and beats Flat RAG.",
        "falsification_rule": "Acc < 0.99 or bytes >= 25% of MEM Graph or Acc <= Flat RAG + 0.30",
        "script": "scripts/run_mem14_memkernel_benchmark.py",
        "report": "reports/mem/MEM14_MemKernel_vs_Graph_RAG.json",
        "verdict_key": "overall_verdict",
    },
    {
        "id": "H-UMB01",
        "stage": "CGE-UMB-01 (P1)",
        "hypothesis": "IA3, LoRA, Steering, and GOR achieve >=0.90 ID/OOD with zero base forgetting on frozen MorbLM.",
        "falsification_rule": "Best OOD < 0.90 or forgetting_delta != 0",
        "script": "scripts/run_cge_umb01_universal_benchmark.py",
        "report": "reports/benchmark/CGE_UMB01_Universal_Benchmark.json",
        "verdict_key": "overall_verdict",
    },
    {
        "id": "H-UMB02",
        "stage": "CGE-UMB-02 (P1)",
        "hypothesis": "Latent modification methods (IA3/LoRA/Steering/GOR/ROME/TTT) generalize to hard Stage 21 OOD negation.",
        "falsification_rule": "All 6 methods fail OOD >= 0.85 (TPR/TNR >= 0.75) -> FALSIFIED",
        "script": "scripts/run_cge_umb02_hard_ood_rome_ttt.py",
        "report": "reports/benchmark/CGE_UMB02_Hard_OOD_ROME_TTT.json",
        "verdict_key": "overall_verdict",
    },
    {
        "id": "H-ST21C",
        "stage": "Stage 21c (P1)",
        "hypothesis": "Structured keyword verifier classifies a controlled 48-item in-file UK/EN negation & epistemic suite (scoped; requires blind Stage 21d holdout for true OOD).",
        "falsification_rule": "Acc < 0.90 or TPR/TNR < 0.85 -> INCONCLUSIVE",
        "script": "scripts/run_stage21c_naturalistic_negation.py",
        "report": "reports/semantic/Stage21c_Naturalistic_Negation_OOD.json",
        "verdict_key": "overall_verdict",
    },
]


def main() -> None:
    t0 = time.time()
    repo_ver = fp.read_repo_version()

    hyp_registry = []
    neg_registry = []
    edges = []
    audit_errors = []

    for exp in EXPERIMENTS:
        rep_p = ROOT / exp["report"]
        scr_p = ROOT / exp["script"]
        if not rep_p.exists():
            audit_errors.append(f"Missing report: {exp['report']}")
            continue
        if not scr_p.exists():
            audit_errors.append(f"Missing script: {exp['script']}")
            continue

        data = json.loads(rep_p.read_text(encoding="utf-8"))
        verdict = data.get(exp["verdict_key"], data.get("overall_verdict", data.get("verdict", "UNKNOWN")))
        if verdict not in fp.VALID_VERDICTS:
            audit_errors.append(f"Invalid verdict {verdict!r} in {exp['report']}")
        if data.get("repo_version") != repo_ver:
            audit_errors.append(f"Version mismatch in {exp['report']}: {data.get('repo_version')} != {repo_ver}")

        rep_sha = sha256_file(rep_p)
        scr_sha = sha256_file(scr_p)

        entry = {
            "id": exp["id"],
            "stage": exp["stage"],
            "hypothesis": exp["hypothesis"],
            "falsification_rule": exp["falsification_rule"],
            "script": exp["script"],
            "script_sha256": scr_sha,
            "report": exp["report"],
            "report_sha256": rep_sha,
            "verdict": verdict,
        }
        hyp_registry.append(entry)
        edges.append({"from": exp["id"], "via": exp["script"], "artifact": exp["report"], "verdict": verdict})

        if verdict in ("FALSIFIED", "INCONCLUSIVE"):
            neg_registry.append(
                {
                    "id": exp["id"],
                    "stage": exp["stage"],
                    "verdict": verdict,
                    "report": exp["report"],
                    "report_sha256": rep_sha,
                    "lesson": exp["falsification_rule"],
                }
            )

    graph = {
        "repo_version": repo_ver,
        "stage": "Research Evidence Graph & Independent Auditor",
        "auditor_summary": {
            "status": "PASS" if not audit_errors else "FAIL",
            "total_hypotheses": len(hyp_registry),
            "supported_count": sum(1 for h in hyp_registry if h["verdict"] == "SUPPORTED"),
            "negative_or_inconclusive_count": len(neg_registry),
            "errors": audit_errors,
        },
        "hypothesis_registry": hyp_registry,
        "negative_results_registry": neg_registry,
        "evidence_edges": edges,
        "wall_sec": round(time.time() - t0, 3),
    }

    out_p = ROOT / "reports" / "audit" / "Research_Evidence_Graph.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(graph, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    sm = graph["auditor_summary"]
    print(
        f"=== Evidence Graph Built [{graph['wall_sec']}s] | status={sm['status']} | "
        f"total={sm['total_hypotheses']} (SUPPORTED={sm['supported_count']}, "
        f"NEG/INC={sm['negative_or_inconclusive_count']}) -> {out_p} ==="
    )
    if audit_errors:
        raise SystemExit(f"Auditor failed: {audit_errors}")


if __name__ == "__main__":
    main()
