"""Integration tests for MorbLM Modular Cognitive Runtime CLI (v2.2.0)."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import morblm_modular_runtime as rt


def test_runtime_arithmetic_and_prose_guard():
    r1 = rt.run_modular_runtime("(347 + 589) - 126")
    assert r1["route"] == "ARITHMETIC" and r1["answer"] == "810"
    assert len(bytes.fromhex(r1["packet"]["packet_hex"])) == 32

    r2 = rt.run_modular_runtime("Привіт, розкажи про архітектуру CGE-Studio.")
    assert r2["route"] == "PROSE_PASS_TO_LLM" and r2["answer"] == "PASS_TO_LLM"


def test_runtime_memory_multihop_and_contradiction():
    facts = [
        "t=1 | Оріон.вузол = Вега | джерело=SRC-A",
        "t=1 | Вега.порт = 8080 | джерело=SRC-B",
    ]
    r_hop = rt.run_modular_runtime("Яке значення порт має вузол, на який вказує Оріон?", memory_facts=facts)
    assert r_hop["route"] == "MEMORY_QUERY" and r_hop["answer"] == "8080 | SRC-B" and r_hop["abstain"] is False

    conflict = [
        "t=2 | Оріон.порт = 8080 | джерело=SRC-A",
        "t=2 | Оріон.порт = 404 | джерело=SRC-B",
    ]
    r_con = rt.run_modular_runtime("Яке значення Оріон.порт?", memory_facts=conflict)
    assert r_con["answer"] == "ABSTAIN" and r_con["abstain"] is True


def test_runtime_semantic_verifier_ood():
    r_ok = rt.run_modular_runtime("Жоден сенсор не спростував твердження, що Оріон.порт залишається рівним 8080.", verify_mode=True)
    assert r_ok["route"] == "SEMANTIC_VERIFY" and r_ok["label"] == 1

    r_no = rt.run_modular_runtime("Значення порт справді стало 8080, однак це стосується Вега, а не Оріон.", verify_mode=True)
    assert r_no["route"] == "SEMANTIC_VERIFY" and r_no["label"] == 0


def test_runtime_memory_corroborated_sources_deterministic():
    facts_ba = [
        "t=2 | Оріон.порт = 8080 | джерело=SRC-B",
        "t=2 | Оріон.порт = 8080 | джерело=SRC-A",
    ]
    facts_ab = list(reversed(facts_ba))
    r_ba = rt.run_modular_runtime("Яке значення Оріон.порт?", memory_facts=facts_ba)
    r_ab = rt.run_modular_runtime("Яке значення Оріон.порт?", memory_facts=facts_ab)
    assert r_ba["answer"] == "8080 | SRC-A" and r_ba["abstain"] is False
    assert r_ab["answer"] == "8080 | SRC-A" and r_ab["abstain"] is False
