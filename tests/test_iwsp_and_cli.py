import pytest
"""Smoke tests for Stage 13 iWSP organs (IWS-01/02/03/07/08) and MorbLMUnified routing."""

import torch
from scripts.run_iws01_pilot import build_iwsp_net
from scripts.run_iws02_arithmetic import build_iwsp_arith
from scripts.run_iws07_text_bottleneck import SPECS, build_iwsp_addsub, reconstruct_from_spec
from scripts.run_iws08_mem10_hybrid import solve_mem10_item


def test_iws01_equality():
    net = build_iwsp_net()
    with torch.no_grad():
        assert net(torch.tensor([[42.0, 42.0]])).item() > 0.0
        assert net(torch.tensor([[42.0, 43.0]])).item() < 0.0


def test_iws02_max_delta():
    net = build_iwsp_arith()
    with torch.no_grad():
        out = net(torch.tensor([[250.0, 180.0]]))[0]
        assert round(out[0].item()) == 250
        assert round(out[1].item()) == -70


def test_iws03_add_sub():
    net = build_iwsp_addsub()
    with torch.no_grad():
        out = net(torch.tensor([[347.0, 589.0]]))[0]
        assert round(out[0].item()) == 936
        assert round(out[1].item()) == -242


def test_iws07_text_bottleneck_reconstruction():
    rec = reconstruct_from_spec("iws03_add_sub", SPECS["iws03_add_sub"])
    with torch.no_grad():
        out = rec(torch.tensor([[100.0, 25.0]]))[0]
        assert round(out[0].item()) == 125
        assert round(out[1].item()) == 75


def test_iws08_mem10_solver():
    eq_net, arith_net = build_iwsp_net(), build_iwsp_arith()
    msg = (
        "Факти: ZephyrRT.drift_tol = 0.18 о 2027-01-22T10:00:00; "
        "ZephyrRT.drift_tol змінився з 0.18 на 512 о 2027-01-22T17:00:00.\n"
        "Питання: Яке актуальне значення ZephyrRT.drift_tol?"
    )
    assert solve_mem10_item(msg, eq_net, arith_net) == "512"


def test_stage14_4_organ_compiler_sha256_roundtrip():
    from scripts.run_fgl01_sae import SparseAutoencoder
    from scripts.run_stage14_2_feature_to_organ import ExtractedFeatureOrgan
    from scripts.run_stage14_4_organ_compiler import compile_spec, organ_sha256, reconstruct_organ_from_spec

    torch.manual_seed(0)
    sae = SparseAutoencoder(d_model=16, expansion=2)
    fids = [1, 4, 7, 12]
    organ = ExtractedFeatureOrgan(sae.b_dec.data, sae.encoder.weight.data[fids], sae.encoder.bias.data[fids])
    with torch.no_grad():
        organ.head.weight.copy_(torch.tensor([[0.25, -0.5, 0.75, -0.125]]))
        organ.head.bias.copy_(torch.tensor([0.1]))
    spec = compile_spec("smoke_task", fids, organ)
    rec = reconstruct_organ_from_spec(spec, sae)
    assert organ_sha256(organ) == organ_sha256(rec)


def test_morblm_v1_runtime_routing():
    from morblm_unified_cli import MorbLMv1Runtime

    rt = MorbLMv1Runtime(lazy_backbone=True)
    assert rt.route_and_answer("347 + 589")["answer"] == "936"
    assert rt.route_and_answer("max(250, 180)")["route"] == "iws01_02_cmp"


def test_morblm_v1_strict_router_ignores_prose():
    from morblm_unified_cli import MorbLMv1Runtime

    assert MorbLMv1Runtime._STRICT_ARITH_RE.match("347 + 589") is not None
    assert MorbLMv1Runtime._STRICT_ARITH_RE.match("Дата 2026-12-19 та версія 1+2") is None


def test_morblm_v1_strict_mem10_schema():
    from morblm_unified_cli import MorbLMv1Runtime

    assert MorbLMv1Runtime.is_valid_mem10_schema("Факти:\n- A.x = 10\nПитання: Яке A.x?") is True
    assert MorbLMv1Runtime.is_valid_mem10_schema("Сьогодні є Факти: і Питання: без структури") is False


def test_morblm_v1_missing_bundle_compare_views_safe():
    from morblm_unified_cli import MorbLMv1Runtime

    rt = MorbLMv1Runtime(bundle_path="/nonexistent_bundle.pt", lazy_backbone=True, verify_integrity=False)
    try:
        res = rt.compare_views("a", "b")
    except ModuleNotFoundError as exc:
        if exc.name and exc.name.split(".")[0] == "guppylm":
            pytest.skip("guppylm not installed")
        raise
    assert res["error"] == "view_adapter_unavailable"


def test_morblm_companion_adapter_fast_and_escalate():
    from integrations.morblm_companion_adapter import MorbLMCompanionAdapter

    ad = MorbLMCompanionAdapter(escalate_open_ended=True, lazy_backbone=True)
    assert ad.handle_message("347 + 589")["answer"] == "936"
    assert ad.handle_message("Привіт, розкажи про Пікачу!")["handled"] is False


def test_morblm_companion_adapter_stage17_3_numeric_conflict():
    from integrations.morblm_companion_adapter import MorbLMCompanionAdapter

    ad = MorbLMCompanionAdapter(escalate_open_ended=True, lazy_backbone=True)
    res = ad.handle_message("Параметр Core.ttl = 300.", memory_fact="Факт: Core.ttl = 120.")
    assert res["handled"] is True
    assert res["route"] == "stage17_3_iws01_numeric"
    assert res["emotion"] == "alert"


def test_morblm_v1_ed25519_manifest_tamper_fails_closed(tmp_path, monkeypatch):
    import json
    import morblm_unified_cli as cli
    from morblm_unified_cli import MorbLMv1Runtime

    real_root = cli.ROOT
    manifest_src = real_root / "artifacts_manifest.json"
    sig_src = real_root / "artifacts_manifest.json.sig"
    pub_src = real_root / "artifacts_manifest.pub"
    if not (manifest_src.exists() and sig_src.exists() and pub_src.exists()):
        pytest.skip("Ed25519 manifest files not present in repo root")

    fake_root = tmp_path / "repo"
    fake_root.mkdir()
    data = json.loads(manifest_src.read_text(encoding="utf-8"))
    data["artifacts_sha256"]["backbone"] = "0" * 64
    (fake_root / "artifacts_manifest.json").write_text(
        json.dumps(data, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    (fake_root / "artifacts_manifest.json.sig").write_text(
        sig_src.read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    (fake_root / "artifacts_manifest.pub").write_text(
        pub_src.read_text(encoding="utf-8"),
        encoding="utf-8",
    )

    monkeypatch.setattr(cli, "ROOT", fake_root)
    rt = MorbLMv1Runtime.__new__(MorbLMv1Runtime)
    rt.model_path = tmp_path / "missing_backbone.pt"
    rt.bundle_path = tmp_path / "missing_bundle.pt"
    rt.data_dir = tmp_path
    rt.backbone_verified = False
    rt.bundle_verified = False

    with pytest.raises(Exception):
        rt._verify_external_manifest()


def test_morblm_v1_mem10_rejects_malformed_lines():
    from morblm_unified_cli import MorbLMv1Runtime

    assert MorbLMv1Runtime.is_valid_mem10_schema(
        "Факти: Core.ttl = 120; Core.mode = fast.\nПитання: Яке Core.ttl?"
    ) is True
    # Mixed valid + broken line in Факти:
    assert MorbLMv1Runtime.is_valid_mem10_schema(
        "Факти: Core.ttl = 120; broken_line_without_equals\nПитання: Яке Core.ttl?"
    ) is False
    # Empty value
    assert MorbLMv1Runtime.is_valid_mem10_schema(
        "Факти: Core.ttl = \nПитання: Яке Core.ttl?"
    ) is False
    # Missing Entity.attr in Питання:
    assert MorbLMv1Runtime.is_valid_mem10_schema(
        "Факти: Core.ttl = 120.\nПитання: Що там взагалі?"
    ) is False


def test_morblm_v1_missing_manifest_fails_closed(tmp_path, monkeypatch):
    import morblm_unified_cli as cli
    from morblm_unified_cli import MorbLMv1Runtime

    empty_root = tmp_path / "empty_repo"
    empty_root.mkdir()
    monkeypatch.setattr(cli, "ROOT", empty_root)

    rt = MorbLMv1Runtime.__new__(MorbLMv1Runtime)
    rt.model_path = tmp_path / "missing_backbone.pt"
    rt.bundle_path = tmp_path / "missing_bundle.pt"
    rt.data_dir = tmp_path
    rt.backbone_verified = False
    rt.bundle_verified = False

    with pytest.raises(FileNotFoundError):
        rt._verify_external_manifest()
