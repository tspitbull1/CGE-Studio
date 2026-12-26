"""Regression test for P2 audit item: _extract_l5() must remove forward hook even on exception."""

import importlib.util
import types
from pathlib import Path
import pytest
import torch
import torch.nn as nn

_ROOT_CLI = Path(__file__).resolve().parent.parent / "morblm_unified_cli.py"
_SPEC = importlib.util.spec_from_file_location("root_morblm_unified_cli", _ROOT_CLI)
_MOD = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MOD)
MorbLMv1Runtime = _MOD.MorbLMv1Runtime


class _FailingModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.blocks = nn.ModuleList([nn.Identity() for _ in range(6)])

    def forward(self, x):
        raise RuntimeError("simulated forward failure")


def test_extract_l5_removes_hook_on_exception():
    rt = MorbLMv1Runtime.__new__(MorbLMv1Runtime)
    rt.model = _FailingModel()
    rt.layer_idx = 5
    rt.ort_session = None
    rt.cfg = types.SimpleNamespace(max_seq_len=32)
    rt.tok = types.SimpleNamespace(encode=lambda _t: types.SimpleNamespace(ids=[1, 2, 3]))
    rt._ensure_backbone = lambda: None

    with pytest.raises(RuntimeError, match="simulated forward failure"):
        rt._extract_l5("test prompt")

    assert len(rt.model.blocks[5]._forward_hooks) == 0, "Forward hook leaked after exception!"
