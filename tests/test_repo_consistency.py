"""Regression tests using VERSION as the single source of truth across docs and reports."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EXPECTED_VERSION = (ROOT / "VERSION").read_text(encoding="utf-8").strip()


def test_no_stale_versions_in_readme_and_manifests():
    files = [ROOT / "README.md"] + [
        p for p in ROOT.rglob("*manifest*")
        if p.is_file() and ".git" not in p.parts and ".venv" not in p.parts
    ]
    for f in files:
        txt = f.read_text(encoding="utf-8")
        assert "v1.13.2" not in txt, f"Stale version v1.13.2 found in {f}"
    readme_txt = (ROOT / "README.md").read_text(encoding="utf-8")
    assert EXPECTED_VERSION in readme_txt
    assert "150/150" in readme_txt


def test_all_reports_have_consistent_repo_version():
    reports = list((ROOT / "reports").rglob("*.json"))
    assert len(reports) >= 1
    for rp in reports:
        data = json.loads(rp.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            assert data.get("repo_version") == EXPECTED_VERSION, f"Stale repo_version in {rp}"
