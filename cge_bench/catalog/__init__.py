"""Catalog, compatibility matcher, and two-axis verdict engine."""

from cge_bench.catalog.matcher import PAIRWISE_ONLY_IDS, match_tests
from cge_bench.catalog.registry_data import CAVEAT_DESCRIPTIONS, load_catalog
from cge_bench.catalog.verdicts import extract_verdict

__all__ = [
    "CAVEAT_DESCRIPTIONS",
    "PAIRWISE_ONLY_IDS",
    "extract_verdict",
    "load_catalog",
    "match_tests",
]
