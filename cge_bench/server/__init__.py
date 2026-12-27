"""FastAPI backend and zero-build 2-window SPA server for cge-bench."""

from cge_bench.server.app import create_app

__all__ = ["create_app"]
