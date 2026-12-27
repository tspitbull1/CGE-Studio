"""Command-line interface for cge-bench (serve, doctor, models, catalog, run, report, upload)."""

from __future__ import annotations

import argparse
import json
import sys
import time
import webbrowser
from collections import Counter
from pathlib import Path
from typing import Sequence

from cge_bench.catalog.matcher import match_tests
from cge_bench.catalog.registry_data import load_catalog
from cge_bench.config import DEFAULT_RESULTS_BRANCH, discover_repo_root
from cge_bench.llm.hardware import probe_environment
from cge_bench.llm.hf_hub import download_hf_model
from cge_bench.llm.presets import list_presets
from cge_bench.llm.prober import probe_api_endpoint, probe_local_model
from cge_bench.llm.store import ModelStore
from cge_bench.reporting.exporter import export_html, export_json, export_markdown, write_export_bundle
from cge_bench.reporting.github_upload import _sanitize_secret, check_github_owner, upload_run_to_github
from cge_bench.runner.executor import BenchmarkExecutor
from cge_bench.runner.storage import RunStorage


def _cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn  # noqa: PLC0415

    from cge_bench.server.app import create_app  # noqa: PLC0415

    app = create_app()
    url = f"http://{args.host}:{args.port}/"
    print(f"cge-bench listening at {url} (Ctrl+C to stop)")
    if not args.no_browser:
        try:
            webbrowser.open(url)
        except Exception:
            pass
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")
    return 0


def _cmd_doctor(args: argparse.Namespace) -> int:
    repo_root = discover_repo_root()
    env = probe_environment(repo_root=repo_root)
    gh = check_github_owner()
    if args.json:
        print(json.dumps({"environment": env.model_dump(mode="json"), "github": gh.model_dump(mode="json")}, ensure_ascii=False, indent=2))
        return 0
    print(f"Repository: {env.repo_root} ({env.repo_version} @ {env.repo_commit})")
    print(f"Python:     {env.python_version}")
    print(f"OS/Kernel:  {env.os_name} / {env.kernel}")
    print(f"CPU:        {env.cpu_model} ({env.cpu_cores} cores, SIMD={','.join(env.simd_flags) or 'none'})")
    print(f"RAM:        {env.ram_available_gb:.2f} / {env.ram_total_gb:.2f} GB free")
    print(f"Disk free:  {env.disk_free_gb:.2f} GB")
    print(f"GPU:        {env.gpu_name if env.has_gpu else 'CPU-only'}")
    print(f"PyTorch:    {env.torch_version or 'not installed'}")
    print(f"HF Transf.: {env.transformers_version or 'not installed'}")
    print(f"Assets:     CGE_DATA={env.has_cge_data} guppylm={env.has_guppylm} MorbLM={env.has_morblm_bundle}")
    print(f"GitHub:     authenticated={gh.authenticated} owner={gh.is_owner} ({gh.reason})")
    return 0


def _cmd_models(args: argparse.Namespace) -> int:
    store = ModelStore()
    action = args.models_action
    if action == "list":
        models = store.list()
        if args.json:
            print(json.dumps([m.model_dump(mode="json") for m in models], ensure_ascii=False, indent=2))
        else:
            if not models:
                print("No models registered.")
            for m in models:
                print(f"{m.model_id}\t{m.kind.value}\t{m.arch_class or '-'}\t{m.block_accessor or '-'}\t{m.display_name}")
        return 0
    if action == "presets":
        presets = list_presets()
        if args.json:
            print(json.dumps(presets, ensure_ascii=False, indent=2))
        else:
            for p in presets:
                print(f"{p['repo_id']}\t{p['params_label']}\t~{p['est_ram_gb']}GB\t{p['display_name']}")
        return 0
    if action == "register-local":
        p = probe_local_model(args.path, display_name=args.name)
        store.upsert(p)
        print(json.dumps(p.model_dump(mode="json"), ensure_ascii=False, indent=2))
        return 0
    if action == "register-api":
        p = probe_api_endpoint(args.base_url, args.model_name, api_key=args.api_key)
        if p.probe_status != "ok":
            err = _sanitize_secret(p.probe_error or f"API endpoint unreachable ({p.probe_status})", args.api_key)
            print(f"Error: {err}", file=sys.stderr)
            return 1
        store.upsert(p)
        print(json.dumps(p.model_dump(mode="json"), ensure_ascii=False, indent=2))
        return 0
    if action == "download":
        p = download_hf_model(args.repo_id)
        store.upsert(p)
        print(json.dumps(p.model_dump(mode="json"), ensure_ascii=False, indent=2))
        return 0
    if action == "delete":
        ok = store.delete(args.model_id, remove_files=args.remove_files)
        if not ok:
            print(f"Model not found: {args.model_id}", file=sys.stderr)
            return 1
        print(f"Deleted: {args.model_id}")
        return 0
    return 1


def _cmd_catalog(args: argparse.Namespace) -> int:
    repo_root = discover_repo_root()
    entries = load_catalog(repo_root)
    counts = Counter(e.category for e in entries)
    if args.json:
        print(
            json.dumps(
                {
                    "total": len(entries),
                    "counts": dict(counts),
                    "entries": [e.model_dump(mode="json") for e in entries],
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return 0
    print(f"CGE-Studio Test Catalog: {len(entries)} total")
    print(
        f"  run_script:   {counts.get('run_script', 0)}\n"
        f"  extra_eval:   {counts.get('extra_eval', 0)}\n"
        f"  pytest_suite: {counts.get('pytest_suite', 0)}"
    )
    fam_counts = Counter(e.family for e in entries)
    fam_summary = ", ".join(f"{k}={v}" for k, v in sorted(fam_counts.items()))
    print(f"  families:     {fam_summary}")
    if args.model:
        store = ModelStore()
        models = [m for m in (store.get(mid) for mid in args.model.split(",") if mid.strip()) if m is not None]
        env = probe_environment(repo_root=repo_root)
        decisions = match_tests(entries, models, env)
        compat = sum(1 for d in decisions.values() if d.compatible)
        print(f"  compatible for [{args.model}]: {compat}/{len(entries)}")
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    repo_root = discover_repo_root()
    entries = load_catalog(repo_root)
    env = probe_environment(repo_root=repo_root)
    store = ModelStore()
    models = []
    if args.models:
        for mid in [x.strip() for x in args.models.split(",") if x.strip()]:
            m = store.get(mid)
            if m is None:
                print(f"Unknown model_id: {mid}", file=sys.stderr)
                return 2
            models.append(m)

    if args.tests:
        raw_ids: list[str] = []
        for chunk in args.tests:
            raw_ids.extend([x.strip() for x in chunk.split(",") if x.strip()])
        test_ids = raw_ids
    else:
        decisions = match_tests(entries, models, env)
        test_ids = [tid for tid, dec in decisions.items() if dec.auto_selected]
        if not test_ids:
            test_ids = [e.id for e in entries if e.execution_tier == "PYTEST_PORTABLE"]

    executor = BenchmarkExecutor(repo_root=repo_root, storage=RunStorage())
    try:
        run_id = executor.start_run(
            models=models,
            test_ids=test_ids,
            mode=args.mode,
            device=args.device,
            timeout_sec=args.timeout,
            env=env,
            auto_upload=args.auto_upload,
        )
    except Exception as exc:
        print(f"Error starting run: {exc}", file=sys.stderr)
        return 2

    while True:
        state = executor.get_run_state(run_id)
        if state is not None and state.status in ("completed", "cancelled", "failed"):
            break
        time.sleep(0.2)

    assert state is not None
    if args.json:
        print(export_json(state))
    else:
        s = state.summary
        print(
            f"Run {state.run_id}: {state.status} | "
            f"PASSED={s.get('execution_passed', 0)}/{s.get('total_tests', 0)} | "
            f"POSITIVE={s.get('scientific_positive', 0)} | "
            f"NEGATIVE={s.get('scientific_negative', 0)} | "
            f"STUB={s.get('scientific_stub_excluded', 0)}"
        )
        print(f"Manifest SHA-256: {state.manifest_sha256}")
    return 0 if state.status == "completed" else 1


def _cmd_report(args: argparse.Namespace) -> int:
    storage = RunStorage()
    if args.run_id == "latest":
        runs = storage.list_runs()
        if not runs:
            print("No benchmark runs found.", file=sys.stderr)
            return 1
        run = runs[0]
    else:
        run = storage.load_run(args.run_id)
    if run is None:
        print(f"Run not found: {args.run_id}", file=sys.stderr)
        return 1
    if args.out_dir:
        bundle = write_export_bundle(run, Path(args.out_dir), lang=args.lang)
        print(json.dumps(bundle, indent=2))
        return 0
    if args.fmt == "json":
        print(export_json(run))
    elif args.fmt == "html":
        print(export_html(run, lang=args.lang))
    elif args.fmt == "all":
        print(
            json.dumps(
                {
                    "run_id": run.run_id,
                    "lang": args.lang,
                    "json": json.loads(export_json(run)),
                    "md": export_markdown(run, lang=args.lang),
                    "html": export_html(run, lang=args.lang),
                },
                ensure_ascii=False,
                indent=2,
            )
        )
    else:
        print(export_markdown(run, lang=args.lang))
    return 0


def _cmd_upload(args: argparse.Namespace) -> int:
    storage = RunStorage()
    if args.run_id == "latest":
        runs = storage.list_runs()
        if not runs:
            print("No benchmark runs found.", file=sys.stderr)
            return 1
        run = runs[0]
    else:
        run = storage.load_run(args.run_id)
    if run is None:
        print(f"Run not found: {args.run_id}", file=sys.stderr)
        return 1
    try:
        res = upload_run_to_github(run, branch=args.branch, dry_run=args.dry_run)
    except PermissionError as exc:
        print(f"FORBIDDEN: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:
        print(f"Upload failed: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="cge-bench", description="Standalone CGE-Studio LLM benchmark & comparison app")
    sub = parser.add_subparsers(dest="command", required=True)

    p_serve = sub.add_parser("serve", help="Start local web UI server (default host: 127.0.0.1)")
    p_serve.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    p_serve.add_argument("--port", type=int, default=8765, help="Bind port (default: 8765)")
    p_serve.add_argument("--no-browser", action="store_true", help="Do not open a browser tab")
    p_serve.set_defaults(func=_cmd_serve)

    p_doc = sub.add_parser("doctor", help="Inspect hardware, repo, Python/torch, and GitHub owner status")
    p_doc.add_argument("--json", action="store_true", help="Output JSON")
    p_doc.set_defaults(func=_cmd_doctor)

    p_models = sub.add_parser("models", help="Manage local, HF Hub, and API language models")
    p_models.add_argument("--json", action="store_true", help="Output JSON (when listing)")
    m_sub = p_models.add_subparsers(dest="models_action", required=False)
    p_ml = m_sub.add_parser("list", help="List registered models")
    p_ml.add_argument("--json", action="store_true")
    p_mp = m_sub.add_parser("presets", help="List curated CPU-friendly presets")
    p_mp.add_argument("--json", action="store_true")
    p_mrl = m_sub.add_parser("register-local", help="Register a local HF dir, .pt, or .gguf")
    p_mrl.add_argument("path")
    p_mrl.add_argument("--name", default=None)
    p_mra = m_sub.add_parser("register-api", help="Register an OpenAI/Ollama black-box endpoint")
    p_mra.add_argument("base_url")
    p_mra.add_argument("model_name")
    p_mra.add_argument("--api-key", default=None)
    p_mdl = m_sub.add_parser("download", help="Download a HuggingFace model repo")
    p_mdl.add_argument("repo_id")
    p_mdel = m_sub.add_parser("delete", help="Remove a registered model")
    p_mdel.add_argument("model_id")
    p_mdel.add_argument("--remove-files", action="store_true")
    p_models.set_defaults(func=_cmd_models, models_action="list")

    p_cat = sub.add_parser("catalog", help="List the 192-entry CGE-Studio test catalog")
    p_cat.add_argument("--model", default=None, help="Comma-separated model IDs to match")
    p_cat.add_argument("--json", action="store_true")
    p_cat.set_defaults(func=_cmd_catalog)

    p_run = sub.add_parser("run", help="Run matched benchmarks in headless CLI mode")
    p_run.add_argument("--models", default=None, help="Comma-separated model IDs")
    p_run.add_argument("--tests", "--test", dest="tests", action="append", default=None, help="Test ID(s), comma-separated or repeatable")
    p_run.add_argument("--mode", choices=("fast", "standard"), default="fast")
    p_run.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p_run.add_argument("--timeout", type=int, default=120)
    p_run.add_argument("--auto-upload", action="store_true")
    p_run.add_argument("--json", action="store_true")
    p_run.set_defaults(func=_cmd_run)

    p_rep = sub.add_parser("report", help="Export analysis report (JSON, Markdown, HTML)")
    p_rep.add_argument("run_id")
    p_rep.add_argument("--lang", choices=("uk", "en"), default="uk")
    p_rep.add_argument("--fmt", choices=("json", "md", "html", "all"), default="md")
    p_rep.add_argument("--out-dir", "--out", "-o", dest="out_dir", default=None)
    p_rep.set_defaults(func=_cmd_report)

    p_up = sub.add_parser("upload", help="Upload results to GitHub benchmark-results (owner tspitbull1 only)")
    p_up.add_argument("run_id")
    p_up.add_argument("--branch", default=DEFAULT_RESULTS_BRANCH)
    p_up.add_argument("--dry-run", action="store_true")
    p_up.set_defaults(func=_cmd_upload)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
