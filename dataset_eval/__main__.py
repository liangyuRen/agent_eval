"""CLI: offline five-dimension evaluation of agent trajectory datasets.

    python -m dataset_eval --hf MKHhhd/railway12306-add-passenger-search-book-pay-bulk600-v1
    python -m dataset_eval --hf MKHhhd/... --limit 50          # smoke test
    python -m dataset_eval --local /path/to/unpacked_root      # local layout
"""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

from .checks_critical import check_critical
from .checks_csr import check_csr
from .checks_efficiency import build_consensus_graph, check_efficiency, summarize_efficiency
from .checks_format import check_format
from .checks_redundancy import check_redundancy
from .checks_stability import check_stability
from .hfzip import HfZipReader
from .loader import LocalSource, ZipSource, load_trajectories
from .report import build_report, write_report


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="dataset_eval")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--hf", help="HF dataset repo id, e.g. MKHhhd/railway12306-...-v1")
    src.add_argument("--local", help="path to unpacked trajectory dataset root")
    ap.add_argument("--limit", type=int, help="evaluate only the first N trajectories")
    ap.add_argument("--sample", type=int, help="randomly sample N trajectories (seed 42)")
    ap.add_argument("--out", default="dataset_eval/reports", help="report output directory")
    ap.add_argument("--proxy", help="HTTPS proxy for HF access (default: env, then 127.0.0.1:7897 fallback)")
    ap.add_argument("--judge", action="store_true", help="run optional LLM-judge stage on the review queue")
    ap.add_argument("--judge-models", help="comma-separated judge model ids")
    ap.add_argument("--judge-limit", type=int, default=20, help="max review-queue items to judge")
    args = ap.parse_args(argv)

    if args.hf:
        reader = HfZipReader(args.hf, proxy=args.proxy, cache_dir=Path(args.out) / ".cache")
        source = ZipSource(reader)
        dataset_name = args.hf
    else:
        source = LocalSource(Path(args.local))
        dataset_name = args.local

    print(f"[*] indexing {dataset_name} ...", file=sys.stderr)
    all_dirs = source.trajectory_dirs()
    if not all_dirs:
        print("no trajectories found", file=sys.stderr)
        return 1
    dirs = all_dirs
    if args.sample:
        random.seed(42)
        dirs = random.sample(all_dirs, min(args.sample, len(all_dirs)))
    if args.limit:
        dirs = dirs[: args.limit]

    print(f"[*] fetching {len(dirs)}/{len(all_dirs)} trajectories ...", file=sys.stderr)
    trajectories, audit = load_trajectories(source, dir_names=dirs)
    print(f"[*] {len(trajectories)} trajectories"
          + (f" (audit: {audit.get('planned')} planned / {audit.get('valid')} valid, "
             f"human={audit.get('human_status')})" if audit else ""), file=sys.stderr)

    # ---- L1 format (APIGen rule engine) ----
    fmt_results = [{"task_id": t.task_id, "violations": check_format(t)} for t in trajectories]
    n_bad = sum(1 for r in fmt_results if r["violations"])
    print(f"[L1] format: {len(fmt_results) - n_bad}/{len(fmt_results)} clean", file=sys.stderr)

    # ---- Dim 1: CSR (AndroidWorld programmatic verifiers) ----
    csr_results = [check_csr(t) for t in trajectories]
    print(f"[D1] CSR mean: {sum(r['csr'] for r in csr_results) / len(csr_results):.3f}", file=sys.stderr)

    # ---- Dim 3: redundancy (IPR proxy) ----
    redundancy_results = [check_redundancy(t) for t in trajectories]
    mean_red = sum(r["redundant_ratio"] for r in redundancy_results) / len(redundancy_results)
    print(f"[D3] redundancy mean: {mean_red:.3f}", file=sys.stderr)

    # ---- Dim 2: efficiency (WebGraphEval consensus graph) ----
    graph = build_consensus_graph(trajectories)
    eff_results = check_efficiency(trajectories, graph)
    efficiency_summary = summarize_efficiency(eff_results)
    efficiency_summary["_per_task"] = eff_results
    print(f"[D2] step ratio mean: {efficiency_summary['mean_step_ratio']} "
          f"({efficiency_summary['n_over_1_5']} over 1.5)", file=sys.stderr)

    # ---- Dim 4: stability ----
    stability = check_stability(trajectories)
    print(f"[D4] branches: {len(stability['per_branch'])}, outliers: {len(stability['outliers'])}", file=sys.stderr)

    # ---- Dim 5: critical steps ----
    critical = check_critical(trajectories)
    print(f"[D5] critical-step profiles built for {len(critical)} branches", file=sys.stderr)

    # ---- optional LLM-judge stage on the review queue (anti-CoT-gaming protocol) ----
    judge_results = None
    if args.judge:
        from .judge import TrajectoryJudge
        judge = TrajectoryJudge(models=args.judge_models.split(",") if args.judge_models else None)
        by_id = {t.task_id: t for t in trajectories}
        flagged = {r["task_id"] for r in csr_results if r["failed_constraints"]}
        queue = [t for t in trajectories if t.task_id in flagged][: args.judge_limit]
        judge_results = [judge.judge(t) for t in queue]
        print(f"[JJ] judged {len(judge_results)} review-queue trajectories", file=sys.stderr)

    report = build_report(dataset_name, {}, fmt_results, csr_results,
                          redundancy_results, efficiency_summary, stability, critical,
                          judge_results=judge_results)

    js, md = write_report(report, Path(args.out))
    print(f"[+] report: {md}\n    full data: {js}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
