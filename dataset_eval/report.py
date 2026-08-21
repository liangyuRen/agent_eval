"""Aggregate all check outputs into a gate-styled report (SOW Phase-3 deliverable).

Gates follow the SOW / TASK quantitative targets:
  L1 format pass rate >= 99%
  CSR mean reported per branch (no hard gate; drives review queue)
  step efficiency ratio <= 1.5
  redundancy ratio < 30%
Trajectories violating any gate land in the review queue -- the entry point for
the LLM-judge / human calibration stage (AgentRewardBench methodology).
"""

from __future__ import annotations

import json
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path


def build_report(dataset: str, trajectories_meta: dict, fmt_results, csr_results,
                 redundancy_results, efficiency_summary, stability, critical,
                 judge_results=None) -> dict:
    n = len(csr_results)
    fmt_by_task = {r["task_id"]: r for r in fmt_results}
    red_by_task = {r["task_id"]: r for r in redundancy_results}
    eff_by_task = {r["task_id"]: r for r in (efficiency_summary.get("_per_task") or [])}

    l1_pass = sum(1 for r in fmt_results if not r["violations"])
    csr_vals = [r["csr"] for r in csr_results]
    red_vals = [r["redundant_ratio"] for r in redundancy_results]

    review_queue = []
    for r in csr_results:
        tid = r["task_id"]
        reasons = []
        if r["csr"] < 1.0:
            reasons.append(f"csr={r['csr']} ({len(r['failed_constraints'])} failed constraints)")
        if fmt_by_task.get(tid, {}).get("violations"):
            reasons.append("L1 format violations")
        rr = red_by_task.get(tid, {})
        if rr.get("low_efficiency"):
            reasons.append(f"redundancy={rr['redundant_ratio']}")
        er = eff_by_task.get(tid)
        if er and er.get("over_1_5"):
            reasons.append(f"step_ratio={er['step_ratio']} > 1.5")
        if reasons:
            review_queue.append({"task_id": tid, "branch": r["branch"], "reasons": reasons})

    per_branch_csr = defaultdict(list)
    for r in csr_results:
        per_branch_csr[r["branch"]].append(r["csr"])

    report = {
        "dataset": dataset,
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "n_trajectories": n,
        "gates": {
            "l1_format_pass_rate": {"value": round(l1_pass / n, 4) if n else None, "target": ">= 0.99"},
            "csr_mean": {"value": round(sum(csr_vals) / n, 4) if n else None, "target": "report only"},
            "step_ratio_mean": {"value": efficiency_summary.get("mean_step_ratio"), "target": "<= 1.5"},
            "redundancy_mean": {"value": round(sum(red_vals) / n, 4) if n else None, "target": "< 0.30"},
        },
        "l1_format": {
            "pass_count": l1_pass,
            "violations_by_rule": dict(sorted(
                (rule, sum(1 for r in fmt_results for v in r["violations"] if v["rule"] == rule))
                for rule in {v["rule"] for r in fmt_results for v in r["violations"]})),
            "worst_offenders": sorted(fmt_results, key=lambda r: -len(r["violations"]))[:5],
        },
        "csr": {
            "mean": round(sum(csr_vals) / n, 4) if n else None,
            "per_branch_mean": {str(b): round(sum(v) / len(v), 4) for b, v in sorted(per_branch_csr.items(), key=lambda kv: str(kv[0]))},
            "fully_satisfied": sum(1 for v in csr_vals if v >= 1.0),
            "all_failed_constraints": [
                {"task_id": r["task_id"], "branch": r["branch"], "constraints": r["failed_constraints"]}
                for r in csr_results if r["failed_constraints"]
            ][:50],
        },
        "efficiency": {k: v for k, v in efficiency_summary.items() if k != "_per_task"},
        "redundancy": {
            "mean_ratio": round(sum(red_vals) / n, 4) if n else None,
            "low_efficiency_count": sum(1 for r in redundancy_results if r["low_efficiency"]),
            "total_no_op_steps": sum(len(r["no_op_steps"]) for r in redundancy_results),
            "total_cycle_steps": sum(len(r["cycle_steps"]) for r in redundancy_results),
        },
        "stability": stability,
        "critical_steps": critical,
        "review_queue": review_queue,
        "review_queue_size": len(review_queue),
    }
    if judge_results:
        report["llm_judge"] = judge_results
    return report


def write_report(report: dict, out_dir: Path) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    js = out_dir / "report.json"
    js.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    g = report["gates"]
    md = [
        f"# Trajectory Dataset Quality Report",
        f"",
        f"- dataset: `{report['dataset']}`",
        f"- trajectories: **{report['n_trajectories']}**",
        f"- generated: {report['generated_at']}",
        f"",
        f"## Gates (SOW Phase-3 targets)",
        f"",
        f"| Gate | Value | Target | Verdict |",
        f"|---|---|---|---|",
    ]
    verdicts = {
        "l1_format_pass_rate": lambda v: v is not None and v >= 0.99,
        "csr_mean": lambda v: None,
        "step_ratio_mean": lambda v: v is not None and v <= 1.5,
        "redundancy_mean": lambda v: v is not None and v < 0.30,
    }
    for name, spec in g.items():
        ok = verdicts[name](spec["value"])
        verdict = "n/a" if ok is None else ("PASS" if ok else "FAIL")
        md.append(f"| {name} | {spec['value']} | {spec['target']} | {verdict} |")
    md += [
        f"",
        f"## Per-branch CSR (constraint satisfaction rate)",
        f"",
        f"| branch | mean CSR |",
        f"|---|---|",
    ]
    for b, v in report["csr"]["per_branch_mean"].items():
        md.append(f"| {b} | {v} |")
    md += [
        f"",
        f"## Per-branch path stability (1 - mean NED to medoid)",
        f"",
        f"| branch | n | stability | medoid |",
        f"|---|---|---|---|",
    ]
    for b, s in report["stability"]["per_branch"].items():
        md.append(f"| {b} | {s['n']} | {s['stability']} | {s['medoid_task_id']} |")
    md += [
        f"",
        f"## Critical steps (must-pass transitions, >=95% of successful trajectories)",
        f"",
    ]
    for b, c in report["critical_steps"].items():
        md.append(f"### {b} ({c['n_success']} success)")
        for e in c["must_pass_transitions"]:
            md.append(f"- `{e['from']}` -> `{e['to']}` ({e['occurrence']})")
        for s in c["irreversible_steps"][:5]:
            md.append(f"- irreversible: `{s['action_desc']}` creates {s['entity']} ({s['occurrence']})")
        md.append("")
    md += [
        f"## Review queue: {report['review_queue_size']} trajectories",
        f"",
    ]
    for item in report["review_queue"][:20]:
        md.append(f"- `{item['task_id']}` [{item['branch']}]: {'; '.join(item['reasons'])}")
    if len(report["review_queue"]) > 20:
        md.append(f"- ... and {len(report['review_queue']) - 20} more (see report.json)")

    mp = out_dir / "report.md"
    mp.write_text("\n".join(md), encoding="utf-8")
    return js, mp
