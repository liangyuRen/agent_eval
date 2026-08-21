"""Dimension 4: path stability (WebGraphEval multi-agent consensus / SOW 路径稳定性).

SOW definition: variance of paths across multiple executions of the same task.
This dataset already contains 75 parameter-varied executions per branch, so we
align route sequences with normalized Levenshtein distance (NED) against the
branch medoid -- zero-cost substitute for re-execution:

  stability(branch) = 1 - mean_NED     (1.0 = every trajectory identical route)
"""

from __future__ import annotations

from collections import defaultdict

from .loader import Trajectory


def levenshtein(a: list[str], b: list[str]) -> int:
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def ned(a: list[str], b: list[str]) -> float:
    if not a and not b:
        return 0.0
    return levenshtein(a, b) / max(len(a), len(b))


def check_stability(trajectories: list[Trajectory]) -> dict:
    by_branch: dict[str | None, list[Trajectory]] = defaultdict(list)
    for t in trajectories:
        by_branch[t.branch].append(t)

    branch_stats: dict[str, dict] = {}
    outliers: list[dict] = []
    for branch, group in sorted(by_branch.items(), key=lambda kv: str(kv[0])):
        if len(group) < 2:
            continue
        seqs = {t.task_id: t.route_sequence() for t in group}
        ids = list(seqs)
        # medoid = trajectory with minimum total NED to all others
        medoid, best = None, float("inf")
        for i in ids:
            total = sum(ned(seqs[i], seqs[j]) for j in ids if j != i)
            if total < best:
                best, medoid = total, i
        dists = {i: ned(seqs[medoid], seqs[i]) for i in ids}
        mean_ned = sum(dists.values()) / len(dists)
        threshold = mean_ned + 2 * (sum((d - mean_ned) ** 2 for d in dists.values()) / len(dists)) ** 0.5
        for i, d in dists.items():
            if d > max(threshold, 0.5):
                outliers.append({"task_id": i, "branch": branch, "ned_to_medoid": round(d, 4)})
        branch_stats[str(branch)] = {
            "n": len(group),
            "medoid_task_id": medoid,
            "mean_ned": round(mean_ned, 4),
            "stability": round(1 - mean_ned, 4),
        }
    return {"per_branch": branch_stats, "outliers": outliers}
