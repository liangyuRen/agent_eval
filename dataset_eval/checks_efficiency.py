"""Dimension 2: step/path efficiency (WebGraphEval [arXiv:2510.19205]).

WebGraphEval builds a navigation graph from many agent trajectories and scores
each trajectory against the shortest viable path on that consensus graph. We do
the same in two tiers:

  route level  -- directed consensus graph over observed (app, path) transitions;
                 efficiency = BFS shortest transitions / actual transitions.
  step level   -- form-filling steps do not change the route, so a pure graph
                 oracle underestimates. Empirical oracle instead: minimum total
                 steps among successful trajectories of the same branch
                 (SOW threshold: actual / oracle <= 1.5).
"""

from __future__ import annotations

from collections import defaultdict, deque

from .loader import Trajectory


def build_consensus_graph(trajectories: list[Trajectory]) -> dict[str, set[str]]:
    graph: dict[str, set[str]] = defaultdict(set)
    for t in trajectories:
        seq = t.route_sequence()
        for a, b in zip(seq, seq[1:]):
            if a != b:
                graph[a].add(b)
    return graph


def bfs_shortest(graph: dict[str, set[str]], start: str, goal: str) -> int | None:
    if start == goal:
        return 0
    dist = {start: 0}
    q = deque([start])
    while q:
        cur = q.popleft()
        for nxt in graph.get(cur, ()):
            if nxt == goal:
                return dist[cur] + 1
            if nxt not in dist:
                dist[nxt] = dist[cur] + 1
                q.append(nxt)
    return None


def transitions(seq: list[str]) -> list[str]:
    out = []
    for a, b in zip(seq, seq[1:]):
        if a != b:
            out.append(b)
    return out


def check_efficiency(trajectories: list[Trajectory], graph: dict[str, set[str]]) -> list[dict]:
    # empirical step oracle per branch (successful trajectories only)
    oracle_steps: dict[str | None, int] = {}
    for t in trajectories:
        if t.final_state.get("success"):
            b = t.branch
            oracle_steps[b] = min(oracle_steps.get(b, 10**9), len(t.steps))

    results = []
    for t in trajectories:
        seq = t.route_sequence()
        start, goal = seq[0], seq[-1]
        shortest = bfs_shortest(graph, start, goal)
        actual_trans = max(len(transitions(seq)), 1)
        route_eff = (shortest / actual_trans) if shortest is not None else None

        oracle = oracle_steps.get(t.branch)
        step_ratio = (len(t.steps) / oracle) if oracle else None

        results.append({
            "task_id": t.task_id,
            "branch": t.branch,
            "steps": len(t.steps),
            "route_transitions": actual_trans,
            "shortest_route_transitions": shortest,
            "route_efficiency": round(route_eff, 4) if route_eff is not None else None,
            "step_oracle": oracle,
            "step_ratio": round(step_ratio, 4) if step_ratio is not None else None,
            "over_1_5": bool(step_ratio and step_ratio > 1.5),
        })
    return results


def summarize_efficiency(results: list[dict]) -> dict:
    ratios = [r["step_ratio"] for r in results if r["step_ratio"] is not None]
    route_effs = [r["route_efficiency"] for r in results if r["route_efficiency"] is not None]
    per_branch: dict[str, dict] = defaultdict(lambda: {"n": 0, "ratio_sum": 0.0})
    for r in results:
        if r["step_ratio"] is not None:
            per_branch[r["branch"]]["n"] += 1
            per_branch[r["branch"]]["ratio_sum"] += r["step_ratio"]
    return {
        "mean_step_ratio": round(sum(ratios) / len(ratios), 4) if ratios else None,
        "mean_route_efficiency": round(sum(route_effs) / len(route_effs), 4) if route_effs else None,
        "n_over_1_5": sum(1 for r in ratios if r > 1.5),
        "over_1_5_task_ids": [r["task_id"] for r in results if r["over_1_5"]],
        "per_branch_mean_ratio": {
            b: round(v["ratio_sum"] / v["n"], 4) for b, v in sorted(per_branch.items(), key=lambda kv: str(kv[0]))
        },
    }
