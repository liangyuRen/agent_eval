"""Dimension 5: critical step identification (WebCanvas key nodes [arXiv:2406.02616]).

WebCanvas evaluates "did the trajectory pass through all required intermediate
states" instead of matching an exact path. Two signals, both offline:

  must-pass transitions  -- route edges present in >=95% of successful
                            trajectories within a branch (WebCanvas key nodes).
  irreversible steps     -- actions whose state diff creates a persistent
                            entity (passenger added, order created); failing
                            these makes the task unrecoverable ("一步错全局败",
                            AgentPRM critical decision points as a proxy).
"""

from __future__ import annotations

from collections import defaultdict

from .loader import Trajectory


def _route_edges(t: Trajectory) -> set[tuple[str, str]]:
    seq = t.route_sequence()
    return {(a, b) for a, b in zip(seq, seq[1:]) if a != b}


def _persistent_creations(prev_state: dict | None, cur_state: dict | None) -> list[str]:
    """Persistent-entity keys that appear between two consecutive observations."""
    if not isinstance(prev_state, dict) or not isinstance(cur_state, dict):
        return []
    created = []
    for key in ("passengers", "orders"):
        before = {json_id(x) for x in (prev_state.get(key) or [])}
        after = {json_id(x) for x in (cur_state.get(key) or [])}
        for x in after - before:
            created.append(f"{key[:-1]}:{x}")
    return created


def json_id(x: dict) -> str:
    return x.get("id") or x.get("name") or str(x)


def check_critical(trajectories: list[Trajectory]) -> dict:
    by_branch: dict[str | None, list[Trajectory]] = defaultdict(list)
    for t in trajectories:
        by_branch[t.branch].append(t)

    out: dict[str, dict] = {}
    for branch, group in sorted(by_branch.items(), key=lambda kv: str(kv[0])):
        ok = [t for t in group if t.final_state.get("success")]
        n_ok = max(len(ok), 1)
        edge_count: dict[tuple[str, str], int] = defaultdict(int)
        for t in ok:
            for e in _route_edges(t):
                edge_count[e] += 1
        must_pass = [
            {"from": a, "to": b, "occurrence": round(c / n_ok, 4)}
            for (a, b), c in sorted(edge_count.items()) if c / n_ok >= 0.95
        ]

        # irreversible steps: aggregate (action_desc, created-entity-type) events
        irreversible: dict[str, dict] = {}
        for t in ok:
            prev = None
            for s in t.steps:
                created = _persistent_creations(prev, s.state_observation)
                if created:
                    key = (s.action_desc, created[0].split(":")[0])
                    ent = irreversible.setdefault(key, {"count": 0, "examples": []})
                    ent["count"] += 1
                    if len(ent["examples"]) < 2:
                        ent["examples"].append({"task_id": t.task_id, "step": s.idx, "created": created})
                prev = s.state_observation
        irreversible_out = [
            {"action_desc": k[0], "entity": k[1], "occurrence": round(v["count"] / n_ok, 4), "examples": v["examples"]}
            for k, v in sorted(irreversible.items(), key=lambda kv: -kv[1]["count"])
        ][:20]

        out[str(branch)] = {
            "n_success": len(ok),
            "must_pass_transitions": must_pass,
            "irreversible_steps": irreversible_out,
        }
    return out
