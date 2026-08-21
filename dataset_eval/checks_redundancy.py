"""Dimension 3: action redundancy as a zero-cost information-gain proxy for IPR.

IPR / process reward models [arXiv:2406.11176] score every step 0-1 to find
no-gain steps. Offline proxy (SOW: "无信息增益的重复操作占比"):

  no-op step   -- screenshot sha256 identical to previous step AND app state
                  deep-equal AND the action is not terminal.
  cycle step   -- immediate route backtrack A->B->A (WebGraphEval redundant
                  cycle detection). Desktop round-trips are exempt: launching
                  from / returning home is legitimate navigation.

Gate: redundant ratio >= 30% flags the trajectory as low-efficiency (SOW L3).
"""

from __future__ import annotations

import json
from pathlib import Path

from .loader import Trajectory

DESKTOP = "__desktop__"


def _state_key(s) -> str | None:
    if s is None:
        return None
    return json.dumps(s, sort_keys=True, ensure_ascii=False, default=str)


def check_redundancy(traj: Trajectory) -> dict:
    n = len(traj.steps)
    no_op_steps: list[int] = []
    cycle_steps: list[int] = []

    prev_hash = None
    prev_state = None
    route_seq = traj.route_sequence()

    for i, s in enumerate(traj.steps):
        fname = Path(s.screenshot_path).name
        h = traj.screenshot_hashes.get(f"screenshots/{fname}") if traj.screenshot_hashes else None
        sk = _state_key(s.state_observation)
        is_finish = any(a.get("action_type") == "finish" for a in s.action)

        if i > 0 and not is_finish and h is not None and h == prev_hash and sk is not None and sk == prev_state:
            no_op_steps.append(s.idx)
        if h is not None:
            prev_hash = h
        if sk is not None:
            prev_state = sk

        if i >= 2 and route_seq[i] == route_seq[i - 2] and route_seq[i] != route_seq[i - 1] \
                and DESKTOP not in (route_seq[i], route_seq[i - 2]):
            cycle_steps.append(s.idx)

    redundant = len(set(no_op_steps) | set(cycle_steps))
    ratio = redundant / n if n else 0.0
    return {
        "task_id": traj.task_id,
        "branch": traj.branch,
        "steps": n,
        "no_op_steps": no_op_steps,
        "cycle_steps": cycle_steps,
        "redundant_ratio": round(ratio, 4),
        "low_efficiency": ratio >= 0.30,
    }
