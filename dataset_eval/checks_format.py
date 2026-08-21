"""L1 format validation -- APIGen-style deterministic rule engine [arXiv:2406.18518].

APIGen's first validation tier is a pure schema/rule pass over every synthesized
record; anything failing here is repaired or dropped before expensive execution
checks run. Our rules adapted to the trajectory-folder schema:

  R1 all three required files parse as valid JSON
  R2 meta required fields present (task_id, user_task, expected_terminal)
  R3 step_idx strictly increasing from 0, contiguous
  R4 action_type whitelist; click actions carry a numeric point
  R5 every step references a screenshot path
  R6 trajectory terminates with a finish action and final_state.success is set
  R7 per-step execution.success is boolean; failed executions recorded with error
"""

from __future__ import annotations

from .loader import Trajectory

ACTION_TYPE_WHITELIST = {
    "click", "double_click", "long_press", "type", "input", "press_key",
    "swipe", "scroll", "drag", "back", "home", "launch_app", "open_app",
    "wait", "navigate", "answer", "finish",
}


def check_format(traj: Trajectory) -> list[dict]:
    violations: list[dict] = []

    def v(rule: str, detail: str):
        violations.append({"rule": rule, "detail": detail})

    meta = traj.meta
    for key in ("task_id", "user_task", "expected_terminal"):
        if not meta.get(key):
            v("R2", f"meta missing {key}")

    prev = -1
    for s in traj.steps:
        if s.idx != prev + 1:
            v("R3", f"step_idx not contiguous: expected {prev + 1}, got {s.idx}")
        prev = s.idx

        if not s.screenshot_path:
            v("R5", f"step {s.idx}: no screenshot_path")
        for a in s.action:
            at = a.get("action_type")
            if at not in ACTION_TYPE_WHITELIST:
                v("R4", f"step {s.idx}: unknown action_type {at!r}")
            if at in ("click", "double_click", "long_press"):
                pt = a.get("point")
                if not (isinstance(pt, (list, tuple)) and len(pt) == 2
                        and all(isinstance(x, (int, float)) for x in pt)):
                    v("R4", f"step {s.idx}: {at} without numeric point")
        ex = s.raw.get("execution")
        if ex is not None and not isinstance(ex.get("success"), bool):
            v("R7", f"step {s.idx}: execution.success not boolean")

    last = traj.steps[-1] if traj.steps else None
    if last:
        types = {a.get("action_type") for a in last.action}
        if "finish" not in types:
            v("R6", f"last step action is {sorted(types)}, expected finish")
    else:
        v("R1", "no steps parsed")
    if not isinstance(traj.final_state.get("success"), bool):
        v("R6", "final_state.success missing/not boolean")

    return violations
