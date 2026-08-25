"""Dimension 1: task completion as Constraint Satisfaction Rate (CSR).

Industry practice: instead of binary success/failure, decompose the task into
atomic constraints and score achieved/total. AndroidWorld [arXiv:2405.14573]
uses programmatic final-state verifiers per task; the SOW (L3) adopts CSR =
achieved constraints / total constraints. Constraints that cannot be verified
offline (e.g. "earliest train" needs the full timetable) are marked *skipped*
and excluded from the denominator -- same convention as AndroidWorld verifiers
that only check what is programmatically accessible.

Also runs the "L2-lite" static replay proxy from the SOW feasibility downgrade
(README 方案B): cross-check final_state.json against the last recorded
state_observation, substituting for a true sandbox replay.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, asdict
from datetime import datetime, timedelta

from .loader import Trajectory

SEAT_ALIASES = {"商务座": "商务", "一等座": "一等", "二等座": "二等", "商务": "商务", "一等": "一等", "二等": "二等"}


@dataclass
class Constraint:
    desc: str
    status: str  # pass | fail | skipped
    detail: str = ""


def _norm_seat(s: str | None) -> str | None:
    if not s:
        return None
    s = s.strip().rstrip("座")
    return {"硬座": "硬座", "软座": "软座"}.get(s, s)


def _extract(instruction: str) -> dict:
    e: dict = {}
    m = re.search(r"姓名([一-龥]{2,4})", instruction)
    if m:
        e["name"] = m.group(1)
    m = re.search(r"身份证号(\d{17}[\dXx])", instruction)
    if m:
        e["idNo"] = m.group(1)
    m = re.search(r"手机号(\d{11})", instruction)
    if m:
        e["phone"] = m.group(1)
    m = re.search(r"从([一-龥]{2,4}?)到([一-龥]{2,4}?)[的列火车]", instruction)
    if m:
        e["from"], e["to"] = m.group(1), m.group(2)
    m = re.search(r"(\d{1,2})点(\d{1,2})分", instruction) or re.search(r"(\d{1,2}):(\d{2})", instruction)
    if m:
        e["time"] = f"{int(m.group(1)):02d}:{int(m.group(2)):02d}"
    m = re.search(r"明天|今天|后天|后天出发", instruction)
    if m:
        e["date_offset"] = {"今天": 0, "明天": 1, "后天": 2}[m.group(0)]
    m = re.search(r"(\d{1,2})月(\d{1,2})日", instruction)
    if m:
        e["date_md"] = (int(m.group(1)), int(m.group(2)))
    # seat preference: "优先商务座，没有就选一等座" chain, or bare "选择二等座..."
    chain = re.findall(r"(商务座|一等座|二等座|无座)", instruction)
    if chain:
        e["seat_chain"] = [_norm_seat(c) for c in chain]
    return e


def _first_step_date(traj: Trajectory) -> datetime | None:
    ts = traj.steps[0].raw.get("timestamp") if traj.steps else None
    if not ts:
        return None
    try:
        return datetime.fromisoformat(ts.replace("Z", "+00:00"))
    except ValueError:
        return None


def check_csr(traj: Trajectory) -> dict:
    cs: list[Constraint] = []

    def add(desc: str, ok: bool | None, detail: str = ""):
        if ok is None:
            cs.append(Constraint(desc, "skipped", detail or "not verifiable offline"))
        else:
            cs.append(Constraint(desc, "pass" if ok else "fail", detail))

    e = _extract(traj.instruction)
    fs = traj.final_state
    last_state = traj.steps[-1].state_observation if traj.steps else None
    last_route = traj.steps[-1].route if traj.steps else None

    # --- terminal invariants (AndroidWorld-style programmatic checks) ---
    add("final_state.success == true", fs.get("success") is True)
    add("terminal == expected_terminal", fs.get("terminal") == traj.meta.get("expected_terminal"),
        f"{fs.get('terminal')} vs {traj.meta.get('expected_terminal')}")

    order = fs.get("order") or {}
    add("order exists and status completed",
        bool(order) and order.get("status") == "completed", f"status={order.get('status')}")
    selected = fs.get("selectedTrain") or {}
    add("order.trainNo == selectedTrain.trainNo",
        bool(order.get("trainNo")) and order.get("trainNo") == selected.get("trainNo"),
        f"{order.get('trainNo')} vs {selected.get('trainNo')}")
    tickets = order.get("tickets") or []
    add("order ticket issued for the new passenger",
        any(t.get("passengerName") == e.get("name") for t in tickets) if e.get("name") else None,
        f"tickets={[t.get('passengerName') for t in tickets]}")

    # --- entity constraints from the instruction ---
    if e.get("name"):
        add("new passenger name matches final_state.passenger",
            (fs.get("passenger") or {}).get("name") == e["name"])
    if e.get("idNo"):
        add("new passenger idNo matches",
            (fs.get("passenger") or {}).get("idNo") == e["idNo"])
    if e.get("phone"):
        add("new passenger phone matches",
            (fs.get("passenger") or {}).get("phone") == e["phone"])
    if e.get("from"):
        q_from = (fs.get("query") or {}).get("from") or ""
        add("query.from matches instruction", e["from"] in q_from or q_from in e["from"], f"{q_from} vs {e['from']}")
    if e.get("to"):
        q_to = (fs.get("query") or {}).get("to") or ""
        add("query.to matches instruction", e["to"] in q_to or q_to in e["to"], f"{q_to} vs {e['to']}")

    d0 = _first_step_date(traj)
    want_date: str | None = None
    if e.get("date_offset") is not None and d0:
        want_date = (d0 + timedelta(days=e["date_offset"])).strftime("%Y-%m-%d")
    elif e.get("date_md") and d0:
        m_, d_ = e["date_md"]
        want_date = f"{d0.year}-{m_:02d}-{d_:02d}"
    if want_date:
        add("query.date matches instruction date",
            (fs.get("query") or {}).get("date") == want_date, f"{(fs.get('query') or {}).get('date')} vs {want_date}")

    if e.get("time"):
        add("selected train departs at instructed time",
            selected.get("departTime") == e["time"], f"{selected.get('departTime')} vs {e['time']}")

    if e.get("seat_chain"):
        chosen = _norm_seat(selected.get("seatType"))
        if chosen in e["seat_chain"]:
            add("selected seat is one of the instructed seats", True, f"seatType={chosen}")
            lpt = (last_state or {}).get("lastPickedTrain") or {}
            seats = {s.get("type"): s.get("count") for s in (lpt.get("seats") or [])}
            pos = e["seat_chain"].index(chosen)
            if pos > 0:
                # every skipped tier must have been unavailable
                skipped = e["seat_chain"][:pos]
                bad_tier = next((s for s in skipped if seats.get(s, -1) != 0), None)
                add(f"fallback justified: {skipped} all sold out", bad_tier is None,
                    f"counts={{{', '.join(f'{s}:{seats.get(s)}' for s in skipped)}}}")
            if seats:
                add(f"chosen seat {chosen} actually available", seats.get(chosen, 0) > 0,
                    f"count={seats.get(chosen)}")
        else:
            add("selected seat is one of the instructed seats", False,
                f"seatType={chosen}, chain={e['seat_chain']}")

    # --- L2-lite static replay proxy: final_state vs last recorded state ---
    if last_state:
        passengers = last_state.get("passengers") or []
        if e.get("idNo"):
            in_list = any(p.get("idNo") == e["idNo"] for p in passengers)
            add("new passenger persisted in final app state", in_list,
                f"{len(passengers)} passengers in last state_observation")
        fs_order = order.get("id")
        in_orders = any(o.get("id") == fs_order for o in (last_state.get("orders") or [])) if fs_order else None
        add("final order present in final app state", in_orders)
    if last_route and fs.get("route"):
        add("final_state.route == last step route",
            last_route.get("path") == fs["route"].get("path"),
            f"{last_route.get('path')} vs {fs['route'].get('path')}")

    passed = sum(1 for c in cs if c.status == "pass")
    failed = sum(1 for c in cs if c.status == "fail")
    skipped = sum(1 for c in cs if c.status == "skipped")
    csr = passed / (passed + failed) if (passed + failed) else 1.0
    return {
        "task_id": traj.task_id,
        "branch": traj.branch,
        "csr": round(csr, 4),
        "passed": passed, "failed": failed, "skipped": skipped,
        "constraints": [asdict(c) for c in cs],
        "failed_constraints": [asdict(c) for c in cs if c.status == "fail"],
    }
