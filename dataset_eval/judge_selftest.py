"""Judge self-validation: test the judge itself before trusting its verdicts.

A judge is just another classifier -- validate it with known-answer tests
(mutation testing / fault injection), the standard practice behind
AgentRewardBench [arXiv:2504.08942] calibration and the SOW gate (Kappa > 0.8).

Protocol:
  G1 golden TPR      -- unmutated trajectories the judge already scored 1.0
                        (two independent verdicts agree: colleague audit +
                        dataset_eval CSR) must ALL still pass. TPR < 100% =
                        judge regression.
  M* fault injection -- apply one controlled mutation per class; the judge
                        must flag each mutated trajectory (>=1 failed
                        constraint). Detection rate per class = judge recall
                        for that fault type; misses are blind spots.
  P1 path equivalence-- shuffle step order (route/actions), keep final state;
                        CSR must be unchanged (judge must not overfit the
                        reference path). Measures false-kill rate.

Run:
    python -m dataset_eval.judge_selftest --hf MKHhhd/... --proxy http://127.0.0.1:7897
"""

from __future__ import annotations

import argparse
import copy
import json
import random
import sys
from datetime import timedelta
from pathlib import Path

from .checks_csr import check_csr
from .hfzip import HfZipReader
from .loader import LocalSource, Trajectory, ZipSource, load_trajectories

# ── fault classes: each mutates a deep copy of the trajectory ──────────────

def m_wrong_seat(t: Trajectory) -> None:
    seat = t.final_state["selectedTrain"].get("seatType")
    flip = {"一等": "二等", "二等": "一等", "商务": "一等"}
    t.final_state["selectedTrain"]["seatType"] = flip.get(seat, "二等")
    for tk in t.final_state.get("order", {}).get("tickets", []):
        tk["seatType"] = t.final_state["selectedTrain"]["seatType"]


def m_wrong_passenger_in_order(t: Trajectory) -> None:
    for tk in t.final_state.get("order", {}).get("tickets", []):
        tk["passengerName"] = "张三丰"


def m_unpaid_order(t: Trajectory) -> None:
    t.final_state["order"]["status"] = "pending"


def m_passenger_not_persisted(t: Trajectory) -> None:
    # final_state passenger ok, but app state lost it (static replay proxy must catch)
    last = t.steps[-1].state_observation
    if last and last.get("passengers"):
        last["passengers"] = [p for p in last["passengers"]
                              if p.get("idNo") != t.final_state.get("passenger", {}).get("idNo")]


def m_date_shifted(t: Trajectory) -> None:
    q = t.final_state.get("query") or {}
    y, m, d = (int(x) for x in q["date"].split("-"))
    q["date"] = f"{y:04d}-{m:02d}-{d + 1:02d}"
    t.final_state["order"]["date"] = q["date"]


def m_terminal_mismatch(t: Trajectory) -> None:
    t.final_state["terminal"] = "railway_ticket_refund_success"


MUTATIONS = {
    "M1_wrong_seat": m_wrong_seat,
    "M2_wrong_order_passenger": m_wrong_passenger_in_order,
    "M3_unpaid_order": m_unpaid_order,
    "M4_passenger_lost": m_passenger_not_persisted,
    "M5_date_shifted": m_date_shifted,
    "M6_terminal_mismatch": m_terminal_mismatch,
}


def run_selftest(trajectories: list[Trajectory], per_class: int = 50, seed: int = 42) -> dict:
    rng = random.Random(seed)

    # G1 golden: baseline CSR must be 1.0 for all (already established on this dataset)
    golden = [t for t in trajectories if check_csr(t)["csr"] == 1.0]
    tpr = len(golden) / len(trajectories) if trajectories else 0.0

    # M*: mutation detection per class
    mutation_results = {}
    for name, mutate in MUTATIONS.items():
        detected, total, misses = 0, 0, []
        for t in rng.sample(golden, min(per_class, len(golden))):
            import dataclasses
            mutated = dataclasses.replace(
                t,
                final_state=copy.deepcopy(t.final_state),
                steps=[type(s)(**{**vars(s), "state_observation": copy.deepcopy(s.state_observation)}) for s in t.steps],
            )
            try:
                mutate(mutated)
            except (KeyError, TypeError):
                continue  # trajectory lacks the structure this mutation targets
            total += 1
            if check_csr(mutated)["failed_constraints"]:
                detected += 1
            else:
                misses.append(t.task_id)
        mutation_results[name] = {
            "n": total,
            "detected": detected,
            "detection_rate": round(detected / total, 4) if total else None,
            "missed_task_ids": misses[:5],
        }

    # P1 path equivalence: shuffle steps, CSR must stay 1.0 (no path overfit)
    false_kills = []
    for t in rng.sample(golden, min(per_class, len(golden))):
        shuffled = copy.deepcopy(t.steps)
        head, tail = shuffled[:1], shuffled[-1:]
        body = shuffled[1:-1]
        rng.shuffle(body)
        import dataclasses
        permuted = dataclasses.replace(t, steps=head + body + tail)
        if check_csr(permuted)["csr"] < 1.0:
            false_kills.append(t.task_id)

    return {
        "g1_golden_tpr": round(tpr, 4),
        "g1_golden_n": len(golden),
        "mutation_detection": mutation_results,
        "p1_path_equivalence_false_kills": false_kills,
        "p1_false_kill_rate": round(len(false_kills) / min(per_class, len(golden)), 4),
        "gates": {
            "golden_tpr_100pct": tpr == 1.0,
            "all_mutations_detected": all(
                r["detection_rate"] == 1.0 for r in mutation_results.values() if r["n"]),
            "zero_false_kills": not false_kills,
        },
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="judge_selftest")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--hf")
    src.add_argument("--local")
    ap.add_argument("--proxy")
    ap.add_argument("--per-class", type=int, default=50)
    ap.add_argument("--out", default="dataset_eval/reports/judge_selftest.json")
    args = ap.parse_args(argv)

    if args.hf:
        reader = HfZipReader(args.hf, proxy=args.proxy, cache_dir=Path(args.out).parent / ".cache")
        source = ZipSource(reader)
    else:
        source = LocalSource(Path(args.local))
    trajectories, _ = load_trajectories(source)

    result = run_selftest(trajectories, per_class=args.per_class)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")

    print(f"[G1] golden TPR: {result['g1_golden_tpr']} over {result['g1_golden_n']} trajectories")
    for name, r in result["mutation_detection"].items():
        print(f"[M*] {name}: {r['detected']}/{r['n']} detected"
              + (f"  MISSED: {r['missed_task_ids']}" if r['missed_task_ids'] else ""))
    print(f"[P1] path-equivalence false kills: {len(result['p1_path_equivalence_false_kills'])}"
          f" (rate {result['p1_false_kill_rate']})")
    verdict = all(result["gates"].values())
    print(f"[verdict] {'PASS' if verdict else 'FAIL'} {result['gates']}")
    return 0 if verdict else 1


if __name__ == "__main__":
    sys.exit(main())
