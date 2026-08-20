"""Consolidate successful trajectories from multiple runs into a unified dataset."""
import json
import os
import shutil
from pathlib import Path
from collections import defaultdict

RUNS_DIR = Path("runs")
OUT_DIR = Path("synthesis_output/railway12306/dataset")

# Which task -> best run mapping (manually curated from survey)
# Prefer versions with dataset_entry.json, most steps
BEST_VERSIONS = {
    "railway12306.CheckIdVerificationStatus": "20260715_103157",  # only version
    "railway12306.OpenAllApps":              "20260715_140642",   # has dataset_entry.json
    "railway12306.OpenServicePhone":         "20260715_140437",
    "railway12306.CheckStudentVerify":       "20260715_140642",
    "railway12306.FindTrainByDate":          "20260715_140642",
    "railway12306.OpenInvoice":              "20260715_140642",
    "railway12306.CheckDefaultPassengerName": "20260715_141817",
    "railway12306.CheckFontSize":            "20260715_144610",
    "railway12306.CheckVersion":             "20260715_144610",
    "railway12306.OpenAirRail":              "20260715_144610",
    "railway12306.OpenBusTicket":            "20260715_144610",
    "railway12306.OpenMyTickets":            "20260715_144610",
    "railway12306.OpenSpecialPassenger":     "20260715_144610",
    "railway12306.OpenStationBoard":         "20260715_144610",
    "railway12306.OpenTimetable":            "20260715_144610",
}


def main():
    if OUT_DIR.exists():
        shutil.rmtree(OUT_DIR)
    OUT_DIR.mkdir(parents=True)

    manifest_entries = []
    total_steps = 0

    for task_id, run_name in BEST_VERSIONS.items():
        dir_name = task_id.replace(".", "_")  # directories use underscores
        src = RUNS_DIR / run_name / "trajectory" / dir_name
        if not src.exists():
            print(f"  [MISSING] {task_id} — source {src} not found")
            continue

        dst = OUT_DIR / task_id.split(".")[-1]
        shutil.copytree(src, dst)

        # Read dataset_entry to extract metadata
        entry_path = dst / "dataset_entry.json"
        entry = {}
        if entry_path.exists():
            with open(entry_path, encoding="utf-8") as f:
                entry = json.load(f)
        else:
            # Fall back to trajectory.json
            traj_path = dst / "trajectory.json"
            if traj_path.exists():
                with open(traj_path, encoding="utf-8") as f:
                    traj_data = json.load(f)
                    if isinstance(traj_data, list):
                        entry = {"steps": traj_data}
                    elif isinstance(traj_data, dict):
                        entry = traj_data

        steps = entry.get("steps", []) if isinstance(entry, dict) else []
        n_steps = len(steps)
        total_steps += n_steps
        is_success = entry.get("is_success", False)
        judge = entry.get("judge", {})
        instruction = entry.get("instruction", task_id)

        # Count file types
        files = os.listdir(dst)
        jpg_count = sum(1 for f in files if f.endswith(".jpg"))
        json_count = sum(1 for f in files if f.endswith(".json"))
        txt_count = sum(1 for f in files if f.endswith(".txt"))

        manifest_entries.append({
            "task_id": task_id,
            "short_name": task_id.split(".")[-1],
            "source_run": run_name,
            "instruction": instruction,
            "is_success": is_success,
            "steps": n_steps,
            "judge_success": judge.get("success"),
            "judge_clean": judge.get("clean"),
            "judge_progress": judge.get("progress"),
            "files": {"jpg": jpg_count, "json": json_count, "txt": txt_count},
        })

        print(f"  [{is_success and 'OK' or 'WARN'}] {task_id.split('.')[-1]:42s} "
              f"{n_steps:2d} steps, {jpg_count} jpg, {json_count} json")

    # Write manifest
    manifest = {
        "_meta": {
            "total_tasks": len(manifest_entries),
            "total_steps": total_steps,
            "source_runs": sorted(set(e["source_run"] for e in manifest_entries)),
        },
        "tasks": manifest_entries,
    }
    manifest_path = OUT_DIR / "manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    print(f"\nConsolidated {len(manifest_entries)} tasks / {total_steps} steps → {OUT_DIR}")
    print(f"Manifest: {manifest_path}")


if __name__ == "__main__":
    main()
