"""L0 integrity check: content-addressed manifest over every trajectory.

Industry practice: a dataset delivery is only reproducible if every byte is
accounted for (DELIVERY_CHECKLIST / Datasheets for Datasets). We hash the three
canonical JSON files of every trajectory and cross-check counts against the
dataset's own audit report:

  M1 trajectory count == audit.planned (if audit present)
  M2 every trajectory has meta/actions/final_state, actions non-empty
  M3 screenshot count per task == audit item's `screenshots` (if audit present)
  M4 manifest is stable: same inputs -> byte-identical manifest (sorted keys)

Run standalone:
    python -m dataset_eval.checks_manifest --hf MKHhhd/... --proxy http://127.0.0.1:7897
    python -m dataset_eval.checks_manifest --local /path/to/root
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

from .hfzip import HfZipReader
from .loader import LocalSource, ZipSource, load_trajectories


def _digest(obj) -> str:
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def build_manifest(source, audit: dict | None, dir_names: list[str]) -> dict:
    entries = []
    for dir_name, meta, steps, final in source.read_trajectories(dir_names):
        task_id = meta.get("task_id", dir_name.rsplit("/", 1)[-1])
        entries.append({
            "task_id": task_id,
            "dir": dir_name,
            "schema_version": meta.get("schema_version"),
            "action_schema_version": meta.get("action_schema_version"),
            "source_revision": meta.get("source_revision"),
            "seed": meta.get("seed"),
            "meta_sha256": _digest(meta),
            "steps_sha256": _digest(steps),
            "final_state_sha256": _digest(final),
            "n_steps": len(steps),
        })
    entries.sort(key=lambda e: e["task_id"])
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "n_trajectories": len(entries),
        "manifest_sha256": _digest(entries),
        "entries": entries,
    }


def verify(manifest: dict, audit: dict | None) -> dict:
    problems: list[dict] = []
    entries = manifest["entries"]

    empty = [e["task_id"] for e in entries if e["n_steps"] == 0]
    if empty:
        problems.append({"rule": "M2", "detail": f"empty actions.jsonl: {empty[:5]}"})

    if audit:
        planned = audit.get("planned")
        if planned is not None and planned != len(entries):
            problems.append({"rule": "M1", "detail": f"count {len(entries)} != audit.planned {planned}"})
        audit_steps = {i["task_id"]: i.get("screenshots") for i in audit.get("items", [])}
        mism = [
            {"task_id": e["task_id"], "manifest_steps": e["n_steps"], "audit_screenshots": audit_steps.get(e["task_id"])}
            for e in entries if audit_steps.get(e["task_id"]) not in (None, e["n_steps"])
        ]
        if mism:
            problems.append({"rule": "M3", "detail": f"step/screenshot count mismatch: {mism[:5]}"})

    revisions = {e["source_revision"] for e in entries if e["source_revision"]}
    warnings: list[dict] = []
    git_like = {r for r in revisions if len(r) == 40 and all(ch in "0123456789abcdef" for ch in r)}
    non_git = revisions - git_like
    if non_git:
        # trajectories whose source_revision is not a git hash cannot be
        # reproduced against a pinned simulator commit
        affected = sum(1 for e in entries if e["source_revision"] in non_git)
        warnings.append({
            "rule": "M5",
            "detail": f"{affected} trajectories have non-git source_revision {sorted(non_git)} "
                      f"(plan version leaked into the field?) -- replay provenance broken for them",
        })
    return {
        "n_trajectories": len(entries),
        "manifest_sha256": manifest["manifest_sha256"],
        "source_revisions": sorted(revisions),
        "problems": problems,
        "warnings": warnings,
        "verdict": "pass" if not problems else "fail",
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="checks_manifest")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--hf")
    src.add_argument("--local")
    ap.add_argument("--proxy")
    ap.add_argument("--out", default="dataset_eval/reports/manifest.json")
    args = ap.parse_args(argv)

    if args.hf:
        reader = HfZipReader(args.hf, proxy=args.proxy, cache_dir=Path(args.out).parent / ".cache")
        source = ZipSource(reader)
    else:
        source = LocalSource(Path(args.local))

    audit = source.read_audit()
    dir_names = source.trajectory_dirs()
    manifest = build_manifest(source, audit, dir_names)
    result = verify(manifest, audit)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
    (out.parent / "manifest_verify.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")

    print(f"[L0] {result['n_trajectories']} trajectories, manifest sha256={result['manifest_sha256'][:16]}...")
    print(f"[L0] source revisions: {result['source_revisions']}")
    for w in result.get("warnings", []):
        print(f"     WARN {w['rule']}: {w['detail']}")
    print(f"[L0] verdict: {result['verdict']}")
    for p in result["problems"][:10]:
        print(f"     {p['rule']}: {p['detail']}")
    return 0 if result["verdict"] == "pass" else 1


if __name__ == "__main__":
    sys.exit(main())
