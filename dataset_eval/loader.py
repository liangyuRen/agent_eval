"""Trajectory loading with a uniform interface over HF-hosted zips and local dirs.

MKHhhd schema (schema_version 0.3.0 / action_schema 0.4.0), per trajectory folder:

    meta.json         task definition + reproducibility (seed, source_revision, ...)
    actions.jsonl     one record per step: screenshot/observation/thought/action/
                      execution/route/state_observation
    final_state.json  terminal ground truth used by programmatic verifiers
    audit/acceptance-report.json   delivery audit: branch labels, screenshot sha256, gates

Zip access is batched: one HTTP range request per file, fetched with a thread
pool, and every parsed trajectory is cached to disk so re-runs are instant.
"""

from __future__ import annotations

import gzip
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

from .hfzip import HfZipReader, ZipMember


@dataclass
class Step:
    idx: int
    screenshot_path: str
    action: list[dict]
    action_desc: str
    route: dict | None
    state_observation: dict | None
    raw: dict


@dataclass
class Trajectory:
    task_id: str
    dir_name: str
    meta: dict
    steps: list[Step]
    final_state: dict
    branch: str | None = None
    screenshot_hashes: dict[str, str] = field(default_factory=dict)

    @property
    def instruction(self) -> str:
        return self.meta.get("user_task") or self.meta.get("task_instruction") or ""

    @property
    def app_id(self) -> str:
        return self.meta.get("app_id", "")

    def route_sequence(self) -> list[str]:
        """Route per step, null (desktop/off-app) mapped to __desktop__."""
        seq = []
        for s in self.steps:
            r = s.route
            seq.append(f"{r.get('app', '')}{r.get('path', '')}" if r else "__desktop__")
        return seq


class _Source:
    def trajectory_dirs(self) -> list[str]: ...
    def read_trajectories(self, dir_names: list[str]) -> list[tuple[str, dict, list[dict], dict]]: ...
    def read_audit(self) -> dict | None: ...


class ZipSource(_Source):
    FILES = ("actions.jsonl", "final_state.json", "meta.json")

    def __init__(self, reader: HfZipReader):
        self.reader = reader
        self._members: dict[str, ZipMember] = {m.name: m for m in reader.list_members()}

    def trajectory_dirs(self) -> list[str]:
        dirs = set()
        for name in self._members:
            parts = name.split("/")
            # <root>/playdata/<traj>/actions.jsonl
            if len(parts) >= 3 and parts[-1] == "actions.jsonl":
                dirs.add("/".join(parts[:-1]))
        return sorted(dirs)

    def _cache_path(self, dir_name: str) -> Path:
        slug = re.sub(r"[^A-Za-z0-9_.-]+", "_", dir_name)[-120:]
        return self.reader.cache_dir / f"traj__{slug}.json.gz"

    def read_trajectories(self, dir_names: list[str]) -> list[tuple[str, dict, list[dict], dict]]:
        out: dict[str, tuple[str, dict, list[dict], dict]] = {}
        missing_dirs: list[str] = []
        for d in dir_names:
            cache = self._cache_path(d)
            if cache.exists():
                obj = json.loads(gzip.decompress(cache.read_bytes()).decode("utf-8"))
                out[d] = (d, obj["meta"], obj["steps"], obj["final"])
            else:
                missing_dirs.append(d)

        wanted = [self._members[f"{d}/{f}"] for d in missing_dirs for f in self.FILES]
        blobs = self.reader.read_many(wanted) if wanted else {}
        for d in missing_dirs:
            steps = [json.loads(l) for l in blobs[f"{d}/actions.jsonl"].decode("utf-8").splitlines() if l.strip()]
            meta = json.loads(blobs[f"{d}/meta.json"])
            final = json.loads(blobs[f"{d}/final_state.json"])
            out[d] = (d, meta, steps, final)
            payload = json.dumps({"meta": meta, "steps": steps, "final": final}, ensure_ascii=False)
            self._cache_path(d).write_bytes(gzip.compress(payload.encode("utf-8"), 6))
        return [out[d] for d in dir_names]

    def read_audit(self) -> dict | None:
        for name, m in self._members.items():
            if name.endswith("acceptance-report.json"):
                return json.loads(self.reader.read_member(m))
        return None


class LocalSource(_Source):
    """Reads an unpacked trajectory dataset with the same folder layout."""

    def __init__(self, root: Path):
        self.root = root

    def trajectory_dirs(self) -> list[str]:
        out = []
        for p in sorted(self.root.rglob("actions.jsonl")):
            out.append(str(p.parent.relative_to(self.root)).replace("\\", "/"))
        return out

    def read_trajectories(self, dir_names: list[str]) -> list[tuple[str, dict, list[dict], dict]]:
        out = []
        for d in dir_names:
            folder = self.root / d
            steps = [json.loads(l) for l in (folder / "actions.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
            meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
            final = json.loads((folder / "final_state.json").read_text(encoding="utf-8"))
            out.append((d, meta, steps, final))
        return out

    def read_audit(self) -> dict | None:
        for p in self.root.rglob("acceptance-report.json"):
            return json.loads(p.read_text(encoding="utf-8"))
        return None


def load_trajectories(source: _Source, dir_names: list[str] | None = None) -> tuple[list[Trajectory], dict | None]:
    """Load trajectories (optionally a subset) and join branch labels / screenshot
    hashes from the audit report."""
    audit = source.read_audit()
    audit_by_task: dict[str, dict] = {}
    if audit:
        for item in audit.get("items", []):
            audit_by_task[item["task_id"]] = item

    all_dirs = source.trajectory_dirs()
    if dir_names is None:
        dir_names = all_dirs

    trajectories: list[Trajectory] = []
    for dir_name, meta, raw_steps, final in source.read_trajectories(dir_names):
        steps = [
            Step(
                idx=s.get("step_idx", i),
                screenshot_path=s.get("screenshot_path", ""),
                action=s.get("action") or [],
                action_desc=s.get("action_desc", ""),
                route=s.get("route"),
                state_observation=s.get("state_observation"),
                raw=s,
            )
            for i, s in enumerate(raw_steps)
        ]
        task_id = meta.get("task_id", dir_name.rsplit("/", 1)[-1])
        item = audit_by_task.get(task_id, {})
        hashes = {h["path"]: h["sha256"] for h in item.get("screenshot_hashes", [])}
        trajectories.append(
            Trajectory(
                task_id=task_id,
                dir_name=dir_name,
                meta=meta,
                steps=steps,
                final_state=final,
                branch=item.get("branch"),
                screenshot_hashes=hashes,
            )
        )
    return trajectories, audit
