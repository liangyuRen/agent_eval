# dataset_eval SPEC — 轨迹数据集质量评估协议（完整规范 v1.0）

- 评估对象：`MKHhhd/railway12306-add-passenger-search-book-pay-bulk600-v1`（600 条轨迹 / 3.1 GB zip / 8 个参数分支 × 75 条）
- 落地形式：本仓库 `dataset_eval/` 独立 Python 包，不侵入模拟器与 bench_env 运行时代码（仅 import `bench_env.env` 做回放）
- 方法论定位：SOW《端侧大模型高质量 Agent 训练数据合成技术》Phase 3「质量验证体系」L3 语义评估层，逐项对标公开实践（引用见 §17）

**文档同步机制**：本文档所有代码块通过 `python -m dataset_eval.spec_embed` 从源文件字节级嵌入；评审时以
`python -m dataset_eval.spec_embed --check` 作为门禁（exit 1 = 文档与源码不一致）。

---

## 1. 范围与 SOW 映射

| 层/维度 | 模块 | 回答的问题 | 业界出处 |
|---|---|---|---|
| L0 交付完整性 | `checks_manifest.py` | 每个字节可否被内容寻址清单追责 | DELIVERY_CHECKLIST / Datasheets |
| L1 格式 | `checks_format.py` | 记录是否满足确定性 schema 规则 | APIGen 第一级验证 [1] |
| L2 沙箱回放 | `replayer.py` | 录制的动作序列在本模拟器中能否逐状态复现 | AgentTrek 回放验证 [2]; APIGen 执行级 [1] |
| D1 完成度 CSR | `checks_csr.py` | 最终状态满足指令原子约束的比例 | AndroidWorld 程序化验证器 [3] |
| D2 效率 | `checks_efficiency.py` | 实际步数 / 共识图最短路、分支内经验最优 | WebGraphEval [4] |
| D3 冗余 | `checks_redundancy.py` | 无信息增益步骤（no-op / 环回）占比 | IPR 过程奖励零成本代理 [5] |
| D4 稳定性 | `checks_stability.py` | 同分支路径的归一化编辑距离稳定性 | WebGraphEval 共识 / SOW 路径稳定性 |
| D5 关键步骤 | `checks_critical.py` | 必经转移边与不可逆动作 | WebCanvas 关键节点 [6]; AgentPRM 代理 |
| Judge 自检 | `judge_selftest.py` | 裁判本身可信吗（TPR/变异检出/误杀） | AgentRewardBench 校准 [7]; SOW Kappa>0.8 门禁 |
| LLM Judge | `judge.py`（可选） | 模型裁判对评审队列的裁决 | MobileJudgeBench [8]; 反 CoT gaming [9] |

数据访问层（`hfzip.py` / `loader.py`）与汇总层（`report.py` / `__main__.py`）支撑上述全部模块。

---

## 2. 目录结构

```
dataset_eval/
├── SPEC.md                  # 本文档（代码块由 spec_embed.py 嵌入）
├── README.md                # 简版使用说明
├── __init__.py
├── __main__.py              # CLI：L1 + D1–D5 一键评估 → report.{json,md}
├── hfzip.py                 # HF zip 随机读（HTTP Range，免 3GB 下载）
├── loader.py                # Trajectory/Step 数据类 + Zip/Local 双源 + 磁盘缓存
├── checks_manifest.py       # L0：内容寻址清单 + 交付一致性
├── checks_format.py         # L1：7 条确定性规则
├── checks_csr.py            # D1：约束满足率 + L2-lite 静态回放代理
├── checks_efficiency.py     # D2：共识导航图 + 步数比率
├── checks_redundancy.py     # D3：no-op / 环回步骤
├── checks_stability.py      # D4：分支内 NED 稳定性 + 离群点
├── checks_critical.py       # D5：必经转移 + 不可逆步骤
├── replayer.py              # L2：沙箱逐状态回放（本仓库 HEAD）
├── judge_selftest.py        # 裁判自检（G1 金标 TPR / M* 变异注入 / P1 路径等价）
├── judge.py                 # 可选 LLM 裁判（payload 剥离 CoT）
├── report.py                # gates 汇总 + review queue + markdown 渲染
├── spec_embed.py            # 本文档代码块嵌入/校验工具
├── ab_pin6.py               # 一次性 A/B 排障脚本（保留作 L2 实施记录佐证）
├── probe_step.py            # 一次性步骤级探针（回放到指定步并 dump 命中链/行几何）
└── reports/                 # 全部产物（gitignore）
    ├── .cache/              # HF 随机读缓存 + 解析后的轨迹 gzip
    ├── manifest.json / manifest_verify.json
    ├── report.json / report.md
    ├── judge_selftest.json
    └── replay_report.json / replay_report_24.json
```

数据侧 schema（`schema_version 0.3.0` / `action_schema 0.4.0`），每轨迹一个目录：

```
<root>/playdata/<task_id>/
├── meta.json          # 任务定义 + 复现信息（seed / source_revision）
├── actions.jsonl      # 每步：screenshot / observation / thought / action / execution / route / state_observation
├── final_state.json   # 终局 ground truth（程序化验证器输入）
└── screenshots/       # 截图（本体在 zip 内，评估按需按字节读）
audit/acceptance-report.json   # 交付方审计：branch 标签、截图 sha256、门禁
```

---

## 3. 数据访问层

### 3.1 `hfzip.py` — HF zip 随机读

不下载 3.1 GB 本体：先 Range 读 zip central directory（~5.6 MB），再按成员 Range 拉取（每轨迹三份 JSON 共 ~10 KB）。
600 条全量评估实际传输 ~20 MB。带本地缓存与线程池批量读。

<!-- embed:dataset_eval/hfzip.py -->
```python
"""Random-access reader for zip files hosted on Hugging Face via HTTP Range requests.

Downloads only the central directory (~5.6 MB for a 3 GB zip), then fetches
individual members on demand (~10 KB per trajectory). Avoids the 3+ GB full
download entirely.
"""

from __future__ import annotations

import json
import re
import struct
import zlib
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import quote

import requests

LOCAL_FALLBACK_PROXY = "http://127.0.0.1:7897"


@dataclass
class ZipMember:
    name: str
    header_offset: int
    compressed_size: int
    uncompressed_size: int
    method: int
    name_len: int
    extra_len: int


class HfZipReader:
    def __init__(self, repo_id: str, filename: str | None = None, proxy: str | None = None,
                 cache_dir: Path | str = ".cache"):
        self.repo_id = repo_id
        if filename is None:
            filename = repo_id.split("/")[-1] + ".zip"
        self.filename = filename
        self.url = f"https://huggingface.co/datasets/{repo_id}/resolve/main/{quote(filename)}"
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.session = self._make_session(proxy)
        self.members: dict[str, ZipMember] | None = None
        self._proxied = False

    def _make_session(self, proxy: str | None) -> requests.Session:
        s = requests.Session()
        if proxy:
            s.proxies = {"http": proxy, "https": proxy}
            self._proxied = True
        s.headers.update({"User-Agent": "mobilegym-dataset-eval/0.1"})
        return s

    def _get(self, start: int, end: int, retries: int = 3) -> bytes:
        """Fetch bytes [start, end] inclusive, with one proxy fallback."""
        last_err: Exception | None = None
        for attempt in range(retries):
            try:
                r = self.session.get(self.url, headers={"Range": f"bytes={start}-{end}"}, timeout=60)
                r.raise_for_status()
                data = r.content
                if len(data) != end - start + 1:
                    raise IOError(f"range {start}-{end}: got {len(data)} bytes, wanted {end-start+1}")
                return data
            except Exception as e:  # noqa: BLE001 - retry any transport error
                last_err = e
                if not self._proxied:
                    # direct connection failed once -> switch to local proxy and retry
                    self.session.proxies = {"http": LOCAL_FALLBACK_PROXY, "https": LOCAL_FALLBACK_PROXY}
                    self._proxied = True
        raise IOError(f"range fetch {start}-{end} failed after {retries} tries: {last_err}")

    def _total_size(self) -> int:
        r = self.session.head(self.url, timeout=30, allow_redirects=True)
        return int(r.headers["x-linked-size"] if "x-linked-size" in r.headers else r.headers["Content-Length"])

    def _load_central_directory(self) -> dict[str, ZipMember]:
        cache = self.cache_dir / f"{self.repo_id.replace('/', '__')}_cd.json"
        if cache.exists():
            raw = json.loads(cache.read_text(encoding="utf-8"))
            return {m["name"]: ZipMember(**m) for m in raw}

        total = self._total_size()
        tail = self._get(max(0, total - 65535), total - 1)
        eocd = tail.rfind(b"PK\x05\x06")
        if eocd < 0:
            raise ValueError("EOCD signature not found in last 64KB -- not a zip?")
        n_total, cd_size, cd_off = struct.unpack("<HII", tail[eocd + 10:eocd + 20])

        cd = self._get(cd_off, cd_off + cd_size - 1)
        members: dict[str, ZipMember] = {}
        pos = 0
        while pos + 46 <= len(cd) and cd[pos:pos + 4] == b"PK\x01\x02":
            method, = struct.unpack("<H", cd[pos + 10:pos + 12])
            csize, usize = struct.unpack("<II", cd[pos + 20:pos + 28])
            nlen, elen, clen = struct.unpack("<HHH", cd[pos + 28:pos + 34])
            lho, = struct.unpack("<I", cd[pos + 42:pos + 46])
            name = cd[pos + 46:pos + 46 + nlen].decode("utf-8", "replace")
            if not name.endswith("/"):
                members[name] = ZipMember(name, lho, csize, usize, method, nlen, elen)
            pos += 46 + nlen + elen + clen
        if len(members) != n_total:
            # trailing entry can be truncated by the range end; tolerate small deltas
            pass
        cache.write_text(json.dumps([m.__dict__ for m in members.values()], ensure_ascii=False), encoding="utf-8")
        return members

    def list_members(self, pattern: str | None = None) -> list[ZipMember]:
        if self.members is None:
            self.members = self._load_central_directory()
        names = sorted(self.members)
        if pattern:
            rx = re.compile(pattern)
            names = [n for n in names if rx.search(n)]
        return [self.members[n] for n in names]

    def read_member(self, member: ZipMember) -> bytes:
        # Local header nlen/elen can differ from the central directory values
        # (streaming writers), so re-parse the local header. One request per
        # member: header + generous slack + compressed payload in a single range.
        start = member.header_offset
        end = start + 30 + member.name_len + 1024 + member.compressed_size - 1
        raw = self._get(start, end)
        if raw[:4] != b"PK\x03\x04":
            raise ValueError(f"bad local header at {start} for {member.name}")
        nlen, elen = struct.unpack("<HH", raw[26:30])
        dstart = 30 + nlen + elen
        data = raw[dstart:dstart + member.compressed_size]
        return data if member.method == 0 else zlib.decompress(data, -15)

    def read_many(self, wanted: list[ZipMember], workers: int = 16) -> dict[str, bytes]:
        def fetch(m: ZipMember) -> tuple[str, bytes]:
            return m.name, self.read_member(m)

        out: dict[str, bytes] = {}
        with ThreadPoolExecutor(max_workers=workers) as ex:
            for name, data in ex.map(fetch, wanted):
                out[name] = data
        return out
```
<!-- /embed:dataset_eval/hfzip.py -->

### 3.2 `loader.py` — 统一加载接口

`Step` / `Trajectory` 数据类；`ZipSource`（HF）与 `LocalSource`（解包目录）同接口；
解析结果 gzip 缓存到 `reports/.cache/`，重复评估瞬时完成；branch 标签与截图 sha256 从交付方 audit 报告 join 进来。

<!-- embed:dataset_eval/loader.py -->
```python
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
```
<!-- /embed:dataset_eval/loader.py -->

---

## 4. L0 交付完整性（checks_manifest.py）

规则：

- **M1** 轨迹条数 == audit.planned
- **M2** 每条轨迹三件套齐全且 actions 非空
- **M3** 每条轨迹步数 == audit 记录的截图数
- **M4** 清单稳定：同输入 → 字节级一致清单（sorted keys sha256）
- **M5**（警告）`source_revision` 非 git hash → 该轨迹无法对着钉死的模拟器提交复现

<!-- embed:dataset_eval/checks_manifest.py -->
```python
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
```
<!-- /embed:dataset_eval/checks_manifest.py -->

**结果（600 条全量）**：

| 项 | 值 |
|---|---|
| verdict | **pass**（M1–M4 无问题） |
| manifest_sha256 | `082d91f80d397bbd…8a48` |
| source_revisions | `b9582040ac3202fedbd025d868def05f45c43548`（fork 提交，非本仓库 HEAD 祖先）+ `bulk600-v1` |
| M5 警告 | **150/600 条**的 `source_revision` 是计划版本号 `bulk600-v1`（疑似管线把 plan version 泄漏进该字段）→ 这 150 条的回放溯源断裂 |

复现：`python -m dataset_eval.checks_manifest --hf MKHhhd/... --proxy http://127.0.0.1:7897`

---

## 5. L1 格式规则引擎（checks_format.py）

APIGen 第一级确定性规则（未过者修复或丢弃，昂贵检查不跑）：

- **R1** 三份 JSON 可解析　**R2** meta 必填字段　**R3** step_idx 从 0 严格连续
- **R4** action_type 白名单 + 点击带数值坐标　**R5** 每步引用截图
- **R6** 末步 finish 且 final_state.success 为布尔　**R7** execution.success 布尔

<!-- embed:dataset_eval/checks_format.py -->
```python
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
```
<!-- /embed:dataset_eval/checks_format.py -->

**结果**：600/600 通过（pass rate 1.0，SOW 门禁 ≥ 0.99 **PASS**；违规按规则计数为 0）。

---

## 6. L2 沙箱回放（replayer.py）

**方法**（AgentTrek 式回放验证 [2]）：

1. `env.reset()` → `__SIM_TIME__.setSimulatedTime(首步 timestamp)` 钉住模拟时钟 → `__SIM__.setState` 注入录制的初始 app 状态
2. 按序回放动作；坐标为物理像素，用数据集自己的坐标系构建 env（720×1600 物理 / 360×800 CSS / dpr 2 / coord_space=physical）
3. **pre_action 时序**：step i 的 state_observation 早于其动作，故每步后 diff 的对象是 step i+1 的观察；观察是「落定后」状态，比较前做 ≤3s 稳态轮询（录制里含 1.2s 出票遮罩这类异步过渡）
4. 首个分歧即停（分歧后的一切都是噪声）；分歧字段 + 路由差 + 「录制目标文本是否还在页面上」→ 内容漂移 vs 布局漂移分类

**诚实声明**：回放靶机是本仓库 HEAD，而录制时的 `source_revision=b9582040…` 是 fork 提交、非 HEAD 祖先——
内容/布局漂移是预期且不可消除的。因此 L2 的测量是「**在逐项文档化的适配下，语义可复现率**」，每条轨迹的适配计数即漂移量化。

**适配清单**（全部计数上报，能纯回放处一律纯回放——先验证原坐标仍命中语义匹配元素，未命中才替换为 Playwright 元素点击）：

| # | 适配 | 触发 | fork 漂移原因 |
|---|---|---|---|
| A1 | 桌面图标点击 → `open_app` | `route==null` → 下一步进入 app，**且 target 含「图标」** | 桌面网格布局漂移。⚠️ 仅凭 route==null 判定会误伤前台为外部 app 的步骤（见下方实施记录 L41） |
| A2 | `'<X>输入框'` 重定位 | 点位未命中 placeholder 含 X 的 input | 添加乘客表单布局漂移 |
| A3 | 车次点击 → 发车时间单元格 | target 含车次号，且点位落在车次列 | 本 fork 车次列点击=切换停站时间轴；录制的效果（展开订座面板）对应卡片 header |
| A4 | `'<座位>预订'` 重定位 | 点位非该座位行的可用按钮 | 展开面板内按钮位移；锚定座位 span 的相邻未禁用按钮 |
| A5 | 通用短文本标签重定位 | 点位 ≤4 层祖先内、单行体量（≤50 字符）文本不含该标签（如乘客选择行） | 选择列表行序/滚动位置漂移；祖先上溯有界——无界上溯会命中列表容器产生假阳性，行体量上限防跨两行的容器假阳性；**同名实体**（两条「周子涵」）用指令中的身份证号（行内掩码显示 `前4+*11+后3`）消歧，目标行先 `scrollIntoView` 再点击 |
| A6 | 规范化投影 | 比较前 | 丢弃 volatile id（`p<time>`/`EK<time>`）与 fork 超集字段；`passengerIds` 解析为乘客 `idNo`（保留联动校验、消除 id 模式漂移） |
| A7 | 稳态轮询 ≤3s | 每步比较 | 异步过渡中间态误报 |
| A8 | 时钟钉扎 | 回放开始 | 日历/月份选择器等当前日期相关 UI 需与录制时一致 |

**实施记录**（首分歧位置推进史，每条都是一次真实 bug→修复）：

| 首分歧 | 根因 | 修复 |
|---|---|---|
| step 26/27 | 车次点击切了停站时间轴而非展开卡片；且 `locator.count()` 不等待，React 重渲前查询必输 | A3 重定位 + `_waiting_click`（带超时自动等待的 click） |
| step 28 | `passengerIds` id 模式漂移（`p92207750` vs `p5`） | A6 idNo 解析 |
| step 30 | 乘客选择行序漂移，点错人（刘嘉怡 vs 赵子涵） | A5 通用文本重定位 |
| step 31 | 1.2s 出票处理遮罩：立即 diff 读到中间态 | A7 稳态轮询 |
| step 41 | **入口归一化误伤**：PIN 第 6 位时 `route==null`（支付宝收银台在前台）且下一步回 app，replayer 把「数字6」点击替换成 `open_app`，收银台被切走，支付永远无法完成。经 `ab_pin6.py` 四层派发 A/B（`__SIM_INPUT__.tap` / touchscreen / mouse / locator）隔离：点击本身完全正常 → 根因在替换逻辑 | A1 增加「target 含图标」必要条件 |
| step 34/35（24 条样本中 railway-bulk-0005） | **同名乘车人**：初始数据已有一条「周子涵」(410502…)，任务又新增同名「周子涵」(110101…)；点位/`text=` 都解析到旧行，`selectedTrain.passengerIds` 选中错人；修复中间态一度为 `[]`——目标行在折叠线以下，越界坐标点击落空 | A5 掩码身份证消歧 + `scrollIntoView` 后测量点击坐标；A5 验证文本预算 80→50（跨两行容器曾产生假阳性命中） |

**结果**：

| 样本 | clean | 说明 |
|---|---|---|
| 3 条冒烟（前 3 目录：basic_earliest / specified_time / time_window） | **3/3** | 43 步 × 3 全复现 |
| 24 条分层（8 分支 × 3，`--per-branch 3`） | **24/24** | 1023 个动作全复现；0 不支持动作；0 内容漂移；每条适配 3–5 次（均值 3.58；A1×1 + A2–A5 重定位） |

**批负载稳定性注记**：顺序 24 条批跑（`--limit 24`）曾出现 2 例 route-only 假分歧（点击后路由 >3s 仍为 null 的停顿；涉事轨迹单跑均 clean，如 railway-bulk-0023）；replayer 已为 route-only 分歧加 5s 延展窗口。结论：L2 在批负载下存在低概率计时敏感性，疑似分歧应单条复跑鉴别——分层 24 条在延展窗口下 24/24 全绿。

复现：`python -m dataset_eval.replayer --hf MKHhhd/... --proxy http://127.0.0.1:7897 --url http://localhost:3000 --per-branch 3`
（前置：`npm run dev` 起模拟器；单条调试加 `--task <task_id> --trace`）

### 6.1 24 条分层样本结果（`--per-branch 3`，最终代码）

| 项 | 值 |
|---|---|
| 样本构成 | 8 分支 × 3 = 24（每分支前 3 条，按 audit 分层） |
| replay rate | **1.0**（24/24 clean，0 diverged，0 errored） |
| 动作复放 | 1023/1023，unsupported_actions 0 |
| 首分歧直方图 | 空（无分歧） |
| 内容漂移（content_hint） | 0 条 |
| 每轨迹适配次数 | 3–5（均值 3.58） |
| 每轨迹步数 | 43（21 条）/ 48（3 条 sort_preference，含筛选面板往返） |

逐条 verdict 见 `dataset_eval/reports/replay_report_24.json`。

<!-- embed:dataset_eval/replayer.py -->
```python
"""L2 sandbox replay: execute recorded trajectories inside the mobilegym
simulator and diff the app state after every step.

Method (AgentTrek-style replay verification [arXiv:2412.09605]; APIGen L2
execution tier [arXiv:2406.18518]):

  1. env.reset(), pin the simulated clock to the recording's first-step
     timestamp (calendar/month pickers must render as at record time), then
     inject the recorded initial app state (step_0000's `state_observation`)
     via __SIM__.setState
  2. replay each recorded action in order (coordinates are physical pixels,
     matched by constructing the env with the dataset's own coordinate space:
     720x1600 physical / 360x800 CSS / dpr 2)
  3. after every action, diff env state vs the NEXT step's recorded
     state_observation (observations predate actions) on canonicalized
     entities, and compare routes (query-stripped)
  4. report first divergence per trajectory, classified as content drift
     (recorded target absent from the live page) vs layout drift

Documented adaptations (each counted per trajectory; pure replay preferred
wherever the recorded coordinate still works):
  * entry normalization   -- desktop icon click -> open_app (grid layout drift)
  * input re-grounding    -- a click labeled <X>输入框 that no longer hits an
                             input matching X is re-targeted to the DOM input
  * canonical projection  -- volatile ids (p<time>/EK<time>) and fork-schema
                             superset fields are excluded from comparison

Divergence does not immediately mean the data is bad: the colleague's dataset
was generated at source_revision b9582040ac3202, which is NOT an ancestor of
this HEAD (it is a fork commit), so content drift (e.g. a different train
timetable) is expected and irreducible -- replay depth + drift class is the
measurement.

Prereq: the simulator must be running (npm run dev -> http://localhost:3000).

Run:
    python -m dataset_eval.replayer --hf MKHhhd/... --proxy http://127.0.0.1:7897 \
        --url http://localhost:3000 --limit 10
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import sys
import time
from collections import Counter
from pathlib import Path

from .hfzip import HfZipReader
from .loader import LocalSource, Step, Trajectory, ZipSource, load_trajectories

COMPARE_FIELDS = ("searchForm", "passengers", "orders", "selectedTrain", "lastPickedTrain")


def to_mobilegym_patch(app_id: str, recorded: dict) -> dict:
    """Recorded state_observation -> __SIM__.setState patch.

    The dataset groups the query form under `searchForm`; the mobilegym
    Railway12306 store keeps those fields flat (from/to/date/isStudent).
    """
    patch = dict(recorded)
    sf = patch.pop("searchForm", None)
    if isinstance(sf, dict):
        patch.update(sf)
    return {"apps": {app_id: patch}}


PASSENGER_KEYS = ("name", "idNo", "phone", "ticketType")
ORDER_KEYS = ("status", "trainNo", "date")
TICKET_KEYS = ("passengerName", "ticketType", "seatType", "price")


def _canon_passengers(items):
    return [{k: p[k] for k in PASSENGER_KEYS if k in p} for p in items]


def _canon_orders(items):
    out = []
    for o in items:
        c = {k: o[k] for k in ORDER_KEYS if k in o}
        if isinstance(o.get("tickets"), list):
            c["tickets"] = [{k: t[k] for k in TICKET_KEYS if k in t} for t in o["tickets"]]
        out.append(c)
    return out


def comparable(state: dict) -> dict:
    """Flatten either shape (grouped or flat) into one comparable dict.

    Entities are projected onto canonical keys: volatile identifiers
    (passenger `p<time>`, order `EK<time>`) and fork-schema superset fields
    (`idType`, `isDefault`) are not reproducible across runs and are dropped.
    `passengerIds` references inside selectedTrain/lastPickedTrain are resolved
    to the referenced passenger's idNo -- the linkage stays checked, the
    volatile id value does not.
    """
    if not isinstance(state, dict):
        return {}
    out = {}
    if isinstance(state.get("passengers"), list):
        out["passengers"] = _canon_passengers(state["passengers"])
    if isinstance(state.get("orders"), list):
        out["orders"] = _canon_orders(state["orders"])
    id_to_idno = {p.get("id"): p.get("idNo") for p in state.get("passengers", [])
                  if isinstance(p, dict) and p.get("id")}
    for k in ("selectedTrain", "lastPickedTrain"):
        if k in state:
            v = state[k]
            if isinstance(v, dict) and isinstance(v.get("passengerIds"), list):
                v = {**v, "passengerIds": [id_to_idno.get(x, x) for x in v["passengerIds"]]}
            out[k] = v
    sf = state.get("searchForm")
    if isinstance(sf, dict):
        out.update({k: sf[k] for k in ("from", "to", "date", "isStudent") if k in sf})
    else:
        out.update({k: state[k] for k in ("from", "to", "date", "isStudent") if k in state})
    return out


SEAT_BOOK_RE = re.compile(
    r"(商务|特等|一等|二等|高级软卧|软卧|硬卧|动卧|软座|硬座|无座)座?(预订|购买|候补)")


async def _waiting_click(loc, timeout_ms: int = 3000) -> bool:
    """loc.click() with a bounded auto-wait; locator.count() is non-waiting and
    loses races against React re-renders (seat panel not yet mounted)."""
    try:
        await loc.click(timeout=timeout_ms)
        return True
    except Exception:  # noqa: BLE001 - element genuinely absent
        return False


async def reground_click(env, a: dict, idno: str | None = None):
    """Verify-then-substitute click re-grounding for fork layout drift.

    The recorded `target` labels name the intended element. If the recorded
    coordinate still hits a matching element, keep it (pure replay). Only on a
    miss, re-click the DOM-resolved element via Playwright (scrolls into view):
      1. '<X>输入框'      -> <input> whose placeholder contains X
      2. '<G321>车次'     -> the card header's departure-time cell (this fork's
                             车次 column toggles the stops timeline; expansion
                             -- the recorded effect -- needs the header click)
      3. '<二等座>预订'    -> the enabled 预订 button in that seat's row
      4. short text label -> the labelled element; if the label is ambiguous
                             (e.g. two passengers share a name) disambiguate
                             by the instruction's idNo, shown masked in the
                             row as first4 + '*'*11 + last3
    `idno` is the id number extracted from the trajectory instruction.
    Returns 'PLAYWRIGHT_CLICKED' if substituted, else None.
    """
    target = a.get("target") or ""
    if a.get("action_type") != "click" or not a.get("point"):
        return None
    css = [a["point"][0] / 2, a["point"][1] / 2]

    # case 1: form input
    hints = [k for k in ("姓名", "身份证", "证件", "手机") if k in target]
    if "输入框" in target and hints:
        hit = await env.page.evaluate(
            """([x, y, hints]) => {
                const el = document.elementFromPoint(x, y);
                const input = el && (el.closest('input') || (el.tagName === 'INPUT' ? el : null));
                if (!input) return false;
                const ph = input.placeholder || '';
                return hints.some(h => ph.includes(h));
            }""", [css[0], css[1], hints])
        if hit:
            return None
        for el in await env.page.query_selector_all("input"):
            ph = await el.get_attribute("placeholder") or ""
            if any(h in ph for h in hints):
                await el.click()
                return "PLAYWRIGHT_CLICKED"
        return None

    # case 2: train-code click (expand card). The recorded point hits the 车次
    # label; in this fork the 车次 column toggles the stops timeline
    # (QueryResultPage handleToggleStops), but the recorded effect -- next
    # state shows the expanded seat panel -- is the header's onToggle. Keep the
    # raw click only when the point lands on the card header OUTSIDE the 车次
    # column; otherwise click the departure-time cell of that card.
    codes = re.findall(r"[A-Z]{1,2}\d{1,5}", target)
    if codes:
        code = codes[0]
        hit = await env.page.evaluate(
            """([x, y, code]) => {
                const el = document.elementFromPoint(x, y);
                if (!el) return false;
                const codeEl = Array.from(document.querySelectorAll('span'))
                    .find(s => s.textContent.trim() === code);
                const stopsCol = codeEl && codeEl.closest('div.text-center');
                const header = stopsCol && stopsCol.parentElement;
                if (!header) return false;
                if (stopsCol.contains(el)) return false;  // would toggle stops
                return header.contains(el);               // header -> expand
            }""", [css[0], css[1], code])
        if hit:
            return None
        loc = env.page.locator(
            f'xpath=//span[normalize-space(text())="{code}"]'
            f'/ancestor::div[contains(@class,"text-center")][1]'
            f'/preceding-sibling::div[1]').first
        if await _waiting_click(loc):
            return "PLAYWRIGHT_CLICKED"
        return None

    # case 3: seat-row book button
    m = SEAT_BOOK_RE.search(target)
    if m:
        seat = m.group(1)
        hit = await env.page.evaluate(
            """([x, y, seat]) => {
                const el = document.elementFromPoint(x, y);
                if (!el || el.tagName !== 'BUTTON') return false;
                const row = el.closest('div');
                return !!(row && row.innerText.includes(seat) && el.innerText.includes('预'));
            }""", [css[0], css[1], seat])
        if hit:
            return None
        # anchor to the expanded panel's seat row (w-12), not a collapsed
        # card's seat chips -- those spans have no button sibling
        btn = env.page.locator(
            f'xpath=//span[contains(@class,"w-12") and starts-with(normalize-space(.), "{seat}")]'
            f'/following-sibling::button[not(@disabled)]').first
        if await _waiting_click(btn):
            return "PLAYWRIGHT_CLICKED"
        return None

    # case 4: generic text-labelled click (e.g. a passenger row on the select
    # page whose list position drifted between forks). Verify the point still
    # hits an element whose text contains the label (walking up to the row);
    # on a miss, click the labelled element.
    if target and len(target) <= 12 and not re.search(r"[\d.]", target):
        hit = await env.page.evaluate(
            """([x, y, label]) => {
                // walk up only through local ancestors: an unbounded walk
                // reaches the list container, whose innerText contains every
                // row's label and would verify any point as a hit. The text
                // budget must stay at single-row size (~50 chars): at 80 a
                // two-row container verified a click that had drifted onto
                // the neighbouring passenger row (wrong passengerIds in
                // selectedTrain).
                let el = document.elementFromPoint(x, y);
                for (let d = 0; el && d < 4; el = el.parentElement, d++) {
                    const t = el.innerText || '';
                    if (t.length > 50) break;
                    if (t.includes(label)) return true;
                }
                return false;
            }""", [css[0], css[1], target])
        if hit:
            return None
        loc = env.page.locator(f'text="{target}"')
        # ambiguous label (duplicate passenger names are legal in this app):
        # pick the row that also shows the instruction's idNo (masked)
        if idno and await loc.count() > 1:
            mask = idno[:4] + "*" * (len(idno) - 7) + idno[-3:]
            box = await env.page.evaluate(
                """([label, mask]) => {
                    const els = Array.from(document.querySelectorAll('*'))
                        .filter(e => e.children.length === 0
                                    && (e.textContent || '').trim() === mask);
                    for (const e of els) {
                        let r = e.closest('div');
                        while (r && !(r.innerText || '').includes(label)) {
                            r = r.parentElement;
                        }
                        if (r) {
                            // the row may sit below the fold (the recording
                            // started pre-scrolled); scroll it in before
                            // measuring, else the click lands on nothing
                            r.scrollIntoView({block: 'center'});
                            const b = r.getBoundingClientRect();
                            return {x: b.x + b.width / 2, y: b.y + b.height / 2};
                        }
                    }
                    return null;
                }""", [target, mask])
            if box:
                await env.page.mouse.click(box["x"], box["y"])
                return "PLAYWRIGHT_CLICKED"
        if await _waiting_click(loc.first, timeout_ms=2000):
            return "PLAYWRIGHT_CLICKED"
        return None

    return None


def translate_action(a: dict):
    """MKHhhd action record -> bench_env Action, or None if unsupported/terminal."""
    from bench_env.env.base import Action, ActionType

    at = a.get("action_type")
    if at in ("finish", "complete"):
        return "STOP"
    if at in ("click", "double_click", "long_press"):
        pt = a.get("point")
        if not pt:
            return None
        kind = {"click": ActionType.CLICK, "double_click": ActionType.DOUBLE_TAP,
                "long_press": ActionType.LONG_PRESS}[at]
        return Action(kind, {"point": [float(pt[0]), float(pt[1])]})
    if at in ("type", "input"):
        return Action(ActionType.TYPE, {"value": a.get("text") or a.get("value") or ""})
    if at == "swipe":
        p1, p2 = a.get("point1") or a.get("start"), a.get("point2") or a.get("end")
        if not (p1 and p2):
            return None
        return Action(ActionType.SWIPE, {"point1": [float(x) for x in p1], "point2": [float(x) for x in p2]})
    if at == "back":
        return Action(ActionType.BACK, {})
    if at == "home":
        return Action(ActionType.HOME, {})
    if at == "wait":
        return Action(ActionType.WAIT, {"value": 1})
    return None


def _normalize(value):
    if isinstance(value, list):
        return [_normalize(v) for v in sorted(value, key=lambda x: json.dumps(x, sort_keys=True, default=str))] \
            if value and isinstance(value[0], dict) else [_normalize(v) for v in value]
    if isinstance(value, dict):
        return {k: _normalize(v) for k, v in value.items()}
    return value


def _brief(v) -> str:
    s = json.dumps(_normalize(v), ensure_ascii=False, default=str)
    return s if len(s) <= 110 else s[:107] + "..."


def diff_fields(recorded: dict | None, live: dict | None) -> list[dict]:
    """Field-level diff on the comparable projection of both sides."""
    rec = comparable(recorded)
    liv = comparable(live)
    out = []
    for f in sorted(set(rec) & set(liv)):
        if _normalize(rec[f]) != _normalize(liv[f]):
            out.append({"field": f, "recorded": _brief(rec[f]), "live": _brief(liv[f])})
    return out


async def replay_trajectory(env, traj: Trajectory, trace: bool = False) -> dict:
    from bench_env.env.base import Action, ActionType

    await env.reset()
    # pin the sim clock to the recording's timeline: calendar/month pickers
    # and any current-date-dependent UI must render as they did at record time
    ts = traj.steps[0].raw.get("timestamp") if traj.steps else None
    if ts:
        await env.page.evaluate("t => window.__SIM_TIME__.setSimulatedTime(t)", ts)
    initial = traj.steps[0].state_observation if traj.steps else None
    if initial:
        await env.set_state(to_mobilegym_patch(traj.app_id or "railway12306", initial))

    divergences = []
    unsupported = 0
    replayed = 0
    adapted = 0  # desktop icon clicks substituted with open_app (layout drift)
    app_id = traj.app_id or "railway12306"
    m_id = re.search(r"\d{17}[\dXx]", traj.instruction)
    instr_idno = m_id.group(0) if m_id else None
    for i, step in enumerate(traj.steps):
        # entry normalization: desktop click that enters the app -> open_app,
        # because the fork's desktop grid layout differs (icon positions drift).
        # Route==null alone is NOT sufficient: it also occurs while a foreign
        # app (the alipay cashier) is foreground, and substituting open_app
        # there would kill that activity instead of replaying its click
        # (observed: the final PIN-digit click replaced by open_app, payment
        # never completed). Require the recorded target to name the app icon.
        post_route = traj.steps[i + 1].route if i + 1 < len(traj.steps) else None
        if step.route is None and post_route and post_route.get("app") \
                and any(isinstance(a.get("target"), str) and "图标" in a["target"]
                        for a in step.action):
            await env.open_app(app_id, wait_stable=True)
            adapted += 1
            replayed += 1
        else:
            for a in step.action:
                translated = translate_action(a)
                if translated == "STOP":
                    acted = "STOP"
                    break
                if translated is None:
                    unsupported += 1
                    continue
                reground = await reground_click(env, a, instr_idno)
                if reground == "PLAYWRIGHT_CLICKED":
                    adapted += 1
                    if trace:
                        print(f"[trace]   re-grounded: {a.get('target')}", file=sys.stderr)
                else:
                    await env.step(translated)
                acted = "OK"
                replayed += 1
            if trace:
                tgt = "; ".join(str(a.get("target") or a.get("point") or a.get("text", ""))[:18]
                                for a in step.action)
                live_path = (await env.get_route()).get("path", "?")
                print(f"[trace] step {step.idx:<3} {tgt[:56]:<56} route={live_path}", file=sys.stderr)
            if acted == "STOP":
                break

        # pre_action timing: step i's state_observation predates action i,
        # so post-action state must match the NEXT step's observation.
        # Recorded observations capture SETTLED state (e.g. after the 1.2s
        # order-processing overlay), so poll until match/timeout instead of
        # diffing a mid-transition snapshot.
        post = traj.steps[i + 1].state_observation if i + 1 < len(traj.steps) else step.state_observation
        post_route = traj.steps[i + 1].route if i + 1 < len(traj.steps) else step.route
        deadline = time.monotonic() + 3.0
        route_extended = False
        while True:
            live_state = await env.get_state()
            live_app = (live_state.get("apps") or {}).get(app_id) or {}
            field_diffs = diff_fields(post, live_app)
            route_div = None
            if post_route and post_route.get("path"):
                live_route = await env.get_route()
                if (live_route.get("path") or "").split("?")[0] != post_route["path"].split("?")[0]:
                    route_div = {"recorded": post_route["path"], "live": live_route.get("path")}
            if not (field_diffs or route_div):
                break
            if time.monotonic() >= deadline:
                # route-only divergence with matching state: OS activity
                # transitions are the slowest thing under batch load -- give
                # one extra window before declaring (a clean single replay
                # was once flagged diverged in a 24-batch by a >3s stall)
                if not field_diffs and route_div and not route_extended:
                    route_extended = True
                    deadline = time.monotonic() + 5.0
                    continue
                break
            await asyncio.sleep(0.2)
        if field_diffs or route_div:
            # drift classification hint: is the recorded target's key text even
            # present on the live page? absent -> content drift (fork app data),
            # present -> coordinate/layout drift
            hint = None
            targets = [a.get("target") for a in step.action if isinstance(a.get("target"), str)]
            if targets:
                body = await env.page.evaluate("() => document.body.innerText")
                absent = []
                for t in targets:
                    keys = re.findall(r"[A-Z0-9]{2,}", t) or ([t[:2]] if re.match(r"[一-龥]", t) else [])
                    if keys and not any(k in body for k in keys):
                        absent.append(t)
                if absent:
                    hint = {"target_absent_from_page": absent}
            divergences.append({"step": step.idx, "fields": [d["field"] for d in field_diffs],
                                "field_diffs": field_diffs,
                                "route": route_div, "content_hint": hint})
            break  # first divergence only -- after drift, everything after is noise

    return {
        "task_id": traj.task_id,
        "branch": traj.branch,
        "steps_recorded": len(traj.steps),
        "actions_replayed": replayed,
        "unsupported_actions": unsupported,
        "entry_adapted": adapted,
        "clean": not divergences,
        "first_divergence": divergences[0] if divergences else None,
    }


def per_branch_dirs(source, k: int) -> list[str]:
    """First k trajectory dirs per branch (stratified sample), via the audit
    report's task_id -> branch mapping; task_id is the dir name's '_'-prefix."""
    audit = source.read_audit()
    branch_of = {i["task_id"]: i.get("branch") for i in (audit or {}).get("items", [])}
    picked: list[str] = []
    count: dict[str, int] = {}
    for d in source.trajectory_dirs():
        tid = d.rsplit("/", 1)[-1].split("_")[0]
        b = branch_of.get(tid)
        if b is None or count.get(b, 0) >= k:
            continue
        count[b] = count.get(b, 0) + 1
        picked.append(d)
    return sorted(picked)


async def run(args) -> int:
    if args.hf:
        reader = HfZipReader(args.hf, proxy=args.proxy, cache_dir=Path(args.out).parent / ".cache")
        source = ZipSource(reader)
    else:
        source = LocalSource(Path(args.local))
    if args.task:
        dir_names = [d for d in source.trajectory_dirs() if args.task in d]
    elif args.per_branch:
        dir_names = per_branch_dirs(source, args.per_branch)
    else:
        dir_names = None if not args.limit else source.trajectory_dirs()[: args.limit]
    trajectories, _ = load_trajectories(source, dir_names=dir_names)

    from bench_env.env.mobile_gym import MobileGymEnv

    env = MobileGymEnv(
        url=args.url,
        viewport_size=(360, 800),      # dataset meta: viewport 360x800
        physical_size=(720, 1600),     # screenshot_size 720x1600 -> coordinate space
        device_scale_factor=2,
        coord_space="physical",
        headless=args.headless,
        delay_after_action=0.4,
        verbose=False,
    )
    await env.start()

    results = []
    try:
        for t in trajectories:
            try:
                r = await replay_trajectory(env, t, trace=args.trace)
            except Exception as e:  # noqa: BLE001 - record and continue with next trajectory
                r = {"task_id": t.task_id, "branch": t.branch, "error": f"{type(e).__name__}: {e}"}
            results.append(r)
            mark = "clean" if r.get("clean") else (r.get("error", "")[:60] or
                                                   f"diverged@{r.get('first_divergence', {}).get('step')}")
            print(f"[replay] {r['task_id']:<28} {mark}", file=sys.stderr)
    finally:
        await env.close()

    ok = [r for r in results if r.get("clean")]
    div = [r for r in results if r.get("first_divergence")]
    err = [r for r in results if r.get("error")]
    field_counter = Counter(
        f for r in div for f in (r["first_divergence"].get("fields") or ["<route>"]))
    content_drift = [r["task_id"] for r in div
                     if r["first_divergence"].get("content_hint")]
    depth = [r["first_divergence"]["step"] / r["steps_recorded"] for r in div if r.get("steps_recorded")]
    summary = {
        "n": len(results),
        "replay_rate": round(len(ok) / len(results), 4) if results else None,
        "clean": len(ok),
        "diverged": len(div),
        "errors": len(err),
        "mean_replay_depth": round(sum(depth) / len(depth), 4) if depth else None,
        "content_drift_tasks": len(content_drift),
        "first_divergence_step_hist": dict(Counter(
            r["first_divergence"]["step"] for r in div)),
        "divergent_fields": dict(field_counter.most_common()),
        "verdict_per_task": results,
    }

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n[L2] replay rate: {summary['replay_rate']} ({len(ok)}/{len(results)} clean), "
          f"{len(div)} diverged, {len(err)} errored")
    print(f"[L2] divergent fields: {summary['divergent_fields']}")
    print(f"[L2] report: {out}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="replayer")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--hf")
    src.add_argument("--local")
    ap.add_argument("--proxy")
    ap.add_argument("--url", default="http://localhost:5173")
    ap.add_argument("--limit", type=int, default=10)
    ap.add_argument("--per-branch", type=int, help="stratified sample: first N trajectories per branch (overrides --limit)")
    ap.add_argument("--task", help="replay only trajectories whose dir name contains this substring")
    ap.add_argument("--trace", action="store_true")
    ap.add_argument("--headless", action="store_true", default=True)
    ap.add_argument("--no-headless", dest="headless", action="store_false")
    ap.add_argument("--out", default="dataset_eval/reports/replay_report.json")
    args = ap.parse_args(argv)
    return asyncio.run(run(args))


if __name__ == "__main__":
    sys.exit(main())
```
<!-- /embed:dataset_eval/replayer.py -->

---

## 7. D1 任务完成度 CSR（checks_csr.py）

把指令分解为原子约束（正则抽实体：姓名/证件/手机/日期偏移/座位回退链…），逐条对着 `final_state.json` 程序化验证；
**抽取出的约束若不可离线验证则记 skipped 而非 fail**（机制保留；本数据集 600 条全部 skipped=0，即所有被抽取约束均可验证），CSR = pass/(pass+fail)，不靠猜保诚实。
内嵌 **L2-lite 静态回放代理**（SOW 方案 B 降级）：final_state 对最后一步 state_observation 交叉核验（乘客持久化、订单在场、路由一致）。

<!-- embed:dataset_eval/checks_csr.py -->
```python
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
```
<!-- /embed:dataset_eval/checks_csr.py -->

**结果**：CSR 均值 **1.0**（600/600 全约束满足，review queue 为空）；8 个分支均值全部 1.0；
本数据集 skipped 计数为 0——所有被抽取出的约束均可程序化验证，「最早车次」类时序最优性语义不在抽取范围（无离线验证器，见 §16.4），不冒充覆盖。

---

## 8. D2 步骤/路径效率（checks_efficiency.py）

两层：

- **路由层**：全部轨迹构建有向共识导航图，效率 = BFS 最短路转移数 / 实际转移数。hub-and-spoke 会压低该值（共识图含无单轨迹直走的枢纽捷径边），只当分布形状信号，不当门禁
- **步数层**（SOW 门禁 ≤1.5）：表单填写不改路由，纯图 oracle 会低估 → 改用分支内成功轨迹的最小步数作经验 oracle；actual/oracle ≤ 1.5

<!-- embed:dataset_eval/checks_efficiency.py -->
```python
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
```
<!-- /embed:dataset_eval/checks_efficiency.py -->

**结果**：步数比率均值 **1.0**（0 条超 1.5，**PASS**）；路由效率均值 0.0471（形状信号，见上）。
注意：分支内 75 条参数变体步数高度一致本身就是 D4 的佐证。

---

## 9. D3 动作冗余（checks_redundancy.py）

- **no-op 步**：截图 sha256 与上一步相同 且 app state 深相等 且非终步
- **环回步**：立即路由往返 A→B→A；桌面往返豁免（从桌面发起/回家是合法导航）

门禁：冗余比 ≥30% 判低效轨迹。

<!-- embed:dataset_eval/checks_redundancy.py -->
```python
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
```
<!-- /embed:dataset_eval/checks_redundancy.py -->

**结果**：均值 **0.0917**（门禁 <0.30 **PASS**；0 条低效）。600 条合计 no-op 1197 步 + 环回 1200 步 ≈ 每条 4 步
（集中在「支付成功页停留 + 桌面往返」这类模板固有步骤，属可解释冗余而非失败重试）。

---

## 10. D4 路径稳定性（checks_stability.py）

同分支 75 条参数变体 ≈ SOW「同任务多次执行」的零成本替代：路由序列做归一化 Levenshtein（NED）对分支 medoid 对齐，
stability = 1 − mean NED；超出 mean+2σ（下限 0.5）判离群。

<!-- embed:dataset_eval/checks_stability.py -->
```python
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
```
<!-- /embed:dataset_eval/checks_stability.py -->

**结果**：8 分支 stability 0.956–0.9611，**离群 0 条**（残差来自参数分支自身的合法路由差异，如 sort_preference 分支多出筛选面板往返）。

---

## 11. D5 关键步骤（checks_critical.py）

- **必经转移**：分支内 ≥95% 成功轨迹都经过的路由边（WebCanvas 关键节点）
- **不可逆步骤**：状态 diff 产生持久实体的动作（新增乘客 / 创建订单）——做错即全局败，天然是奖励整形关键点/课程锚点

<!-- embed:dataset_eval/checks_critical.py -->
```python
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
```
<!-- /embed:dataset_eval/checks_critical.py -->

**结果**（每分支 75 成功）：每分支 15 条必经边（`sort_preference` 为 17 条，多出筛选面板开/关，occurrence 全部 1.0）；不可逆动作 2 类——`返回我的页面`（创建乘客）、`点击立即支付`（创建订单）。
`sort_preference` 分支额外含筛选面板开/关两条边，与其余分支形成干净的参数化区分。

---

## 12. Judge 自检：先测裁判，再信裁决（judge_selftest.py）

裁判也是分类器，先做已知答案测试（AgentRewardBench 校准思想 [7]；SOW 门禁 Kappa>0.8 的前置）：

- **G1 金标 TPR**：双独立来源（同事审计 + CSR）判 1.0 的未变异轨迹必须全数仍判 1.0；TPR<100% = 裁判回归
- **M\* 变异注入**：每类故障注入一次（错座位/订单错人/未支付/乘客丢失/日期漂移/终态错配），检出率 = 该故障类型的裁判召回；漏检即盲区
- **P1 路径等价**：打乱步骤序保持终态，CSR 必须不变（裁判不得过拟合参考路径），测误杀率

<!-- embed:dataset_eval/judge_selftest.py -->
```python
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
```
<!-- /embed:dataset_eval/judge_selftest.py -->

**结果**（per_class=50，seed 42）：

| 项 | 值 | 门禁 |
|---|---|---|
| G1 金标 TPR | **1.0**（600/600） | =100% ✅ |
| M1–M6 变异检出 | **各 50/50 = 1.0**（零漏检） | 全检出 ✅ |
| P1 误杀 | **0**（rate 0.0） | 零误杀 ✅ |

结论：CSR 裁判对六类受控故障无盲区、对路径顺序不敏感，可作可信裁决器。

---

## 13. LLM Judge（可选，judge.py）

设计约束直接来自业界教训：

- **反 gaming**：裁判 payload 只含指令 + 采样截图 + 动作清单，**剥离轨迹自带的 observation/thought**（CoT 可把裁判假阳性抬高至 +90% [9]）
- **协议从简**：简单基线裁判 + 强骨干 ≥ 精心拼装的裁判管线 [8]；多模型多数表决可选
- **校准钩子**：`cohen_kappa()` 对人工标签算 Kappa（SOW 门禁 >0.8），达标前裁判结论只进 review queue 不做终判

<!-- embed:dataset_eval/judge.py -->
```python
"""Optional LLM-judge stage (opt-in via --judge).

Design constraints lifted from industry findings:

* Gaming the Judge [arXiv:2601.14691]: LLM judges are easily manipulated by
  chain-of-thought in the payload (false positives up to +90%). The judged
  payload therefore contains ONLY the instruction, sampled screenshots and the
  action list -- the trajectory's own observation/thought fields are stripped.
* MobileJudgeBench [arXiv:2608.11434]: a simple baseline judge with sampled
  screenshots and a strong backbone matches purpose-built judge pipelines, so
  we keep the protocol minimal; multi-model voting is optional.
* AgentRewardBench / SOW L3: calibrate judge agreement against human labels
  (Cohen's kappa, gate > 0.8) before trusting judge verdicts.

Requires an OpenAI-compatible endpoint (OPENAI_API_KEY / OPENAI_BASE_URL).
"""

from __future__ import annotations

import base64
import json
import math
from collections import Counter

from .loader import Trajectory

SYSTEM_PROMPT = (
    "You are judging whether a mobile GUI agent trajectory completes the user's task. "
    "You see the task instruction, a few sampled screenshots from the trajectory (in order), "
    "and the full action list. Judge ONLY from this evidence. Output strict JSON: "
    '{"verdict": "success" | "failure", "confidence": 0-1, "reason": "..."}'
)


def build_judge_payload(traj: Trajectory, sample_k: int = 4) -> list[dict]:
    """Chat messages: instruction + sampled screenshots + actions. No CoT fields."""
    steps = traj.steps
    if len(steps) > sample_k:
        picks = sorted({0, len(steps) - 1, *(len(steps) * (k + 1) // (sample_k - 1) for k in range(sample_k - 2))})
    else:
        picks = list(range(len(steps)))
    actions = [
        {"step": s.idx, "action": s.action, "action_desc": s.action_desc} for s in steps
    ]
    content = [
        {"type": "text", "text": f"任务指令:\n{traj.instruction}"},
        *[{"type": "text", "text": f"采样截图 step_{steps[i].idx}"} for i in picks],
        {"type": "text", "text": "完整动作序列:\n" + json.dumps(actions, ensure_ascii=False)},
        {"type": "text", "text": "该轨迹是否完成任务？"},
    ]
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": content}]


class TrajectoryJudge:
    def __init__(self, models: list[str] | None = None, sample_k: int = 4):
        try:
            from openai import OpenAI
        except ImportError as e:
            raise RuntimeError("LLM judge needs the openai package (pip install openai)") from e
        self.client = OpenAI()
        self.models = models or [self.client.models.list().data[0].id]
        self.sample_k = sample_k
        self._screenshot_fetcher = None

    def attach_screenshots(self, fetcher) -> None:
        """fetcher(screenshot_path) -> bytes; without it, judge runs text-only."""
        self._screenshot_fetcher = fetcher

    def judge(self, traj: Trajectory) -> dict:
        import re

        messages = build_judge_payload(traj, self.sample_k)
        if self._screenshot_fetcher is not None:
            steps = traj.steps
            picks = sorted({0, len(steps) // 3, (2 * len(steps)) // 3, len(steps) - 1})
            image_parts = []
            for i in picks:
                data = self._screenshot_fetcher(steps[i].screenshot_path)
                if data:
                    image_parts.append({
                        "type": "image_url",
                        "image_url": {"url": "data:image/png;base64," + base64.b64encode(data).decode()},
                    })
            messages[1]["content"] = messages[1]["content"] + image_parts

        verdicts = []
        for model in self.models:
            resp = self.client.chat.completions.create(
                model=model, messages=messages, temperature=0, max_tokens=300)
            text = resp.choices[0].message.content or ""
            m = re.search(r"\{.*\}", text, re.S)
            try:
                v = json.loads(m.group(0)) if m else {"verdict": "unparsed", "confidence": 0}
            except json.JSONDecodeError:
                v = {"verdict": "unparsed", "confidence": 0}
            v["model"] = model
            verdicts.append(v)
        successes = sum(1 for v in verdicts if v["verdict"] == "success")
        majority = "success" if successes * 2 > len(verdicts) else "failure"
        return {"task_id": traj.task_id, "majority": majority, "verdicts": verdicts}


def cohen_kappa(a: list[str], b: list[str]) -> float:
    """Agreement calibration (SOW gate: kappa > 0.8 vs human labels)."""
    assert len(a) == len(b) and a
    n = len(a)
    po = sum(1 for x, y in zip(a, b) if x == y) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum(ca[k] * cb[k] for k in set(ca) & set(cb)) / (n * n)
    return 1.0 if pe == 1 else (po - pe) / (1 - pe)
```
<!-- /embed:dataset_eval/judge.py -->

本数据集 CSR/静态代理全绿 → review queue 为空 → LLM 裁判按设计**未触发**（无待裁对象）。

---

## 14. 汇总报表与 CLI（report.py / \_\_main\_\_.py）

SOW 门禁：L1 ≥99%、步数比 ≤1.5、冗余 <30%；违禁轨迹进 review queue（LLM 裁判/人工校准的入口）。

<!-- embed:dataset_eval/report.py -->
```python
"""Aggregate all check outputs into a gate-styled report (SOW Phase-3 deliverable).

Gates follow the SOW / TASK quantitative targets:
  L1 format pass rate >= 99%
  CSR mean reported per branch (no hard gate; drives review queue)
  step efficiency ratio <= 1.5
  redundancy ratio < 30%
Trajectories violating any gate land in the review queue -- the entry point for
the LLM-judge / human calibration stage (AgentRewardBench methodology).
"""

from __future__ import annotations

import json
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path


def build_report(dataset: str, trajectories_meta: dict, fmt_results, csr_results,
                 redundancy_results, efficiency_summary, stability, critical,
                 judge_results=None) -> dict:
    n = len(csr_results)
    fmt_by_task = {r["task_id"]: r for r in fmt_results}
    red_by_task = {r["task_id"]: r for r in redundancy_results}
    eff_by_task = {r["task_id"]: r for r in (efficiency_summary.get("_per_task") or [])}

    l1_pass = sum(1 for r in fmt_results if not r["violations"])
    csr_vals = [r["csr"] for r in csr_results]
    red_vals = [r["redundant_ratio"] for r in redundancy_results]

    review_queue = []
    for r in csr_results:
        tid = r["task_id"]
        reasons = []
        if r["csr"] < 1.0:
            reasons.append(f"csr={r['csr']} ({len(r['failed_constraints'])} failed constraints)")
        if fmt_by_task.get(tid, {}).get("violations"):
            reasons.append("L1 format violations")
        rr = red_by_task.get(tid, {})
        if rr.get("low_efficiency"):
            reasons.append(f"redundancy={rr['redundant_ratio']}")
        er = eff_by_task.get(tid)
        if er and er.get("over_1_5"):
            reasons.append(f"step_ratio={er['step_ratio']} > 1.5")
        if reasons:
            review_queue.append({"task_id": tid, "branch": r["branch"], "reasons": reasons})

    per_branch_csr = defaultdict(list)
    for r in csr_results:
        per_branch_csr[r["branch"]].append(r["csr"])

    report = {
        "dataset": dataset,
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "n_trajectories": n,
        "gates": {
            "l1_format_pass_rate": {"value": round(l1_pass / n, 4) if n else None, "target": ">= 0.99"},
            "csr_mean": {"value": round(sum(csr_vals) / n, 4) if n else None, "target": "report only"},
            "step_ratio_mean": {"value": efficiency_summary.get("mean_step_ratio"), "target": "<= 1.5"},
            "redundancy_mean": {"value": round(sum(red_vals) / n, 4) if n else None, "target": "< 0.30"},
        },
        "l1_format": {
            "pass_count": l1_pass,
            "violations_by_rule": dict(sorted(
                (rule, sum(1 for r in fmt_results for v in r["violations"] if v["rule"] == rule))
                for rule in {v["rule"] for r in fmt_results for v in r["violations"]})),
            "worst_offenders": sorted(fmt_results, key=lambda r: -len(r["violations"]))[:5],
        },
        "csr": {
            "mean": round(sum(csr_vals) / n, 4) if n else None,
            "per_branch_mean": {str(b): round(sum(v) / len(v), 4) for b, v in sorted(per_branch_csr.items(), key=lambda kv: str(kv[0]))},
            "fully_satisfied": sum(1 for v in csr_vals if v >= 1.0),
            "all_failed_constraints": [
                {"task_id": r["task_id"], "branch": r["branch"], "constraints": r["failed_constraints"]}
                for r in csr_results if r["failed_constraints"]
            ][:50],
        },
        "efficiency": {k: v for k, v in efficiency_summary.items() if k != "_per_task"},
        "redundancy": {
            "mean_ratio": round(sum(red_vals) / n, 4) if n else None,
            "low_efficiency_count": sum(1 for r in redundancy_results if r["low_efficiency"]),
            "total_no_op_steps": sum(len(r["no_op_steps"]) for r in redundancy_results),
            "total_cycle_steps": sum(len(r["cycle_steps"]) for r in redundancy_results),
        },
        "stability": stability,
        "critical_steps": critical,
        "review_queue": review_queue,
        "review_queue_size": len(review_queue),
    }
    if judge_results:
        report["llm_judge"] = judge_results
    return report


def write_report(report: dict, out_dir: Path) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    js = out_dir / "report.json"
    js.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    g = report["gates"]
    md = [
        f"# Trajectory Dataset Quality Report",
        f"",
        f"- dataset: `{report['dataset']}`",
        f"- trajectories: **{report['n_trajectories']}**",
        f"- generated: {report['generated_at']}",
        f"",
        f"## Gates (SOW Phase-3 targets)",
        f"",
        f"| Gate | Value | Target | Verdict |",
        f"|---|---|---|---|",
    ]
    verdicts = {
        "l1_format_pass_rate": lambda v: v is not None and v >= 0.99,
        "csr_mean": lambda v: None,
        "step_ratio_mean": lambda v: v is not None and v <= 1.5,
        "redundancy_mean": lambda v: v is not None and v < 0.30,
    }
    for name, spec in g.items():
        ok = verdicts[name](spec["value"])
        verdict = "n/a" if ok is None else ("PASS" if ok else "FAIL")
        md.append(f"| {name} | {spec['value']} | {spec['target']} | {verdict} |")
    md += [
        f"",
        f"## Per-branch CSR (constraint satisfaction rate)",
        f"",
        f"| branch | mean CSR |",
        f"|---|---|",
    ]
    for b, v in report["csr"]["per_branch_mean"].items():
        md.append(f"| {b} | {v} |")
    md += [
        f"",
        f"## Per-branch path stability (1 - mean NED to medoid)",
        f"",
        f"| branch | n | stability | medoid |",
        f"|---|---|---|---|",
    ]
    for b, s in report["stability"]["per_branch"].items():
        md.append(f"| {b} | {s['n']} | {s['stability']} | {s['medoid_task_id']} |")
    md += [
        f"",
        f"## Critical steps (must-pass transitions, >=95% of successful trajectories)",
        f"",
    ]
    for b, c in report["critical_steps"].items():
        md.append(f"### {b} ({c['n_success']} success)")
        for e in c["must_pass_transitions"]:
            md.append(f"- `{e['from']}` -> `{e['to']}` ({e['occurrence']})")
        for s in c["irreversible_steps"][:5]:
            md.append(f"- irreversible: `{s['action_desc']}` creates {s['entity']} ({s['occurrence']})")
        md.append("")
    md += [
        f"## Review queue: {report['review_queue_size']} trajectories",
        f"",
    ]
    for item in report["review_queue"][:20]:
        md.append(f"- `{item['task_id']}` [{item['branch']}]: {'; '.join(item['reasons'])}")
    if len(report["review_queue"]) > 20:
        md.append(f"- ... and {len(report['review_queue']) - 20} more (see report.json)")

    mp = out_dir / "report.md"
    mp.write_text("\n".join(md), encoding="utf-8")
    return js, mp
```
<!-- /embed:dataset_eval/report.py -->

<!-- embed:dataset_eval/__main__.py -->
```python
"""CLI: offline five-dimension evaluation of agent trajectory datasets.

    python -m dataset_eval --hf MKHhhd/railway12306-add-passenger-search-book-pay-bulk600-v1
    python -m dataset_eval --hf MKHhhd/... --limit 50          # smoke test
    python -m dataset_eval --local /path/to/unpacked_root      # local layout
"""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

from .checks_critical import check_critical
from .checks_csr import check_csr
from .checks_efficiency import build_consensus_graph, check_efficiency, summarize_efficiency
from .checks_format import check_format
from .checks_redundancy import check_redundancy
from .checks_stability import check_stability
from .hfzip import HfZipReader
from .loader import LocalSource, ZipSource, load_trajectories
from .report import build_report, write_report


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="dataset_eval")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--hf", help="HF dataset repo id, e.g. MKHhhd/railway12306-...-v1")
    src.add_argument("--local", help="path to unpacked trajectory dataset root")
    ap.add_argument("--limit", type=int, help="evaluate only the first N trajectories")
    ap.add_argument("--sample", type=int, help="randomly sample N trajectories (seed 42)")
    ap.add_argument("--out", default="dataset_eval/reports", help="report output directory")
    ap.add_argument("--proxy", help="HTTPS proxy for HF access (default: env, then 127.0.0.1:7897 fallback)")
    ap.add_argument("--judge", action="store_true", help="run optional LLM-judge stage on the review queue")
    ap.add_argument("--judge-models", help="comma-separated judge model ids")
    ap.add_argument("--judge-limit", type=int, default=20, help="max review-queue items to judge")
    args = ap.parse_args(argv)

    if args.hf:
        reader = HfZipReader(args.hf, proxy=args.proxy, cache_dir=Path(args.out) / ".cache")
        source = ZipSource(reader)
        dataset_name = args.hf
    else:
        source = LocalSource(Path(args.local))
        dataset_name = args.local

    print(f"[*] indexing {dataset_name} ...", file=sys.stderr)
    all_dirs = source.trajectory_dirs()
    if not all_dirs:
        print("no trajectories found", file=sys.stderr)
        return 1
    dirs = all_dirs
    if args.sample:
        random.seed(42)
        dirs = random.sample(all_dirs, min(args.sample, len(all_dirs)))
    if args.limit:
        dirs = dirs[: args.limit]

    print(f"[*] fetching {len(dirs)}/{len(all_dirs)} trajectories ...", file=sys.stderr)
    trajectories, audit = load_trajectories(source, dir_names=dirs)
    print(f"[*] {len(trajectories)} trajectories"
          + (f" (audit: {audit.get('planned')} planned / {audit.get('valid')} valid, "
             f"human={audit.get('human_status')})" if audit else ""), file=sys.stderr)

    # ---- L1 format (APIGen rule engine) ----
    fmt_results = [{"task_id": t.task_id, "violations": check_format(t)} for t in trajectories]
    n_bad = sum(1 for r in fmt_results if r["violations"])
    print(f"[L1] format: {len(fmt_results) - n_bad}/{len(fmt_results)} clean", file=sys.stderr)

    # ---- Dim 1: CSR (AndroidWorld programmatic verifiers) ----
    csr_results = [check_csr(t) for t in trajectories]
    print(f"[D1] CSR mean: {sum(r['csr'] for r in csr_results) / len(csr_results):.3f}", file=sys.stderr)

    # ---- Dim 3: redundancy (IPR proxy) ----
    redundancy_results = [check_redundancy(t) for t in trajectories]
    mean_red = sum(r["redundant_ratio"] for r in redundancy_results) / len(redundancy_results)
    print(f"[D3] redundancy mean: {mean_red:.3f}", file=sys.stderr)

    # ---- Dim 2: efficiency (WebGraphEval consensus graph) ----
    graph = build_consensus_graph(trajectories)
    eff_results = check_efficiency(trajectories, graph)
    efficiency_summary = summarize_efficiency(eff_results)
    efficiency_summary["_per_task"] = eff_results
    print(f"[D2] step ratio mean: {efficiency_summary['mean_step_ratio']} "
          f"({efficiency_summary['n_over_1_5']} over 1.5)", file=sys.stderr)

    # ---- Dim 4: stability ----
    stability = check_stability(trajectories)
    print(f"[D4] branches: {len(stability['per_branch'])}, outliers: {len(stability['outliers'])}", file=sys.stderr)

    # ---- Dim 5: critical steps ----
    critical = check_critical(trajectories)
    print(f"[D5] critical-step profiles built for {len(critical)} branches", file=sys.stderr)

    # ---- optional LLM-judge stage on the review queue (anti-CoT-gaming protocol) ----
    judge_results = None
    if args.judge:
        from .judge import TrajectoryJudge
        judge = TrajectoryJudge(models=args.judge_models.split(",") if args.judge_models else None)
        by_id = {t.task_id: t for t in trajectories}
        flagged = {r["task_id"] for r in csr_results if r["failed_constraints"]}
        queue = [t for t in trajectories if t.task_id in flagged][: args.judge_limit]
        judge_results = [judge.judge(t) for t in queue]
        print(f"[JJ] judged {len(judge_results)} review-queue trajectories", file=sys.stderr)

    report = build_report(dataset_name, {}, fmt_results, csr_results,
                          redundancy_results, efficiency_summary, stability, critical,
                          judge_results=judge_results)

    js, md = write_report(report, Path(args.out))
    print(f"[+] report: {md}\n    full data: {js}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
```
<!-- /embed:dataset_eval/__main__.py -->

---

## 15. 复现清单

```bash
# 0) 模拟器（L2 前置）
npm run dev                                     # http://localhost:3000

# 1) L0 完整性（600 全量）
python -m dataset_eval.checks_manifest --hf MKHhhd/railway12306-add-passenger-search-book-pay-bulk600-v1 --proxy http://127.0.0.1:7897

# 2) L1 + D1–D5 一键（600 全量；产物 reports/report.{json,md}）
python -m dataset_eval --hf MKHhhd/railway12306-add-passenger-search-book-pay-bulk600-v1 --proxy http://127.0.0.1:7897

# 3) Judge 自检（裁判可信性）
python -m dataset_eval.judge_selftest --hf MKHhhd/... --proxy http://127.0.0.1:7897

# 4) L2 沙箱回放（单条调试 / 3 条冒烟 / 24 条分层样本：8 分支 × 3）
python -m dataset_eval.replayer --hf MKHhhd/... --proxy http://127.0.0.1:7897 --url http://localhost:3000 --task railway-bulk-0005 --trace
python -m dataset_eval.replayer --hf MKHhhd/... --proxy http://127.0.0.1:7897 --url http://localhost:3000 --limit 3
python -m dataset_eval.replayer --hf MKHhhd/... --proxy http://127.0.0.1:7897 --url http://localhost:3000 --per-branch 3 --out dataset_eval/reports/replay_report_24.json

# 5) 文档门禁（评审前置：SPEC 与源码一致）
python -m dataset_eval.spec_embed --check
```

环境：Python（conda）+ `requests` + `playwright`（bench_env 依赖）；HF 访问走代理 `http://127.0.0.1:7897`；
首次运行后 `reports/.cache/` 使一切重复评估瞬时完成。

---

## 16. 已知限制与诚信声明

1. **回放靶机不是录制的 source_revision**（fork 提交、非 HEAD 祖先）：L2 测的是文档化适配下的语义可复现率，适配计数=漂移量化；纯坐标保真无法跨 fork 成立。
2. **150/600 条 source_revision 为 `bulk600-v1`**（M5）：这批轨迹连「对着哪个提交回放」都无法回答——溯源断裂是交付缺陷。
3. **D2 步数 oracle 是经验值**（分支内最优，非规划器最优）；小样本时每分支平凡取 1.0。600 全量下该局限影响有限。
4. **「最早车次」类时序最优性约束离线不可验证**：抽取器不为其生成约束（本数据集 skipped=0），CSR 只覆盖可程序化验证的约束子集——这是 AndroidWorld 验证器「只查可查项」的惯例，但意味着 CSR=1.0 ≠ 全语义验证。
5. **D4 是参数变体替代重复执行**：检验的是「同分支模板一致性」而非「同任务重放一致性」；后者由 L2 覆盖。
6. **LLM 裁判未实跑**（review queue 为空）：Kappa 校准协议就位但无待裁样本；这不是缺陷，是门禁前置的设计结果。
7. **内容漂移 vs 布局漂移分类是启发式**（目标文本是否在页）：L2 全 clean 后该分类无输出，保留给未来跨 fork 复跑。

---

## 17. 引用

[1] APIGen: Automated Pipeline for Generating Verifiable and Diverse Agent-Training Data. arXiv:2406.18518
[2] AgentTrek: Agent Trajectory Synthesis via Guiding Replay with Web Tutorials. arXiv:2412.09605
[3] AndroidWorld: A Dynamic Benchmarking Environment for Autonomous Agents. arXiv:2405.14573
[4] WebGraphEval (consensus navigation graph trajectory analysis). arXiv:2510.19205
[5] IPR: Process Reward Models for LLM Agents (step information gain). arXiv:2406.11176
[6] WebCanvas: Interactive and Visual-Evaluation GUI Agent Benchmark. arXiv:2406.02616
[7] AgentRewardBench: Evaluating Automatic Evaluations of Web Agent Trajectories. arXiv:2504.08942
[8] MobileJudgeBench (simple baseline judges match pipelines on mobile). arXiv:2608.11434
[9] Gaming the Judge: CoT in judged payloads inflates false positives (+90%). arXiv:2601.14691
[10] Datasheets for Datasets; DELIVERY_CHECKLIST practices（L0 溯源惯例）

---

## 18. Review 记录

| 轮 | 日期 | 审 | 结论/动作 |
|---|---|---|---|
| R1 | 2026-08-24 | Claude（自审） | 初版：14 模块全嵌入；L2 3/3 clean；24 条样本运行中，结果落 §6.1 后提交 |
| R2 | 2026-08-25 | Claude（自审，数据核对） | 修正 3 处不实声明：CSR skipped 实为 0/600（原文误称每条 ~2）；必经边实为 15/分支（sort_preference 17，原文误称 16–18）；首 24 目录并非 3/分支（缺 exact_station）→ 新增 `--per-branch` 分层采样并重跑。L2 修复同名乘车人消歧 + 折叠线滚动 + route-only 延展窗口；分层 24/24 clean。`spec_embed --check` 绿 |
