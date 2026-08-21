# dataset_eval — Offline Five-Dimension Quality Evaluation for Agent Trajectory Datasets

Evaluates mobile-GUI-agent trajectory datasets (the MKHhhd HuggingFace family and
any directory with the same layout) **without downloading the multi-GB zip**:
the HF-hosted zip is read through HTTP Range requests (central directory +
per-file slices, with a local cache), so a full 600-trajectory / 3.1 GB dataset
costs ~20 MB of transfer.

The evaluation implements the **L3 semantic assessment tier** of the project SOW
(端侧大模型高质量 Agent 训练数据合成技术, Phase 3 "质量验证体系"), grounded in
published practice. L1 (format) is included too; the missing L2 (sandbox replay)
requires the simulator source at each trajectory's `meta.source_revision`.

## Usage

```bash
# from the repo root
python -m dataset_eval --hf MKHhhd/railway12306-add-passenger-search-book-pay-bulk600-v1 \
    --proxy http://127.0.0.1:7897          # full run (proxy optional)

python -m dataset_eval --hf MKHhhd/... --limit 5        # smoke test
python -m dataset_eval --hf MKHhhd/... --sample 100     # seeded random sample
python -m dataset_eval --local /path/to/unpacked_root   # same layout on disk
python -m dataset_eval --hf MKHhhd/... --judge --judge-models gpt-4o,qwen-max   # optional LLM judge
```

Output lands in `dataset_eval/reports/`: `report.md` (gates + per-branch tables)
and `report.json` (full per-task detail, review queue). HTTP caches live under
`reports/.cache/` (delete to re-fetch).

## Checks and their industry provenance

| Stage | Check | Method and reference |
|---|---|---|
| L1 | Format rule engine (7 rules: parseable JSON, required fields, step_idx contiguity, action-type whitelist + click point validity, screenshot ref, finish/terminal, execution flags) | APIGen's deterministic first validation tier [arXiv:2406.18518]; SOW §3.1 |
| D1 | **Constraint Satisfaction Rate** — decompose the instruction into atomic constraints (entities via regex, dates, seat fallback chains), verify each against `final_state.json`; un verifiable ones are *skipped*, not failed | CSR replaces binary success (SOW L3); verifier style from AndroidWorld's programmatic final-state checks [arXiv:2405.14573] |
| D1+ | Static replay proxy — cross-check `final_state.json` against the last recorded `state_observation` (new passenger persisted, order present, route consistent) | SOW Phase-3 feasibility downgrade "方案B: 动作序列一致性校验替代回放" |
| D2 | **Step/path efficiency** — consensus navigation graph built from all trajectories; BFS shortest transition path vs actual; empirical step oracle = min steps among successful same-branch trajectories; gate ratio ≤ 1.5 | WebGraphEval trajectory-graph analysis [arXiv:2510.19205]; SOW §3.3 |
| D3 | **Redundancy** — no-op steps (identical screenshot sha256 AND deep-equal app state AND non-terminal) plus immediate route backtracks A→B→A; gate ratio < 30% | Zero-cost information-gain proxy for IPR step rewards [arXiv:2406.11176]; screenshot hashes from the dataset's own audit report |
| D4 | **Path stability** — per branch, normalized Levenshtein distance of route sequences against the medoid; stability = 1 − mean NED; outliers flagged beyond mean+2σ (min 0.5) | WebGraphEval multi-agent consensus / SOW 路径稳定性; the dataset's 75-per-branch design replaces repeated execution |
| D5 | **Critical steps** — must-pass transitions (route edges in ≥95% of successful trajectories) and irreversible steps (state diff creates persistent passenger/order) | WebCanvas key-node evaluation [arXiv:2406.02616]; AgentPRM critical decision points (proxy) |
| JJ | **LLM judge** (optional) — simple-baseline judge over instruction + sampled screenshots + action list; majority vote over models; Cohen's kappa calibration hook | MobileJudgeBench [arXiv:2608.11434] (simple judge ≥ elaborate pipelines; backbone is the driver); **payload deliberately excludes the trajectory's own observation/thought** — Gaming-the-Judge [arXiv:2601.14691] showed CoT inflates judge false positives up to +90% |

## Report interpretation

- `gates` — SOW quantitative targets (L1 pass ≥ 99%, step ratio ≤ 1.5, redundancy < 30%).
- `csr.per_branch_mean` — task-completion quality per parameter branch.
- `review_queue` — trajectories violating any gate; the entry point for the
  LLM-judge / human calibration stage (AgentRewardBench methodology, Kappa > 0.8 gate).
- `critical_steps` — per branch: must-pass transitions and irreversible actions;
  directly reusable as reward-shaping keypoints or curriculum anchors.

## Known limitations

- Step-efficiency oracle is empirical (best observed in-branch), not a true
  planner-optimal path; with small `--limit` samples every branch trivially
  gets ratio 1.0.
- `mean_route_efficiency` (BFS shortest / actual transitions) is depressed by
  hub-and-spoke navigation: the consensus graph contains shortcut edges between
  hub pages that no single trajectory walks directly, so treat it as a
  distribution-shape signal, not a gate. The step-level ratio is the one the
  SOW gate (≤ 1.5) applies to.
- "Earliest train" style constraints cannot be verified offline (the full
  timetable is not in the recorded state) — reported as skipped, keeping CSR
  honest rather than guessing.
- L2 sandbox replay is out of scope here: it needs the simulator source at
  `meta.source_revision` (not in this repository). The CLI's `--local` mode
  accepts an unpacked dataset for offline machines.
