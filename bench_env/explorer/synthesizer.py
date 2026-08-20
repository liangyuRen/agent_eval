"""
Reverse Task Synthesis (OS-Genesis inspired).

Reads explorer workflow output — trigger chains, state snapshots,
route transitions — and uses an LLM (DeepSeek / Qwen) to reverse-
synthesize task definitions with detailed review annotations.

Pipeline:
  1. Load all workflow.json + step state files from explorer output
  2. Extract per-step state deltas, route changes, trigger chains
  3. Construct a structured prompt for the LLM
  4. Parse LLM output into TaskDefinition dataclasses
  5. Write a detailed review report (MARKDOWN + JSON)
"""

from __future__ import annotations

import json
import logging
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

logger = logging.getLogger(__name__)


# ── Data types ──────────────────────────────────────────────────────────

@dataclass
class StepSummary:
    """Condensed view of one explorer step for LLM consumption."""
    step_index: int
    depth: int
    trigger_id: str
    route_before: str
    route_after: str
    changed_keys: list[str]
    state_snippet: dict[str, Any]  # key state fields, not full dump

    @classmethod
    def from_workflow_step(cls, step: dict, state: dict | None, app_id: str) -> "StepSummary":
        app_state = (state or {}).get("apps", {}).get(app_id, {}) if state else {}
        snippet = cls._extract_snippet(app_state)
        return cls(
            step_index=step.get("step_index", 0),
            depth=step.get("depth", 1),
            trigger_id=step.get("trigger_id", ""),
            route_before=step.get("route_before", ""),
            route_after=step.get("route_after", ""),
            changed_keys=step.get("changed_keys", []),
            state_snippet=snippet,
        )

    @staticmethod
    def _extract_snippet(app_state: dict) -> dict[str, Any]:
        """Extract compact, LLM-friendly state fields."""
        keys_of_interest = [
            "from", "to", "date", "isStudent", "isLoggedIn",
            "orders", "passengers", "invoiceHeaders", "invoiceEmail",
            "settings", "user", "studentVerify", "searchHistory",
            "notifications", "servicePhones", "userProfile",
        ]
        snippet: dict[str, Any] = {}
        for k in keys_of_interest:
            if k in app_state:
                v = app_state[k]
                if isinstance(v, list):
                    snippet[k] = f"[{len(v)} items]"
                elif isinstance(v, dict):
                    snippet[k] = f"{{{len(v)} keys}}"
                elif isinstance(v, bool):
                    snippet[k] = v
                elif isinstance(v, str) and len(v) > 80:
                    snippet[k] = v[:77] + "..."
                else:
                    snippet[k] = v
        return snippet


@dataclass
class VariantSummary:
    """Condensed view of one task variant for LLM consumption."""
    task_name: str
    variant_index: int
    instruction: str
    params: dict[str, Any]
    success: bool
    steps: list[StepSummary]
    criteria_checks: list[dict] = field(default_factory=list)
    criteria_total: int = 0
    criteria_passed: int = 0

    @classmethod
    def from_workflow(cls, wf: dict, steps_dir: Path, app_id: str) -> "VariantSummary":
        steps = []
        for s in wf.get("steps", []):
            state = None
            state_path = s.get("state_json", "")
            if state_path:
                sp = steps_dir / state_path
                if sp.exists():
                    try:
                        state = json.loads(sp.read_text(encoding="utf-8"))
                    except Exception:
                        pass
            steps.append(StepSummary.from_workflow_step(s, state, app_id))

        # Collect criteria checks from steps
        criteria_checks = []
        for s in wf.get("steps", []):
            for c in s.get("criteria_checks", []):
                if c not in criteria_checks:
                    criteria_checks.append(c)

        return cls(
            task_name=wf.get("task_name", ""),
            variant_index=wf.get("variant_index", 0),
            instruction=wf.get("instruction", ""),
            params=wf.get("params", {}),
            success=wf.get("success", False),
            steps=steps,
            criteria_checks=criteria_checks,
            criteria_total=wf.get("criteria_total", 0),
            criteria_passed=wf.get("criteria_passed", 0),
        )


@dataclass
class TaskDefinition:
    """Synthesized task definition ready for code generation."""
    task_name: str
    templates: list[str]
    criteria: dict[str, Any]
    optimal_paths: list[list[str]]
    difficulty: str  # L1 / L2 / L3 / L4
    capabilities: list[str]
    review: dict[str, str]  # detailed review fields


# ── Explorer data loader ─────────────────────────────────────────────────

def load_explorer_data(output_dir: Path, app_id: str = "") -> dict[str, list[VariantSummary]]:
    """Load all workflow data from an explorer output directory.

    Returns: {task_name: [VariantSummary, ...]}
    """
    workflows_dir = output_dir / "workflows"
    if not workflows_dir.exists():
        raise FileNotFoundError(f"No workflows/ in {output_dir}")

    if not app_id:
        manifest_path = output_dir / "manifest.json"
        if manifest_path.exists():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            app_id = manifest.get("app", "unknown")
        else:
            app_id = "unknown"

    tasks: dict[str, list[VariantSummary]] = {}

    for wf_path in sorted(workflows_dir.rglob("workflow.json")):
        try:
            wf = json.loads(wf_path.read_text(encoding="utf-8"))
            steps_dir = wf_path.parent / "steps"
            vs = VariantSummary.from_workflow(wf, steps_dir, app_id)
            tasks.setdefault(vs.task_name, []).append(vs)
        except Exception as e:
            logger.warning("Failed to load %s: %s", wf_path, e)

    logger.info(
        "Loaded %d tasks (%d variants total) from %s",
        len(tasks), sum(len(v) for v in tasks.values()), output_dir,
    )
    return tasks


# ── Route discovery ──────────────────────────────────────────────────────

def discover_routes(variants: list[VariantSummary]) -> list[str]:
    """Collect all unique routes visited across variants."""
    routes: set[str] = set()
    for v in variants:
        for s in v.steps:
            if s.route_before:
                routes.add(s.route_before)
            if s.route_after:
                routes.add(s.route_after)
    return sorted(routes)


def discover_triggers(variants: list[VariantSummary]) -> list[dict[str, Any]]:
    """Collect all unique triggers with their route transitions."""
    seen: set[str] = set()
    triggers: list[dict[str, Any]] = []
    for v in variants:
        for s in v.steps:
            key = f"{s.trigger_id}|{s.route_before}|{s.route_after}"
            if key not in seen:
                seen.add(key)
                triggers.append({
                    "trigger_id": s.trigger_id,
                    "route_before": s.route_before,
                    "route_after": s.route_after,
                    "depth": s.depth,
                })
    return triggers


# ── Prompt builder ───────────────────────────────────────────────────────

def build_synthesis_prompt(
    app_id: str,
    tasks: dict[str, list[VariantSummary]],
    target_task: str | None = None,
) -> list[dict[str, Any]]:
    """Build a structured prompt for task synthesis.

    If target_task is provided, only analyze that task in depth.
    Otherwise, provide a routing overview for new task discovery.
    """

    # Collect all routes and triggers across the exploration
    all_routes: set[str] = set()
    all_triggers: list[dict] = []
    seen_triggers: set[str] = set()

    for name, variants in tasks.items():
        if target_task and name != target_task:
            continue
        for v in variants:
            for s in v.steps:
                all_routes.add(s.route_before)
                all_routes.add(s.route_after)
                k = f"{s.trigger_id}|{s.route_before}→{s.route_after}"
                if k not in seen_triggers:
                    seen_triggers.add(k)
                    all_triggers.append({
                        "trigger": s.trigger_id,
                        "from": s.route_before,
                        "to": s.route_after,
                    })

    # Build the system prompt
    system = (
        "你是一个移动应用任务分析专家。你的工作是分析 GUI 自动化探索的数据，"
        "从中反向推导出有意义的测试任务定义。\n\n"
        "你需要为每个发现的任务输出以下内容：\n"
        "1. task_name: 英文类名，例如 OpenInvoice, CheckPassengerCount\n"
        "2. templates: 中文任务描述模板列表（至少 2 个），用 {param} 表示参数\n"
        "3. criteria: 验证条件，包括 route 检查和 state 字段检查\n"
        "4. optimal_paths: 完成任务的触发器序列\n"
        "5. difficulty: L1(单步导航) / L2(多步导航) / L3(需要数据操作)\n"
        "6. capabilities: 所需能力 [nav, extract, operate, settings, edit]\n"
        "7. review: 详细分析，包括任务目的、路径选择理由、边界情况、状态依赖\n\n"
        "输出格式：用 ```json 代码块包裹，每个任务一个 JSON 对象。"
    )

    # Build the user prompt with exploration data
    user_lines = [
        f"## App: {app_id}",
        "",
        "## 已发现的路由 (Routes)",
    ]
    for r in sorted(all_routes):
        user_lines.append(f"  - {r}")

    user_lines.append("")
    user_lines.append("## 已发现的触发器转换 (Trigger → Route transitions)")
    for t in all_triggers:
        user_lines.append(f"  {t['trigger']}: {t['from']} → {t['to']}")

    # Add existing task info
    if target_task:
        user_lines.append("")
        user_lines.append(f"## 重点分析任务: {target_task}")
        variants = tasks.get(target_task, [])
    else:
        user_lines.append("")
        user_lines.append("## 已有任务及其变体")
        variants = []
        for name, vs in tasks.items():
            variants.extend(vs)

    for v in variants:
        user_lines.append(f"\n### {v.task_name} (variant_{v.variant_index:02d})")
        user_lines.append(f"指令: {v.instruction}")
        user_lines.append(f"参数: {json.dumps(v.params, ensure_ascii=False)}")
        user_lines.append(f"成功: {v.success}")
        user_lines.append(f"criteria: {v.criteria_passed}/{v.criteria_total} passed")

        if v.criteria_checks:
            user_lines.append("现有校验条件:")
            for c in v.criteria_checks:
                user_lines.append(
                    f"  - {c.get('field')}: expected={c.get('expected')}, "
                    f"actual={c.get('actual')}, passed={c.get('passed')}"
                )

        user_lines.append("步骤轨迹:")
        for s in v.steps:
            depth_mark = "  " * (s.depth - 1) + "└─"
            user_lines.append(
                f"  {depth_mark} step{s.step_index} [{s.trigger_id}] "
                f"{s.route_before} → {s.route_after}"
            )
            if s.changed_keys:
                user_lines.append(f"       changed: {', '.join(s.changed_keys[:5])}")
            if s.state_snippet:
                snippet_str = json.dumps(s.state_snippet, ensure_ascii=False)
                if len(snippet_str) > 200:
                    snippet_str = snippet_str[:197] + "..."
                user_lines.append(f"       state: {snippet_str}")

    user_lines.append("")
    user_lines.append("---")
    user_lines.append("请根据以上探索数据，分析并生成任务定义。")
    if target_task:
        user_lines.append(f"重点分析 {target_task}，但也可以根据路由图发现新的潜在任务。")
    else:
        user_lines.append("请从路由图中发现所有有意义的测试任务，并为每个任务提供完整的定义。")
    user_lines.append("")
    user_lines.append("注意事项：")
    user_lines.append("1. 任务应该覆盖不同的路由路径，确保测试多样性")
    user_lines.append("2. criteria 应该检查 route（导航到正确页面）和关键 state 字段")
    user_lines.append("3. 对于需要数据操作的任务（填表、修改设置），optimal_paths 只记录导航路径")
    user_lines.append("4. review 字段必须详尽，包括：任务测试什么能力、为什么选择这条路径、可能失败的边界情况等")

    return [
        {"role": "system", "content": system},
        {"role": "user", "content": "\n".join(user_lines)},
    ]


# ── Response parser ─────────────────────────────────────────────────────

def parse_synthesis_response(response: str) -> list[TaskDefinition]:
    """Parse LLM response into TaskDefinition objects."""
    import re

    # Extract JSON blocks from response
    json_blocks = re.findall(r'```(?:json)?\s*([\s\S]*?)```', response, re.IGNORECASE)
    if not json_blocks:
        # Try to find bare JSON objects
        json_blocks = [response]

    tasks: list[TaskDefinition] = []

    for block in json_blocks:
        # May contain a single object or a JSON array
        try:
            data = json.loads(block.strip())
        except json.JSONDecodeError:
            # Try to extract individual JSON objects
            depth = 0
            start = -1
            for i, c in enumerate(block):
                if c == '{':
                    if depth == 0:
                        start = i
                    depth += 1
                elif c == '}':
                    depth -= 1
                    if depth == 0 and start >= 0:
                        try:
                            obj = json.loads(block[start:i+1])
                            data = obj  # last one wins, but we'll handle arrays
                        except json.JSONDecodeError:
                            pass
            if 'data' not in dir():
                logger.warning("Failed to parse any JSON from response")
                continue

        if isinstance(data, list):
            for item in data:
                td = _dict_to_taskdef(item)
                if td:
                    tasks.append(td)
        elif isinstance(data, dict):
            td = _dict_to_taskdef(data)
            if td:
                tasks.append(td)

    return tasks


def _dict_to_taskdef(d: dict) -> TaskDefinition | None:
    """Convert a parsed dict to TaskDefinition."""
    required = ["task_name", "templates", "criteria", "optimal_paths"]
    for k in required:
        if k not in d:
            logger.warning("Missing required field '%s' in task definition", k)
            return None

    return TaskDefinition(
        task_name=d["task_name"],
        templates=d.get("templates", []),
        criteria=d.get("criteria", {}),
        optimal_paths=d.get("optimal_paths", []),
        difficulty=d.get("difficulty", "L2"),
        capabilities=d.get("capabilities", ["nav"]),
        review=d.get("review", {}),
    )


# ── Review report writer ────────────────────────────────────────────────

def write_review_report(
    tasks: dict[str, list[VariantSummary]],
    synthesized: list[TaskDefinition],
    app_id: str,
    output_dir: Path,
    prompt: str = "",
    response: str = "",
) -> Path:
    """Write a detailed review MARKDOWN + JSON report."""

    output_dir.mkdir(parents=True, exist_ok=True)

    # ── MARKDOWN report ──
    md_lines = [
        f"# Task Synthesis Review: {app_id}",
        "",
        f"**Generated from:** {len(tasks)} explored tasks, "
        f"{sum(len(v) for v in tasks.values())} variants",
        f"**Synthesized tasks:** {len(synthesized)}",
        "",
        "---",
        "",
        "## 1. Exploration Coverage",
        "",
        "### Routes Discovered",
    ]

    all_routes = set()
    for variants in tasks.values():
        for v in variants:
            for s in v.steps:
                all_routes.add(s.route_before)
                all_routes.add(s.route_after)

    for r in sorted(all_routes):
        md_lines.append(f"- `{r}`")

    md_lines.extend([
        "",
        "### Trigger Transitions",
        "",
        "| Trigger | From | To |",
        "|---------|------|----|",
    ])

    seen = set()
    for variants in tasks.values():
        for v in variants:
            for s in v.steps:
                k = f"{s.trigger_id}|{s.route_before}|{s.route_after}"
                if k not in seen:
                    seen.add(k)
                    md_lines.append(
                        f"| `{s.trigger_id}` | `{s.route_before}` | `{s.route_after}` |"
                    )

    md_lines.extend([
        "",
        "---",
        "",
        "## 2. Explored Tasks Summary",
    ])

    for name, variants in tasks.items():
        md_lines.extend([
            f"### {name} ({len(variants)} variants)",
            "",
            "| Variant | Params | Steps | Criteria | Success |",
            "|---------|--------|-------|----------|---------|",
        ])
        for v in variants:
            params_str = ", ".join(f"{k}={v.params[k]}" for k in sorted(v.params))
            md_lines.append(
                f"| {v.variant_index} | {params_str[:60]} | {len(v.steps)} | "
                f"{v.criteria_passed}/{v.criteria_total} | {v.success} |"
            )

        # Detail for each variant
        for v in variants:
            md_lines.extend([
                "",
                f"#### Variant {v.variant_index}: {v.instruction}",
                "",
                "| Step | Depth | Trigger | Route Change | State Changes |",
                "|------|-------|---------|-------------|---------------|",
            ])
            for s in v.steps:
                route_change = f"`{s.route_before}` → `{s.route_after}`"
                changes = ", ".join(s.changed_keys[:4]) if s.changed_keys else "—"
                md_lines.append(
                    f"| {s.step_index} | {s.depth} | `{s.trigger_id}` | "
                    f"{route_change} | {changes[:80]} |"
                )

    md_lines.extend([
        "",
        "---",
        "",
        "## 3. Synthesized Task Definitions",
    ])

    for st in synthesized:
        md_lines.extend([
            f"### {st.task_name}",
            "",
            f"- **Difficulty:** {st.difficulty}",
            f"- **Capabilities:** {', '.join(st.capabilities)}",
            "",
            "**Templates:**",
        ])
        for t in st.templates:
            md_lines.append(f"- {t}")

        md_lines.extend([
            "",
            "**Criteria:**",
            "```json",
            json.dumps(st.criteria, ensure_ascii=False, indent=2),
            "```",
            "",
            "**Optimal Paths:**",
            "```json",
            json.dumps(st.optimal_paths, ensure_ascii=False, indent=2),
            "```",
            "",
            "**Review:**",
        ])
        for review_key, review_val in st.review.items():
            md_lines.append(f"- **{review_key}:** {review_val}")

        md_lines.append("")

    md_lines.extend([
        "---",
        "",
        "## 4. Code Generation Template",
        "",
        "Below is the Python code template for each synthesized task.",
        "",
    ])

    for st in synthesized:
        code = _generate_task_code(st)
        md_lines.extend([
            f"### {st.task_name}",
            "",
            "```python",
            code,
            "```",
            "",
        ])

    # Write MARKDOWN
    report_md = output_dir / "synthesis_review.md"
    report_md.write_text("\n".join(md_lines), encoding="utf-8")

    # ── JSON report ──
    json_report = {
        "app_id": app_id,
        "explored_tasks": {
            name: [
                {
                    "variant_index": v.variant_index,
                    "instruction": v.instruction,
                    "params": v.params,
                    "success": v.success,
                    "steps_count": len(v.steps),
                    "criteria_passed": v.criteria_passed,
                    "criteria_total": v.criteria_total,
                }
                for v in variants
            ]
            for name, variants in tasks.items()
        },
        "routes_discovered": sorted(all_routes),
        "triggers_discovered": [
            {"trigger": t["trigger"], "from": t["from"], "to": t["to"]}
            for t in [{"trigger": s.trigger_id, "from": s.route_before, "to": s.route_after}
                      for variants in tasks.values()
                      for v in variants for s in v.steps]
        ],
        "synthesized_tasks": [
            {
                "task_name": st.task_name,
                "templates": st.templates,
                "criteria": st.criteria,
                "optimal_paths": st.optimal_paths,
                "difficulty": st.difficulty,
                "capabilities": st.capabilities,
                "review": st.review,
            }
            for st in synthesized
        ],
        "prompt": prompt[:500] + "..." if len(prompt) > 500 else prompt,
        "response": response[:500] + "..." if len(response) > 500 else response,
    }
    report_json = output_dir / "synthesis_review.json"
    report_json.write_text(json.dumps(json_report, ensure_ascii=False, indent=2), encoding="utf-8")

    logger.info("Review report written to %s", report_md)
    logger.info("JSON report written to %s", report_json)
    return report_md


def _generate_task_code(st: TaskDefinition) -> str:
    """Generate a Python task class definition from synthesized task."""
    criteria_str = json.dumps(st.criteria, ensure_ascii=False, indent=8)
    optimal_str = json.dumps(st.optimal_paths, ensure_ascii=False)
    templates_str = json.dumps(st.templates, ensure_ascii=False, indent=8)

    lines = [
        "from bench_env.task.common_tasks import CriteriaTask",
        "",
        "",
        f"class {st.task_name}(CriteriaTask):",
    ]

    # Docstring from review
    purpose = st.review.get("what_this_task_tests", st.templates[0] if st.templates else "")
    lines.append(f'    """{purpose}"""')
    lines.append("")

    lines.append('    apps = ["railway12306"]')
    lines.append(f'    templates = {templates_str}')
    lines.append("")

    # Parameters from templates
    params = _extract_params_from_templates(st.templates)
    if params:
        lines.append("    parameters = {")
        for p in params:
            lines.append(f'        "{p}": {{"type": "string", "default": "TODO"}},')
        lines.append("    }")
        lines.append("")

    lines.append(f'    difficulty = "{st.difficulty}"')
    lines.append(f'    capabilities = {json.dumps(st.capabilities)}')
    lines.append(f"    optimal_paths = {optimal_str}")
    lines.append(f"    criteria = {criteria_str}")

    return "\n".join(lines)


def _extract_params_from_templates(templates: list[str]) -> list[str]:
    """Extract {param_name} placeholders from templates."""
    import re
    params: set[str] = set()
    for t in templates:
        params.update(re.findall(r'\{(\w+)\}', t))
    return sorted(params)


# ── Main entry point ────────────────────────────────────────────────────

class TaskSynthesizer:
    """Orchestrates the full reverse task synthesis pipeline."""

    def __init__(self, llm_client, app_id: str = "railway12306"):
        """
        Args:
            llm_client: An LLMClient-compatible instance (DeepSeek, Qwen, etc.)
            app_id: App identifier
        """
        self.llm = llm_client
        self.app_id = app_id

    def run(
        self,
        explorer_output: Path,
        synthesis_output: Path | None = None,
        target_task: str | None = None,
        verbose: bool = True,
    ) -> tuple[list[TaskDefinition], Path]:
        """Run the full synthesis pipeline.

        Args:
            explorer_output: Path to explorer output directory
            synthesis_output: Where to write the review report
            target_task: Focus on a specific task (None = all tasks)
            verbose: Print progress

        Returns:
            (synthesized tasks, path to review report)
        """
        # 1. Load exploration data
        tasks = load_explorer_data(explorer_output, self.app_id)
        if not tasks:
            raise ValueError(f"No workflow data found in {explorer_output}")

        if verbose:
            print(f"\n{'='*60}")
            print(f"  Task Synthesizer: {self.app_id}")
            print(f"  Source: {explorer_output}")
            print(f"  Explored tasks: {len(tasks)}")
            print(f"  Total variants: {sum(len(v) for v in tasks.values())}")
            print(f"{'='*60}\n")

        # 2. Build prompt
        prompt = build_synthesis_prompt(self.app_id, tasks, target_task)
        prompt_text = prompt[1]["content"] if len(prompt) > 1 else ""

        if verbose:
            prompt_len = len(prompt_text)
            print(f"Prompt size: {prompt_len} chars (~{prompt_len//4} tokens)")
            print("Sending to LLM...")

        # 3. Call LLM
        try:
            result = self.llm.chat(messages=prompt)
            response = result.content if hasattr(result, "content") else str(result)
        except Exception as e:
            logger.error("LLM call failed: %s", e)
            raise

        if verbose:
            print(f"Response: {len(response)} chars")
            print(response[:500] + "..." if len(response) > 500 else response)
            print()

        # 4. Parse response
        synthesized = parse_synthesis_response(response)

        if verbose:
            print(f"Synthesized {len(synthesized)} task definitions:")
            for st in synthesized:
                print(f"  - {st.task_name} ({st.difficulty}): {len(st.templates)} templates")

        # 5. Write review report
        output_dir = synthesis_output or (explorer_output / "synthesis")
        report_path = write_review_report(
            tasks, synthesized, self.app_id, output_dir,
            prompt=prompt_text, response=response,
        )

        return synthesized, report_path


# ── CLI ──────────────────────────────────────────────────────────────────

def main():
    import argparse

    parser = argparse.ArgumentParser(
        description="Reverse Task Synthesis — generate task definitions from explorer data",
    )
    parser.add_argument(
        "explorer_output",
        help="Path to explorer output directory (contains workflows/)",
    )
    parser.add_argument(
        "--output", "-o",
        help="Output directory for synthesis report",
    )
    parser.add_argument(
        "--target-task",
        help="Focus synthesis on a specific task",
    )
    parser.add_argument(
        "--model-name", default="qwen-max",
        help="LLM model name (default: qwen-max)",
    )
    parser.add_argument(
        "--model-base-url", default="https://dashscope.aliyuncs.com/compatible-mode/v1",
        help="LLM API base URL",
    )
    parser.add_argument(
        "--model-api-key", default="",
        help="LLM API key",
    )

    args = parser.parse_args()

    output_dir = Path(args.explorer_output)
    if not output_dir.exists():
        print(f"ERROR: {output_dir} does not exist")
        sys.exit(1)

    # Setup LLM
    from bench_env.llm.openai_chat import LLMClient

    api_key = args.model_api_key
    if not api_key:
        api_key = _load_api_key("DEEPSEEK_API_KEY")
    if not api_key:
        api_key = _load_api_key("VITE_AI_API_KEY")  # fallback to Qwen key

    if not api_key:
        print("ERROR: No API key found. Set --model-api-key or DEEPSEEK_API_KEY env var.")
        sys.exit(1)

    llm = LLMClient(
        base_url=args.model_base_url,
        api_key=api_key,
        model=args.model_name,
    )

    synthesizer = TaskSynthesizer(llm)
    tasks, report = synthesizer.run(
        output_dir,
        synthesis_output=Path(args.output) if args.output else None,
        target_task=args.target_task,
    )

    print(f"\nReport: {report}")
    print("Done.")


def _load_api_key(env_var: str) -> str:
    """Load API key from environment or .env.local."""
    import os
    key = os.environ.get(env_var, "")
    if key:
        return key
    env_path = Path(".env.local")
    if env_path.exists():
        for line in env_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line.startswith(env_var + "=") or line.startswith(env_var.upper() + "="):
                return line.split("=", 1)[1].strip()
    return ""


if __name__ == "__main__":
    main()
