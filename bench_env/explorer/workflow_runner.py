"""
Task-driven workflow explorer.

Executes task optimal_paths trigger sequences in the browser,
capturing screenshots + JSON state at each meaningful step.
Supports parameter variation for scenario generalization.

With --max-depth N (N > 0), after reaching the task destination,
the explorer performs recursive DFS: enumerate all visible triggers,
click each one, capture the new state, recurse (up to max_depth),
then navigate back. State dedup via route+state hash avoids cycles.

This follows the DroidBot / APE industry pattern: depth-first
state-space exploration with configurable depth bound.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import time
from dataclasses import dataclass, field
from itertools import product
from pathlib import Path
from typing import Any, Optional

from playwright.async_api import async_playwright, Browser, BrowserContext, Page

from bench_env.task.registry import TaskRegistry
from bench_env.task.base import BaseTask
from bench_env.env.base import Observation
from bench_env.task.judge import JudgeInput

logger = logging.getLogger(__name__)


# ---- config ----

@dataclass
class WorkflowConfig:
    env_url: str = "http://localhost:3000"
    app_id: str = ""
    output_dir: Path = Path("explorer_output")
    headless: bool = False
    delay_after_click: float = 0.5
    click_timeout_ms: int = 5000
    max_variants_per_task: int = 20
    max_depth: int = 0  # 0 = only optimal_paths; N>0 = DFS explore N levels deeper
    suite: str = ""


# ---- data ----

@dataclass
class StepSnapshot:
    step_index: int
    trigger_id: str
    node_id: str
    route_path: str
    screenshot_path: str
    state_path: str
    state_hash: str
    route_before: str = ""
    route_after: str = ""
    changed_keys: list[str] = field(default_factory=list)
    depth: int = 0
    trigger_chain: list[str] = field(default_factory=list)
    criteria_checks: list[dict] = field(default_factory=list)
    criteria_passed: bool = True

    def to_dict(self) -> dict:
        return {
            "step_index": self.step_index,
            "trigger_id": self.trigger_id,
            "node_id": self.node_id,
            "route_path": self.route_path,
            "route_before": self.route_before,
            "route_after": self.route_after,
            "screenshot": self.screenshot_path,
            "state_json": self.state_path,
            "state_hash": self.state_hash,
            "changed_keys": self.changed_keys,
            "depth": self.depth,
            "trigger_chain": self.trigger_chain,
            "criteria_checks": self.criteria_checks,
            "criteria_passed": self.criteria_passed,
        }

    @staticmethod
    def _diff_keys(before: dict | None, after: dict | None, prefix: str = "") -> list[str]:
        """Find top-level keys that changed between two state dicts."""
        if not before or not after:
            return []
        changed = []
        all_keys = set(before.keys()) | set(after.keys())
        for k in sorted(all_keys):
            full = f"{prefix}.{k}" if prefix else k
            bv = before.get(k)
            av = after.get(k)
            if type(bv) != type(av):
                changed.append(full)
            elif isinstance(bv, dict) and isinstance(av, dict):
                changed.extend(StepSnapshot._diff_keys(bv, av, full))
            elif bv != av:
                changed.append(full)
        return changed


@dataclass
class WorkflowVariant:
    task_name: str
    variant_index: int
    params: dict[str, Any]
    instruction: str
    steps: list[StepSnapshot] = field(default_factory=list)
    success: bool = True
    error: str = ""
    criteria_total: int = 0
    criteria_passed: int = 0

    def to_dict(self) -> dict:
        return {
            "task_name": self.task_name,
            "variant_index": self.variant_index,
            "params": self.params,
            "instruction": self.instruction,
            "success": self.success,
            "error": self.error,
            "criteria_total": self.criteria_total,
            "criteria_passed": self.criteria_passed,
            "steps": [s.to_dict() for s in self.steps],
        }


# ---- parameter enumerator ----

def enumerate_param_combinations(
    task_cls: type[BaseTask],
    max_variants: int = 20,
) -> list[dict[str, Any]]:
    """Enumerate meaningful parameter combinations for a task class.

    Only enumerates enum/bool params (finite domains). Params with
    samplers or sources use defaults only.
    """
    params_schema = getattr(task_cls, "parameters", {}) or {}
    if not params_schema:
        return [{}]

    # Separate params into enumerable (enum/bool) and fixed (default-only)
    enumerable: dict[str, list[Any]] = {}
    fixed: dict[str, Any] = {}

    for key, schema in params_schema.items():
        # Skip internal/meta params (prefixed with _)
        if key.startswith("_"):
            continue

        t = str(schema.get("type", "")).strip().lower()

        if t == "enum":
            values = schema.get("values")
            if isinstance(values, dict):
                enumerable[key] = list(values.values())
            elif isinstance(values, list) and len(values) > 1:
                enumerable[key] = list(values)
            else:
                default = schema.get("default")
                fixed[key] = default() if callable(default) else default
        elif t == "bool":
            enumerable[key] = [True, False]
        else:
            # Has sampler/source → use default only
            default = schema.get("default")
            fixed[key] = default() if callable(default) else default

    if not enumerable:
        return [fixed]

    # Generate combinations, capped at max_variants
    keys = list(enumerable.keys())
    values_lists = [enumerable[k] for k in keys]

    total = 1
    for v in values_lists:
        total *= len(v)

    combinations = []
    for combo in product(*values_lists):
        if len(combinations) >= max_variants:
            break
        params = dict(fixed)
        for k, v in zip(keys, combo):
            params[k] = v
        combinations.append(params)

    return combinations


def render_instruction(task_cls: type[BaseTask], params: dict[str, Any]) -> str:
    """Render the task template with parameter values, using display formatters."""
    templates = getattr(task_cls, "templates", [])
    if not templates:
        return task_cls.__name__
    tpl = templates[0]

    # Build display params: for enums with {display: value} mappings, use display text
    params_schema = getattr(task_cls, "parameters", {}) or {}
    display_params: dict[str, Any] = {}
    for k, v in params.items():
        schema = params_schema.get(k, {})
        values = schema.get("values")
        if isinstance(values, dict):
            # Reverse lookup: value → display key
            for display_k, display_v in values.items():
                if display_v == v:
                    display_params[k] = display_k
                    break
            else:
                display_params[k] = v
        elif isinstance(v, bool) and isinstance(values, dict):
            # bool with display mapping
            for display_k, display_v in values.items():
                if display_v == v:
                    display_params[k] = display_k
                    break
            else:
                display_params[k] = "开启" if v else "关闭"
        else:
            display_params[k] = v

    try:
        return tpl.format(**display_params)
    except KeyError:
        return tpl


# ---- workflow runner ----

class WorkflowRunner:
    """Executes task optimal_paths and captures screenshots + state at each step."""

    def __init__(self, config: WorkflowConfig):
        self.cfg = config
        self._variants: list[WorkflowVariant] = []
        self._page: Optional[Page] = None
        self._context: Optional[BrowserContext] = None
        self._browser: Optional[Browser] = None
        self._pw = None

    # ---- lifecycle ----

    async def start(self):
        self._pw = await async_playwright().start()
        self._browser = await self._pw.chromium.launch(
            headless=self.cfg.headless,
            args=["--ignore-certificate-errors"],
        )
        self._context = await self._browser.new_context(
            viewport={"width": 360, "height": 800},
            device_scale_factor=3,
            is_mobile=True,
            has_touch=True,
            ignore_https_errors=True,
        )
        self._page = await self._context.new_page()
        await self._page.goto(self.cfg.env_url, wait_until="domcontentloaded")
        await self._wait_ready()

    async def close(self):
        for obj in [self._page, self._context, self._browser]:
            if obj:
                try:
                    await obj.close()
                except Exception:
                    pass
        if self._pw:
            try:
                await self._pw.stop()
            except Exception:
                pass

    async def _wait_ready(self, timeout_ms: int = 30000):
        await self._page.wait_for_function(
            "() => Boolean(window.__SIM__ && typeof window.__SIM__.getState === 'function')",
            timeout=timeout_ms,
        )
        await self._page.wait_for_function(
            "() => Boolean(window.__OS__?.openApp)",
            timeout=timeout_ms,
        )

    # ---- helpers ----

    async def _go_home(self):
        await self._page.evaluate("() => { window.__OS__?.goHome?.(); }")
        await asyncio.sleep(0.3)

    async def _close_app(self):
        """Close the app to fully reset its task stack."""
        await self._page.evaluate(
            "(id) => { window.__OS__?.closeApp?.(id); }",
            self.cfg.app_id,
        )
        await asyncio.sleep(0.3)

    async def _reset_state(self):
        """Reset all simulator state for a clean slate."""
        await self._page.evaluate(
            "() => { window.__SIM__?.resetState?.(); }"
        )
        await asyncio.sleep(0.5)

    async def _open_app(self):
        await self._page.evaluate(
            "(id) => { window.__OS__?.openApp?.(id); }",
            self.cfg.app_id,
        )
        await asyncio.sleep(0.8)

    async def _back(self):
        await self._page.evaluate("() => { window.__OS__?.handleBack?.(); }")
        await asyncio.sleep(0.4)

    async def _scan_triggers(self) -> list[dict]:
        """Return all visible [data-trigger] elements on current page."""
        return await self._page.evaluate("""() => {
            const els = document.querySelectorAll('[data-trigger]');
            return Array.from(els)
                .filter(el => el.offsetParent !== null)
                .map(el => ({
                    id: el.getAttribute('data-trigger'),
                    text: (el.textContent || '').trim().substring(0, 60),
                }));
        }""")

    async def _get_route(self) -> dict:
        try:
            return await self._page.evaluate(
                "() => window.__OS__?.getAppRoute?.() || {}"
            )
        except Exception:
            return {}

    async def _screenshot_bytes(self) -> bytes:
        return await self._page.screenshot(type="jpeg", quality=80)

    async def _get_state(self) -> dict:
        try:
            result = await self._page.evaluate(
                """() => {
                    const s = window.__SIM__?.getState?.();
                    if (!s) return null;
                    return JSON.parse(JSON.stringify(s, (k, v) => {
                        if (typeof v === 'function' || typeof v === 'symbol') return undefined;
                        if (v instanceof Node || v instanceof Window) return undefined;
                        return v;
                    }));
                }"""
            )
            return result or {}
        except Exception as e:
            logger.warning(f"getState failed: {e}")
            return {}

    def _hash_state(self, state: dict, route: dict) -> str:
        apps = state.get("apps", {})
        app_state = apps.get(self.cfg.app_id, {})
        payload = json.dumps(
            {"app": app_state, "route_path": route.get("path", ""), "app_id": route.get("app", "")},
            sort_keys=True, default=str,
        )
        return hashlib.sha256(payload.encode()).hexdigest()[:16]

    async def _click_trigger(self, trigger_id: str) -> bool:
        """Click a [data-trigger] element. Returns True if successful."""
        # Overscroll-based triggers need gesture simulation, not a click
        if trigger_id == "home.allApps":
            return await self._trigger_overscroll(trigger_id)

        try:
            el = await self._page.query_selector(f'[data-trigger="{trigger_id}"]')
            if not el:
                logger.warning("  trigger not found in DOM: %s", trigger_id)
                return False
            await el.click(timeout=self.cfg.click_timeout_ms)
            await asyncio.sleep(self.cfg.delay_after_click)
            return True
        except Exception as e:
            logger.warning("  click failed for %s: %s", trigger_id, e)
            return False

    async def _trigger_overscroll(self, trigger_id: str) -> bool:
        """Simulate overscroll gesture for triggers like home.allApps.

        Finds the horizontally-scrollable container that hosts the
        overscroll panel, scrolls to the end, and dispatches mouseup
        to trigger the overscroll navigation handler.
        """
        try:
            result = await self._page.evaluate("""(triggerId) => {
                const panel = document.querySelector('[data-trigger="' + triggerId + '"]');
                if (!panel) return { ok: false, error: 'panel not found' };

                // The overscroll panel is inside a flex container with overflow-x-auto
                const container = panel.closest('.overflow-x-auto');
                if (!container) return { ok: false, error: 'scroll container not found' };

                const maxScroll = container.scrollWidth - container.clientWidth;
                container.scrollLeft = maxScroll;

                // Dispatch mouseup so the container's onMouseUp handler fires
                container.dispatchEvent(new MouseEvent('mouseup', { bubbles: true }));

                return { ok: true, maxScroll: maxScroll };
            }""", trigger_id)

            if not result.get("ok"):
                logger.warning("  overscroll failed: %s", result.get("error", "unknown"))
                return False

            logger.debug("  overscroll: scrolled to %dpx", result.get("maxScroll", 0))
            await asyncio.sleep(self.cfg.delay_after_click)
            return True
        except Exception as e:
            logger.warning("  overscroll failed for %s: %s", trigger_id, e)
            return False

    # ---- criteria checking ----

    @staticmethod
    def _check_criteria(
        task: BaseTask,
        init_state: dict,
        init_route: dict,
        step_state: dict,
        step_route: dict,
    ) -> tuple[list[dict], bool]:
        """Run task criteria checks against a captured step's state.

        Returns (checks_list, all_passed).
        """
        init_obs = Observation(state=init_state, route=init_route)
        last_obs = Observation(state=step_state, route=step_route)
        judge_input = JudgeInput(init_obs=init_obs, last_obs=last_obs)

        try:
            checks = task.check_goals(judge_input)
        except Exception as e:
            logger.warning("  criteria check error: %s", e)
            return [{"field": "_error", "expected": "", "actual": str(e), "passed": False}], False

        if not checks:
            return [], True

        all_passed = all(c.get("passed", False) for c in checks)
        return checks, all_passed

    # ---- DFS deep exploration ----

    async def _explore_dfs(
        self,
        depth: int,
        steps_dir: Path,
        step_counter: list[int],
        visited_states: set[str],
        variant: WorkflowVariant,
        trigger_chain: list[str],
        base_depth: int = 0,
        task: BaseTask | None = None,
        init_state: dict | None = None,
        init_route: dict | None = None,
    ) -> None:
        """Recursive DFS from the current page, following the DroidBot pattern.

        At the current page:
        1. Hash state; skip if already visited (or beyond max_depth)
        2. Enumerate all visible [data-trigger] elements
        3. For each trigger: click → capture → recurse → back
        Filter out system.* triggers (we handle back programmatically).

        depth is the DFS-relative depth. base_depth is the optimal_paths
        step count, so the absolute depth recorded in snapshots is base_depth + depth.
        """
        absolute_depth = base_depth + depth
        if absolute_depth > self.cfg.max_depth:
            return

        # Dedup: skip already-visited states
        state = await self._get_state()
        route = await self._get_route()
        state_hash = self._hash_state(state, route)
        dedup_key = f"{route.get('path', '/')}|{state_hash}"

        if dedup_key in visited_states:
            logger.debug("  %s skip visited: %s", "  " * depth, dedup_key[:80])
            return
        visited_states.add(dedup_key)

        # Enumerate triggers on this page
        triggers = await self._scan_triggers()

        # Filter: skip system.*, tab.* (tab switches use replace-mode and
        # can't be backed out of), triggers already used in this chain,
        # and upcoming optimal_paths triggers (handled by main loop)
        used_in_chain = set(trigger_chain)
        upcoming = getattr(self, "_upcoming_optimal", set())
        navigable = [
            t for t in triggers
            if t["id"] != "system.back"
            and not t["id"].startswith("system.")
            and not t["id"].startswith("tab.")
            and t["id"] not in used_in_chain
            and t["id"] not in upcoming
        ]

        if not navigable:
            logger.debug("  %s no navigable triggers at depth %d", "  " * depth, absolute_depth)
            return

        logger.info(
            "  %s depth=%d, %d triggers to explore",
            "  " * depth, absolute_depth, len(navigable),
        )

        for trigger in navigable:
            trigger_id = trigger["id"]

            # Pre-click state
            route_before = route
            state_before = state

            # Click the trigger
            clicked = await self._click_trigger(trigger_id)
            if not clicked:
                continue

            # Post-click state
            state_after = await self._get_state()
            route_after = await self._get_route()
            new_hash = self._hash_state(state_after, route_after)

            # Skip if navigation didn't change the page (same hash, same route)
            if new_hash == state_hash and route_after.get("path") == route_before.get("path"):
                logger.debug("  %s (no state change, skip)", "  " * depth)
                continue

            # Skip if destination already visited (different trigger, same target page)
            new_dedup_key = f"{route_after.get('path', '/')}|{new_hash}"
            if new_dedup_key in visited_states:
                logger.debug("  %s → %s already visited, back", "  " * depth, route_after.get("path", "/"))
                await self._back()
                state = await self._get_state()
                route = await self._get_route()
                continue
            # Mark destination as visited immediately so sibling triggers
            # on the same source page don't navigate to the same target.
            visited_states.add(new_dedup_key)

            # Capture step
            idx = step_counter[0]
            step_counter[0] += 1

            short_tid = trigger_id.replace(".", "_")[:60]
            safe_name = f"{idx:03d}_d{absolute_depth}_{short_tid}"[:80]
            shot_name = f"{safe_name}.jpg"
            state_name = f"{safe_name}.json"

            screenshot = await self._screenshot_bytes()
            (steps_dir / shot_name).write_bytes(screenshot)
            (steps_dir / state_name).write_text(
                json.dumps(state_after, ensure_ascii=False, indent=2, default=str),
                encoding="utf-8",
            )

            app_before = (state_before.get("apps", {}).get(self.cfg.app_id, {})
                          if state_before else {})
            app_after = state_after.get("apps", {}).get(self.cfg.app_id, {})
            changed_keys = StepSnapshot._diff_keys(app_before, app_after)

            new_chain = trigger_chain + [trigger_id]

            step = StepSnapshot(
                step_index=idx,
                trigger_id=trigger_id,
                node_id=route_after.get("path", "/") or "/",
                route_path=route_after.get("path", "/"),
                screenshot_path=f"steps/{shot_name}",
                state_path=f"steps/{state_name}",
                state_hash=new_hash,
                route_before=route_before.get("path", "/"),
                route_after=route_after.get("path", "/"),
                changed_keys=changed_keys,
                depth=absolute_depth,
                trigger_chain=new_chain,
            )
            # Criteria check
            if task is not None and init_state is not None and init_route is not None:
                checks, passed = self._check_criteria(
                    task, init_state, init_route, state_after, route_after,
                )
                step.criteria_checks = checks
                step.criteria_passed = passed
                variant.criteria_total += 1
                if passed:
                    variant.criteria_passed += 1
                if not passed:
                    failed_fields = [c["field"] for c in checks if not c.get("passed")]
                    logger.debug("  %s criteria FAIL: %s", "  " * depth, failed_fields)

            variant.steps.append(step)

            if changed_keys:
                logger.debug("  %s → %s  [%s]", "  " * depth, route_after.get("path", "/"), ", ".join(changed_keys[:4]))

            # Recurse deeper
            await self._explore_dfs(
                depth + 1, steps_dir, step_counter,
                visited_states, variant, new_chain, base_depth,
                task=task, init_state=init_state, init_route=init_route,
            )

            # Back to parent page
            await self._back()
            state = await self._get_state()
            route = await self._get_route()

    # ---- main execution ----

    async def run_task(
        self,
        task_cls: type[BaseTask],
        params: dict[str, Any],
        variant_index: int,
        steps_dir: Path,
    ) -> WorkflowVariant:
        """Execute a single task variant and capture workflow steps."""
        task_name = task_cls.__name__
        instruction = render_instruction(task_cls, params)
        optimal_paths = getattr(task_cls, "optimal_paths", []) or []

        variant = WorkflowVariant(
            task_name=task_name,
            variant_index=variant_index,
            params=params,
            instruction=instruction,
        )

        if not optimal_paths:
            variant.success = False
            variant.error = "No optimal_paths defined"
            return variant

        # Use the first optimal path
        trigger_sequence = optimal_paths[0]

        # Instantiate task for criteria checking
        try:
            task = task_cls(**params)
        except Exception as e:
            logger.warning("  Failed to instantiate task: %s", e)
            task = None

        # Open app fresh (caller should have reset state)
        await self._open_app()

        # Capture init state for criteria checking
        init_state = await self._get_state()
        init_route = await self._get_route()

        # Verify triggers exist — scan available ones for debugging
        available_triggers = await self._scan_triggers()
        available_ids = {t["id"] for t in available_triggers}
        missing = [tid for tid in trigger_sequence if tid not in available_ids]
        if missing:
            # Check if the first trigger at least is available
            if trigger_sequence[0] not in available_ids:
                logger.warning(
                    "  first trigger '%s' not found. Available: %s",
                    trigger_sequence[0],
                    sorted(available_ids)[:15],
                )
                variant.success = False
                variant.error = f"First trigger '{trigger_sequence[0]}' not in DOM. Available: {sorted(available_ids)[:15]}"
                return variant

        # Shared state for DFS exploration across all intermediate pages
        visited_states: set[str] = set()
        step_counter = [1]
        optimal_path_depth = len(trigger_sequence)
        dfs_total = 0

        for i, trigger_id in enumerate(trigger_sequence):
            current_depth = i + 1
            logger.info("  [%s] step %d/%d: %s", task_name, current_depth, optimal_path_depth, trigger_id)

            state_before = await self._get_state()
            route_before = await self._get_route()

            # Click the trigger
            clicked = await self._click_trigger(trigger_id)
            if not clicked:
                variant.success = False
                variant.error = f"Failed to click trigger '{trigger_id}' at step {current_depth}"
                break

            state_after = await self._get_state()
            route_after = await self._get_route()
            state_hash = self._hash_state(state_after, route_after)

            # Compute state diff (app-level only for readability)
            app_before = (state_before.get("apps", {}).get(self.cfg.app_id, {})
                          if state_before else {})
            app_after = state_after.get("apps", {}).get(self.cfg.app_id, {})
            changed_keys = StepSnapshot._diff_keys(app_before, app_after)

            # Save screenshot + state
            idx = step_counter[0]
            step_counter[0] += 1
            safe_name = f"{idx:03d}_{trigger_id.replace('.', '_')}"[:80]
            shot_name = f"{safe_name}.jpg"
            state_name = f"{safe_name}.json"

            screenshot = await self._screenshot_bytes()
            (steps_dir / shot_name).write_bytes(screenshot)
            (steps_dir / state_name).write_text(
                json.dumps(state_after, ensure_ascii=False, indent=2, default=str),
                encoding="utf-8",
            )

            node_id = route_after.get("path", "/") or "/"

            step = StepSnapshot(
                step_index=idx,
                trigger_id=trigger_id,
                node_id=node_id,
                route_path=route_after.get("path", "/"),
                screenshot_path=f"steps/{shot_name}",
                state_path=f"steps/{state_name}",
                state_hash=state_hash,
                route_before=route_before.get("path", "/"),
                route_after=route_after.get("path", "/"),
                changed_keys=changed_keys,
                depth=current_depth,
                trigger_chain=trigger_sequence[:i + 1],
            )

            # Criteria check for optimal_paths steps
            if task is not None and init_state is not None and init_route is not None:
                checks, passed = self._check_criteria(
                    task, init_state, init_route, state_after, route_after,
                )
                step.criteria_checks = checks
                step.criteria_passed = passed
                variant.criteria_total += 1
                if passed:
                    variant.criteria_passed += 1
                if not passed:
                    failed_fields = [c["field"] for c in checks if not c.get("passed")]
                    logger.info("  criteria FAIL: %s", failed_fields)

            variant.steps.append(step)

            if changed_keys:
                logger.debug("  changed: %s", ", ".join(changed_keys[:8]))
            if route_after.get("path") == route_before.get("path"):
                logger.debug("  (same page)")

            # ---- DFS from this intermediate page ----
            if self.cfg.max_depth > 0 and current_depth < self.cfg.max_depth:
                remaining = self.cfg.max_depth - current_depth
                logger.info(
                    "  [%s] DFS from '%s' (depth=%d, max=%d, remaining=%d)",
                    task_name, route_after.get("path", "/"),
                    current_depth, self.cfg.max_depth, remaining,
                )

                before_dfs = len(variant.steps)

                # Exclude upcoming optimal_paths triggers — those are
                # handled by the main loop and would produce duplicate captures
                upcoming = set(trigger_sequence[i + 1:])
                self._upcoming_optimal = upcoming

                await self._explore_dfs(
                    depth=1,
                    steps_dir=steps_dir,
                    step_counter=step_counter,
                    visited_states=visited_states,
                    variant=variant,
                    trigger_chain=trigger_sequence[:i + 1],
                    base_depth=current_depth,
                    task=task,
                    init_state=init_state,
                    init_route=init_route,
                )

                branch_steps = len(variant.steps) - before_dfs
                dfs_total += branch_steps
                if branch_steps > 0:
                    logger.info(
                        "  [%s] DFS branch done: %d steps from '%s'",
                        task_name, branch_steps, route_after.get("path", "/"),
                    )

        if dfs_total > 0:
            logger.info(
                "  [%s] DFS total: %d additional steps across all intermediate pages",
                task_name, dfs_total,
            )

        return variant

    async def run_all(
        self,
        suite: str = "railway12306",
        max_variants_per_task: int = 20,
    ) -> list[WorkflowVariant]:
        """Run all tasks with optimal_paths for a suite."""
        registry = TaskRegistry()
        task_classes = list(registry._load_suite_tasks(suite).values())

        # Filter to tasks with optimal_paths
        workflow_tasks = [
            cls for cls in task_classes
            if getattr(cls, "optimal_paths", None)
        ]

        logger.info(
            "Found %d tasks with optimal_paths (out of %d total)",
            len(workflow_tasks), len(task_classes),
        )

        self.cfg.output_dir.mkdir(parents=True, exist_ok=True)

        # Initial reset
        await self._reset_state()

        for task_cls in workflow_tasks:
            task_name = task_cls.__name__
            variants = enumerate_param_combinations(task_cls, max_variants_per_task)

            logger.info(
                "=== Task: %s (%d variants) ===",
                task_name, len(variants),
            )
            logger.info("  Goal: %s", getattr(task_cls, "templates", [""])[0])

            for vi, params in enumerate(variants):
                variant_dir = self.cfg.output_dir / "workflows" / task_name / f"variant_{vi:02d}"
                steps_dir = variant_dir / "steps"
                steps_dir.mkdir(parents=True, exist_ok=True)

                variant = await self.run_task(task_cls, params, vi, steps_dir)
                self._variants.append(variant)

                # Write variant metadata
                (variant_dir / "workflow.json").write_text(
                    json.dumps(variant.to_dict(), ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )

                if variant.success:
                    logger.info(
                        "  variant_%02d OK: %d steps captured",
                        vi, len(variant.steps),
                    )
                else:
                    logger.warning(
                        "  variant_%02d FAILED: %s",
                        vi, variant.error,
                    )

                # Close app and reset state for next variant
                await self._close_app()
                await self._reset_state()

        # Write manifest
        manifest = {
            "app": self.cfg.app_id,
            "suite": suite,
            "total_variants": len(self._variants),
            "tasks_executed": len(workflow_tasks),
            "variants": [
                {
                    "task_name": v.task_name,
                    "variant_index": v.variant_index,
                    "params": v.params,
                    "instruction": v.instruction,
                    "success": v.success,
                    "steps_count": len(v.steps),
                    "path": f"workflows/{v.task_name}/variant_{v.variant_index:02d}",
                }
                for v in self._variants
            ],
        }
        (self.cfg.output_dir / "manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        succeeded = sum(1 for v in self._variants if v.success)
        logger.info(
            "Done: %d/%d variants succeeded across %d tasks. Output: %s",
            succeeded, len(self._variants), len(workflow_tasks), self.cfg.output_dir,
        )

        return self._variants
