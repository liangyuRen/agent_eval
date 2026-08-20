"""
Automated app crawler — DOM-driven exploration.

Visits every reachable UI state by:
  1. Scanning visible [data-trigger] elements on the current page
  2. Clicking each one to reach new states
  3. Capturing screenshot + __SIM__.getState() at each unique state
  4. Backtracking to continue exploration

Uses the nav graph as metadata but navigates via actual DOM.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

from playwright.async_api import async_playwright, Browser, BrowserContext, Page

from .graph import NavGraph

logger = logging.getLogger(__name__)


# ---- config ----

@dataclass
class CrawlerConfig:
    env_url: str = "http://localhost:3000"
    app_id: str = ""
    output_dir: Path = Path("explorer_output")
    headless: bool = False
    delay_after_click: float = 0.5
    click_timeout_ms: int = 5000
    max_depth: int = 5          # max clicks from home
    max_pages: int = 60         # max unique pages to capture
    dedup: bool = True


# ---- data ----

@dataclass
class PageSnapshot:
    node_id: str
    route_path: str
    description: str
    screenshot_path: str
    state_path: str
    state_hash: str
    route: dict
    trigger_path: list[str]     # trigger IDs that led here
    depth: int

    def to_dict(self) -> dict:
        return {
            "node_id": self.node_id,
            "route_path": self.route_path,
            "description": self.description,
            "screenshot": self.screenshot_path,
            "state_json": self.state_path,
            "state_hash": self.state_hash,
            "route": self.route,
            "trigger_path": self.trigger_path,
            "depth": self.depth,
        }


# ---- crawler ----

class AppCrawler:
    """
    DOM-driven app crawler.

    Explores an app by clicking visible [data-trigger] elements,
    capturing screenshots + JSON state at each unique page.
    Uses DFS with a visited set to avoid loops.
    """

    def __init__(self, graph: NavGraph, config: CrawlerConfig):
        self.graph = graph
        self.cfg = config
        self._snapshots: list[PageSnapshot] = []
        self._seen_hashes: set[str] = set()
        self._seen_routes: set[str] = set()
        self._nodes_dir: Optional[Path] = None
        self._page: Optional[Page] = None
        self._context: Optional[BrowserContext] = None
        self._browser: Optional[Browser] = None
        self._pw = None
        self._capture_count = 0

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

    async def _open_app(self):
        await self._page.evaluate(
            "(id) => { window.__OS__?.openApp?.(id); }",
            self.cfg.app_id,
        )
        await asyncio.sleep(0.6)

    async def _back(self):
        """Press system back."""
        await self._page.evaluate("() => { window.__OS__?.handleBack?.(); }")
        await asyncio.sleep(0.4)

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

    async def _scan_triggers(self) -> list[dict]:
        """Return all visible [data-trigger] elements on the current page."""
        return await self._page.evaluate("""() => {
            const els = document.querySelectorAll('[data-trigger]');
            return Array.from(els)
                .filter(el => el.offsetParent !== null)
                .map(el => ({
                    id: el.getAttribute('data-trigger'),
                    type: el.getAttribute('data-trigger-type') || '',
                    text: (el.textContent || '').trim().substring(0, 60),
                    tag: el.tagName.toLowerCase()
                }));
        }""")

    def _resolve_node_id(self, route: dict) -> str:
        """Map current route to a nav graph node ID."""
        path = route.get("path", "/") or "/"
        # Try exact match first
        if path in self.graph.nodes:
            return path
        # Try matching with query params stripped
        for nid in self.graph.nodes:
            if nid.startswith(path):
                return nid
        return path

    async def _capture(self, trigger_path: list[str], depth: int) -> Optional[PageSnapshot]:
        """Capture current page if not seen before."""
        route = await self._get_route()
        state = await self._get_state()
        state_hash = self._hash_state(state, route)
        # Identify node
        node_id = self._resolve_node_id(route)
        node = self.graph.nodes.get(node_id)
        description = node.description if node else ""

        # Dedup by state hash and route
        route_key = f"{route.get('app','')}:{route.get('path','')}"
        if self.cfg.dedup and (state_hash in self._seen_hashes or route_key in self._seen_routes):
            return None

        self._seen_hashes.add(state_hash)
        self._seen_routes.add(route_key)
        self._capture_count += 1

        # Save files
        safe_name = node_id.replace("/", "_").replace("?", "_").replace(":", "_").strip("_") or "root"
        safe_name = f"{self._capture_count:02d}_{safe_name}"[:80]

        shot_name = f"{safe_name}.jpg"
        state_name = f"{safe_name}.json"

        screenshot = await self._screenshot_bytes()
        self._nodes_dir = self.cfg.output_dir / "nodes"
        self._nodes_dir.mkdir(parents=True, exist_ok=True)
        (self._nodes_dir / shot_name).write_bytes(screenshot)
        (self._nodes_dir / state_name).write_text(
            json.dumps(state, ensure_ascii=False, indent=2, default=str),
            encoding="utf-8",
        )

        snap = PageSnapshot(
            node_id=node_id,
            route_path=route.get("path", "/"),
            description=description,
            screenshot_path=f"nodes/{shot_name}",
            state_path=f"nodes/{state_name}",
            state_hash=state_hash,
            route=route,
            trigger_path=list(trigger_path),
            depth=depth,
        )
        self._snapshots.append(snap)
        logger.info(
            "  [capture #%d] %s  depth=%d  hash=%s",
            self._capture_count, node_id, depth, state_hash,
        )
        return snap

    # ---- DFS exploration ----

    async def _explore(
        self,
        trigger_path: list[str],
        depth: int,
        visited_triggers: set[str],
    ):
        """DFS: capture current page, then click each unseen trigger."""
        if depth > self.cfg.max_depth or self._capture_count >= self.cfg.max_pages:
            return

        # Capture current page
        await self._capture(trigger_path, depth)

        # Scan available triggers
        triggers = await self._scan_triggers()
        # Filter: skip tabs we've already visited, skip back/home triggers
        filtered = [
            t for t in triggers
            if t["id"] not in visited_triggers
            and not t["id"].startswith("tab.")      # tabs handled separately
            and t["id"] != "system.back"
        ]

        for t in filtered:
            if self._capture_count >= self.cfg.max_pages:
                return

            logger.info(
                "  [depth=%d] clicking %s  \"%s\"",
                depth, t["id"], t["text"][:40],
            )

            # Record current route before click
            route_before = await self._get_route()

            # Click the trigger
            try:
                el = await self._page.query_selector(f'[data-trigger="{t["id"]}"]')
                if not el:
                    continue
                await el.click(timeout=self.cfg.click_timeout_ms)
                await asyncio.sleep(self.cfg.delay_after_click)
            except Exception as e:
                logger.debug("  click failed: %s", e)
                continue

            # Check if we navigated somewhere new
            route_after = await self._get_route()
            if route_after.get("path") != route_before.get("path"):
                # New page — recurse
                visited_triggers.add(t["id"])
                await self._explore(
                    trigger_path + [t["id"]],
                    depth + 1,
                    set(),  # fresh visited set for sub-page
                )
                # Go back
                await self._back()
            # else: action element (toggle, form), stay on same page

    # ---- tab traversal ----

    async def _explore_tabs(self):
        """Visit each tab and explore within it."""
        # First capture home
        await self._capture([], 0)

        # Find tab triggers on home page
        triggers = await self._scan_triggers()
        tabs = [t for t in triggers if t["id"].startswith("tab.")]

        for tab in tabs:
            if self._capture_count >= self.cfg.max_pages:
                break

            logger.info("=== Switching to tab: %s ===", tab["id"])
            try:
                el = await self._page.query_selector(f'[data-trigger="{tab["id"]}"]')
                if not el:
                    continue
                await el.click(timeout=self.cfg.click_timeout_ms)
                await asyncio.sleep(self.cfg.delay_after_click)
            except Exception as e:
                logger.debug("  tab click failed: %s", e)
                continue

            # Explore within this tab
            await self._explore([tab["id"]], 1, set())

            # Back to home before next tab
            await self._go_home()
            await self._open_app()

    # ---- main ----

    async def crawl(self) -> list[PageSnapshot]:
        logger.info(
            "Crawling %s (max_depth=%d, max_pages=%d)",
            self.cfg.app_id, self.cfg.max_depth, self.cfg.max_pages,
        )

        self.cfg.output_dir.mkdir(parents=True, exist_ok=True)

        await self._go_home()
        await self._open_app()

        await self._explore_tabs()

        # Write manifest
        manifest = {
            "app": self.cfg.app_id,
            "total_graph_nodes": len(self.graph.nodes),
            "captured_pages": len(self._snapshots),
            "snapshots": [s.to_dict() for s in self._snapshots],
        }
        (self.cfg.output_dir / "manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        logger.info(
            "Crawl complete: %d unique pages captured in %s",
            len(self._snapshots), self.cfg.output_dir,
        )
        return self._snapshots
