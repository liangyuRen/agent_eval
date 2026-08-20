"""
CLI entry point for the app explorer.

Usage:
  # Workflow-driven exploration (default, recommended):
  python -m bench_env.explorer Railway12306

  # Deep exploration with DFS (DroidBot-style):
  python -m bench_env.explorer Railway12306 --max-depth 2

  # Workflow mode with parameter variation control:
  python -m bench_env.explorer Railway12306 --variants 10

  # Old crawl mode (random trigger clicking):
  python -m bench_env.explorer Railway12306 --crawl

  # AI analysis on captured output:
  python -m bench_env.explorer Railway12306 --analyze

  # Use remote simulator:
  python -m bench_env.explorer Railway12306 --env-url http://localhost:3000
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import sys
from pathlib import Path

from bench_env.explorer.graph import NavGraph
from bench_env.explorer.crawler import AppCrawler, CrawlerConfig
from bench_env.explorer.workflow_runner import WorkflowRunner, WorkflowConfig
from bench_env.explorer.analyzer import analyze_crawl_output
from bench_env.task.registry import TaskRegistry

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-5s | %(name)s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("explorer")


def find_nav_graph(app_name: str) -> Path:
    """Find the nav graph JSON for an app."""
    candidates = [
        Path(f"public/{app_name}_nav_graph.json"),
        Path(f"public/{app_name.lower()}_nav_graph.json"),
    ]
    for p in candidates:
        if p.exists():
            return p
    for p in Path("public").glob("*_nav_graph.json"):
        if app_name.lower() in p.stem.lower():
            return p
    raise FileNotFoundError(
        f"No nav graph found for '{app_name}'. "
        f"Run: node scripts/build_nav_artifacts.mjs {app_name}"
    )


def resolve_app_id(app_name: str) -> str:
    """Map app name to app ID (the internal manifest id)."""
    name_map = {
        "railway12306": "railway12306",
        "Railway12306": "railway12306",
        "wechat": "wechat",
        "Wechat": "wechat",
        "alipay": "alipay",
        "Alipay": "alipay",
        "redbook": "redbook",
        "Redbook": "redbook",
        "bilibili": "bilibili",
        "Bilibili": "bilibili",
        "settings": "settings",
        "Settings": "settings",
    }
    return name_map.get(app_name, app_name.lower())


def resolve_suite(app_name: str) -> str:
    """Map app name to task suite name."""
    suite_map = {
        "railway12306": "railway12306",
        "Railway12306": "railway12306",
        "wechat": "wechat",
        "Wechat": "wechat",
        "alipay": "alipay",
        "Alipay": "alipay",
        "redbook": "redbook",
        "Redbook": "redbook",
        "bilibili": "bilibili",
        "Bilibili": "bilibili",
    }
    return suite_map.get(app_name, app_name.lower())


def main():
    parser = argparse.ArgumentParser(
        description="Task-driven workflow explorer — capture goal-driven screenshots + state",
    )
    parser.add_argument(
        "app",
        help="App name (e.g. Railway12306, Wechat, Alipay)",
    )
    parser.add_argument(
        "--env-url",
        default="http://localhost:3000",
        help="Simulator URL (default: http://localhost:3000)",
    )
    parser.add_argument(
        "--output", "-o",
        default=None,
        help="Output directory (default: explorer_output/<app>_<timestamp>)",
    )
    parser.add_argument(
        "--headless", action="store_true",
        help="Run browser headless",
    )
    parser.add_argument(
        "--delay", type=float, default=0.5,
        help="Delay after each click in seconds (default: 0.5)",
    )
    parser.add_argument(
        "--variants", type=int, default=20,
        help="Max parameter variants per task (default: 20)",
    )
    parser.add_argument(
        "--max-depth", type=int, default=0,
        help="Max DFS depth beyond optimal_paths (0=only optimal_paths, 2-4 recommended)",
    )
    parser.add_argument(
        "--crawl", action="store_true",
        help="Use old random-crawl mode instead of workflow-driven",
    )
    parser.add_argument(
        "--max-pages", type=int, default=50,
        help="Max pages for crawl mode (default: 50)",
    )
    parser.add_argument(
        "--analyze", action="store_true",
        help="Run AI analysis on captured pages",
    )
    parser.add_argument(
        "--analyze-max-pages", type=int, default=10,
        help="Max pages to analyze with AI (default: 10)",
    )
    parser.add_argument(
        "--model-name", default="qwen-vl-max",
        help="LLM model for analysis (default: qwen-vl-max)",
    )
    parser.add_argument(
        "--model-base-url",
        default="https://dashscope.aliyuncs.com/compatible-mode/v1",
        help="LLM API base URL",
    )
    parser.add_argument(
        "--model-api-key", default="",
        help="LLM API key",
    )

    args = parser.parse_args()

    app_id = resolve_app_id(args.app)
    suite = resolve_suite(args.app)

    # Determine output directory
    if args.output:
        output_dir = Path(args.output)
    else:
        from datetime import datetime
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_dir = Path(f"explorer_output/{app_id}_{ts}")

    async def run():
        if args.crawl:
            # ---- Old crawl mode ----
            graph_path = find_nav_graph(args.app)
            logger.info("Loading nav graph: %s", graph_path)
            graph = NavGraph.load(graph_path)
            logger.info(
                "Loaded: %d nodes, %d edges, app=%s",
                len(graph.nodes), len(graph.edges), graph.app,
            )

            config = CrawlerConfig(
                env_url=args.env_url,
                app_id=app_id,
                output_dir=output_dir,
                headless=args.headless,
                delay_after_click=args.delay,
                max_pages=args.max_pages,
                dedup=True,
            )
            crawler = AppCrawler(graph, config)
            await crawler.start()
            try:
                snapshots = await crawler.crawl()
                logger.info("Captured %d unique pages in %s", len(snapshots), output_dir)
            finally:
                await crawler.close()
        else:
            # ---- Workflow-driven mode (default) ----
            config = WorkflowConfig(
                env_url=args.env_url,
                app_id=app_id,
                output_dir=output_dir,
                headless=args.headless,
                delay_after_click=args.delay,
                max_variants_per_task=args.variants,
                max_depth=args.max_depth,
                suite=suite,
            )

            runner = WorkflowRunner(config)
            await runner.start()
            try:
                variants = await runner.run_all(
                    suite=suite,
                    max_variants_per_task=args.variants,
                )
                succeeded = sum(1 for v in variants if v.success)
                logger.info(
                    "Workflow run complete: %d/%d variants succeeded. Output: %s",
                    succeeded, len(variants), output_dir,
                )
            finally:
                await runner.close()

        # AI analysis
        if args.analyze:
            logger.info("Starting AI analysis...")
            api_key = args.model_api_key
            if not api_key:
                api_key = _load_api_key_from_env()
            if not api_key:
                logger.warning("No API key found. Skipping AI analysis.")
                logger.warning("Set --model-api-key or configure .env.local")
            else:
                report = analyze_crawl_output(
                    output_dir=output_dir,
                    base_url=args.model_base_url,
                    api_key=api_key,
                    model=args.model_name,
                    max_pages=args.analyze_max_pages,
                )
                logger.info("Analysis complete: %d pages analyzed", report.analyzed_pages)

    asyncio.run(run())

    logger.info("Output: %s", output_dir.resolve())
    logger.info("  manifest.json  — run summary")
    if args.crawl:
        logger.info("  nodes/*.jpg    — screenshots (crawl mode)")
        logger.info("  nodes/*.json   — state dumps (crawl mode)")
    else:
        logger.info("  workflows/<Task>/variant_XX/  — workflow captures")
        logger.info("    workflow.json  — variant metadata + step list")
        logger.info("    steps/*.jpg    — step screenshots")
        logger.info("    steps/*.json   — step state dumps")
    if args.analyze:
        logger.info("  analysis.json  — AI page descriptions")


def _load_api_key_from_env() -> str:
    """Try to load VITE_AI_API_KEY from .env.local."""
    env_path = Path(".env.local")
    if not env_path.exists():
        return ""
    for line in env_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line.startswith("VITE_AI_API_KEY="):
            return line.split("=", 1)[1].strip()
    return ""


if __name__ == "__main__":
    main()
