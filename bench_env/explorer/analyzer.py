"""
AI-powered analysis of captured app pages.

Sends each page's screenshot + JSON state excerpt to an LLM for:
  - Page purpose / description
  - Data fields and their types
  - Key interactions available
"""

from __future__ import annotations

import base64
import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

logger = logging.getLogger(__name__)


class AIAnalyzer:
    """Uses an OpenAI-compatible LLM to analyze captured app pages."""

    SYSTEM_PROMPT = """你是一位移动应用分析师。给出每个页面的精确分析结果。

你必须只输出一个 JSON 对象（不要输出任何其他文本），格式如下：
{
  "name": "页面中文名称",
  "purpose": "一句话描述该页面做什么",
  "ui_elements": ["元素1", "元素2"],
  "data_fields": [
    {"field": "字段名", "type": "string|number|boolean|object|array", "description": "含义"}
  ],
  "interactions": ["可进行的操作1", "可进行的操作2"],
  "state_summary": "核心状态数据的简短总结"
}"""

    def __init__(
        self,
        base_url: str = "https://dashscope.aliyuncs.com/compatible-mode/v1",
        api_key: str = "",
        model: str = "qwen-vl-max",
    ):
        self.base_url = base_url
        self.api_key = api_key
        self.model = model
        self._client = None

    @property
    def client(self):
        if self._client is None:
            from openai import OpenAI
            self._client = OpenAI(base_url=self.base_url, api_key=self.api_key)
        return self._client

    def analyze_page(
        self,
        screenshot_path: str | Path,
        state_json: dict,
        node_id: str = "",
    ) -> dict[str, Any]:
        """
        Analyze a single page. Returns parsed JSON analysis.

        Args:
            screenshot_path: Path to the screenshot JPEG
            state_json: Full JSON state from __SIM__.getState()
            node_id: Graph node ID for context

        Returns:
            Parsed analysis dict with keys: name, purpose, ui_elements,
            data_fields, interactions, state_summary
        """
        screenshot_path = Path(screenshot_path)

        # Read and encode screenshot
        img_bytes = screenshot_path.read_bytes()
        img_b64 = base64.b64encode(img_bytes).decode()

        # Extract a concise state summary to include in prompt
        state_excerpt = self._excerpt_state(state_json)

        user_text = f"""分析这个移动应用页面。

路由: {node_id}

应用状态数据（摘录）:
```json
{state_excerpt}
```

请精确描述该页面的用途、UI 元素、数据字段和可交互操作。"""

        messages = [
            {"role": "system", "content": self.SYSTEM_PROMPT},
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{img_b64}"}},
                    {"type": "text", "text": user_text},
                ],
            },
        ]

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=0.1,
                max_tokens=2048,
            )
            content = response.choices[0].message.content or ""
            return self._parse_response(content)
        except Exception as e:
            logger.error(f"LLM analysis failed for {node_id}: {e}")
            return {"error": str(e), "name": node_id}

    def _excerpt_state(self, state: dict, max_fields: int = 10) -> str:
        """Extract a concise state summary for the prompt."""
        apps = state.get("apps", {})
        # Focus on the relevant app's state
        parts = []
        for app_id, app_state in apps.items():
            if not isinstance(app_state, dict):
                continue
            # List top-level keys with type info
            keys_info = {}
            for k, v in app_state.items():
                if isinstance(v, dict):
                    keys_info[k] = f"object ({len(v)} keys: {list(v.keys())[:5]})"
                elif isinstance(v, list):
                    keys_info[k] = f"array ({len(v)} items)"
                elif isinstance(v, str):
                    keys_info[k] = f"string (len={len(v)})"
                elif isinstance(v, bool):
                    keys_info[k] = f"boolean ({v})"
                elif isinstance(v, (int, float)):
                    keys_info[k] = f"number ({v})"
                else:
                    keys_info[k] = type(v).__name__
            parts.append(f"  {app_id}: {json.dumps(keys_info, ensure_ascii=False, indent=2)}")

        # Also include route info
        os_state = state.get("os", {})
        route_info = {
            "activeAppId": os_state.get("activeAppId"),
            "isLauncherVisible": os_state.get("isLauncherVisible"),
            "locale": os_state.get("locale"),
        }
        parts.append(f"  _route: {json.dumps(route_info, ensure_ascii=False)}")

        return "\n".join(parts[:max_fields])

    def _parse_response(self, content: str) -> dict:
        """Parse LLM JSON response."""
        content = content.strip()
        # Try direct parse
        try:
            return json.loads(content)
        except json.JSONDecodeError:
            pass
        # Extract first JSON object
        start = content.find("{")
        if start >= 0:
            depth = 0
            for i in range(start, len(content)):
                ch = content[i]
                if ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                    if depth == 0:
                        try:
                            return json.loads(content[start : i + 1])
                        except json.JSONDecodeError:
                            break
        return {"raw_response": content[:500]}


@dataclass
class AnalysisReport:
    app_id: str
    total_pages: int
    analyzed_pages: int
    pages: list[dict] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "app_id": self.app_id,
            "total_pages": self.total_pages,
            "analyzed_pages": self.analyzed_pages,
            "pages": self.pages,
        }


def analyze_crawl_output(
    output_dir: str | Path,
    base_url: str = "https://dashscope.aliyuncs.com/compatible-mode/v1",
    api_key: str = "",
    model: str = "qwen-vl-max",
    max_pages: int = 10,
) -> AnalysisReport:
    """
    Analyze all captured pages in a crawl output directory.

    Args:
        output_dir: Path to the crawl output (contains manifest.json + nodes/)
        base_url: LLM API base URL
        api_key: API key
        model: Model name
        max_pages: Maximum number of pages to analyze (API cost control)
    """
    output_dir = Path(output_dir)
    manifest_path = output_dir / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"manifest.json not found in {output_dir}")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    snapshots = manifest.get("snapshots", [])
    app_id = manifest.get("app", "unknown")

    analyzer = AIAnalyzer(base_url=base_url, api_key=api_key, model=model)

    pages = []
    to_analyze = snapshots[:max_pages]
    for i, snap in enumerate(to_analyze):
        logger.info("[%d/%d] Analyzing %s", i + 1, len(to_analyze), snap["node_id"])

        shot_path = output_dir / snap["screenshot"]
        state_path = output_dir / snap["state_json"]
        state = {}
        if state_path.exists():
            state = json.loads(state_path.read_text(encoding="utf-8"))

        analysis = analyzer.analyze_page(
            screenshot_path=shot_path,
            state_json=state,
            node_id=snap["node_id"],
        )
        analysis["node_id"] = snap["node_id"]
        analysis["route_path"] = snap.get("route_path", "")
        analysis["component"] = snap.get("component", "")
        analysis["path_depth"] = snap.get("path_depth", 0)
        pages.append(analysis)

    report = AnalysisReport(
        app_id=app_id,
        total_pages=len(snapshots),
        analyzed_pages=len(pages),
        pages=pages,
    )

    # Write report
    report_path = output_dir / "analysis.json"
    report_path.write_text(
        json.dumps(report.to_dict(), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    logger.info("Analysis report written to %s", report_path)

    return report
