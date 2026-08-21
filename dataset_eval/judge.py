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
