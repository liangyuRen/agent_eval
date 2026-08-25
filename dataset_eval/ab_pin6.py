"""A/B test: why does the 6th PIN digit click not register on CashierPage?

Replay railway-bulk-0001 up to (excluding) the digit-6 click, then try the
same click through four dispatch layers, in separate fresh envs:
  A  env.step(CLICK)            -> __SIM_INPUT__.tap (bench_env _tap)
  B  page.touchscreen.tap       -> CDP touch events
  C  page.mouse.click           -> CDP mouse events
  D  locator.click              -> Playwright element click
After each: count PIN dots, check route, check railway order status.

Run:
    python -m dataset_eval.ab_pin6 --layer A
"""

from __future__ import annotations

import argparse
import asyncio
import dataclasses
import json
import sys
from pathlib import Path

from .hfzip import HfZipReader
from .loader import LocalSource, ZipSource, load_trajectories
from .replayer import replay_trajectory

DOTS_JS = """() => Array.from(document.querySelectorAll('div')).filter(d => {
    const c = typeof d.className === 'string' ? d.className : '';
    return c.split(' ').includes('w-3') && c.split(' ').includes('h-3')
        && c.split(' ').includes('rounded-full') && c.split(' ').includes('bg-black');
}).length"""


async def probe(env, app_id: str) -> dict:
    dots = await env.page.evaluate(DOTS_JS)
    route = await env.get_route()
    state = await env.get_state()
    orders = ((state.get("apps") or {}).get(app_id) or {}).get("orders") or []
    statuses = [{"id": o.get("id"), "status": o.get("status")} for o in orders]
    body = await env.page.evaluate("() => document.body.innerText.slice(0, 120)")
    return {"dots": dots, "route": route.get("path"), "railway_orders": statuses,
            "body_head": body.replace("\n", "|")[:110]}


async def main_async(args) -> None:
    reader = HfZipReader(args.hf, proxy=args.proxy, cache_dir=Path("dataset_eval/reports/.cache"))
    source = ZipSource(reader)
    trajectories, _ = load_trajectories(source, dir_names=source.trajectory_dirs()[:1])
    traj = trajectories[0]

    digit6_idx = next(i for i, s in enumerate(traj.steps)
                      if any("数字6" in (a.get("target") or "") for a in s.action))
    digit6_action = next(a for a in traj.steps[digit6_idx].action if "数字6" in (a.get("target") or ""))
    print(f"digit-6 click is step {digit6_idx} of {len(traj.steps)}: "
          f"point={digit6_action.get('point')} target={digit6_action.get('target')!r}")

    from bench_env.env.base import Action, ActionType
    from bench_env.env.mobile_gym import MobileGymEnv

    env = MobileGymEnv(
        url=args.url, viewport_size=(360, 800), physical_size=(720, 1600),
        device_scale_factor=2, coord_space="physical", headless=True,
        delay_after_action=0.4, verbose=False,
    )
    await env.start()
    app_id = traj.app_id or "railway12306"
    try:
        truncated = dataclasses.replace(traj, steps=traj.steps[:digit6_idx])
        r = await replay_trajectory(env, truncated)
        print(f"[replay-to-5-dots] clean={r.get('clean')} "
              f"diverged_at={r.get('first_divergence', {}) and r['first_divergence'].get('step')}")
        before = await probe(env, app_id)
        print(f"[before] {json.dumps(before, ensure_ascii=False)}")

        pt = digit6_action["point"]
        cx, cy = pt[0] / 2, pt[1] / 2
        if args.layer == "A":
            await env.step(Action(ActionType.CLICK, {"point": [float(pt[0]), float(pt[1])]}))
        elif args.layer == "B":
            await env.page.touchscreen.tap(cx, cy)
        elif args.layer == "C":
            await env.page.mouse.click(cx, cy)
        elif args.layer == "D":
            btn = env.page.get_by_role("button", name="6").last
            await btn.click(timeout=3000)

        for delay in (0.6, 1.5, 3.0):
            await asyncio.sleep(delay)
            after = await probe(env, app_id)
            print(f"[after {args.layer} +{delay}s] {json.dumps(after, ensure_ascii=False)}")
    finally:
        await env.close()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="ab_pin6")
    ap.add_argument("--hf", required=True)
    ap.add_argument("--proxy")
    ap.add_argument("--url", default="http://localhost:3000")
    ap.add_argument("--layer", choices=["A", "B", "C", "D"], required=True)
    args = ap.parse_args(argv)
    asyncio.run(main_async(args))
    return 0


if __name__ == "__main__":
    sys.exit(main())
