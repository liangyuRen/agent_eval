"""Debug probe: replay a trajectory up to (excluding) a named step, then dump
the live page around that step's action -- element hit-chain at the recorded
point, candidate labelled rows with rects -- and optionally fire the action.

Run:
    python -m dataset_eval.probe_step --hf MKHhhd/... --task railway-bulk-0005 \
        --step 34 --url http://localhost:3000
"""

from __future__ import annotations

import argparse
import asyncio
import dataclasses
import json
import sys
from pathlib import Path

from .hfzip import HfZipReader
from .loader import ZipSource, load_trajectories
from .replayer import replay_trajectory


async def main_async(args) -> None:
    reader = HfZipReader(args.hf, proxy=args.proxy, cache_dir=Path("dataset_eval/reports/.cache"))
    source = ZipSource(reader)
    dirs = [d for d in source.trajectory_dirs() if args.task in d]
    trajectories, _ = load_trajectories(source, dir_names=dirs)
    traj = trajectories[0]

    from bench_env.env.base import Action, ActionType
    from bench_env.env.mobile_gym import MobileGymEnv

    env = MobileGymEnv(
        url=args.url, viewport_size=(360, 800), physical_size=(720, 1600),
        device_scale_factor=2, coord_space="physical", headless=True,
        delay_after_action=0.4, verbose=False,
    )
    await env.start()
    app_id = traj.app_id or "railway12306"
    errors: list[str] = []
    env.page.on("pageerror", lambda e: errors.append(f"pageerror: {e}"))
    env.page.on("console", lambda m: errors.append(f"console.{m.type}: {m.text[:150]}")
                if m.type == "error" else None)
    try:
        cut = next(i for i, s in enumerate(traj.steps) if s.idx == args.step)
        truncated = dataclasses.replace(traj, steps=traj.steps[:cut])
        r = await replay_trajectory(env, truncated)
        print(f"[replay-to-{cut}] clean={r.get('clean')} "
              f"diverged_at={(r.get('first_divergence') or {}).get('step')}")

        step = traj.steps[cut]
        for a in step.action:
            print(f"action: {a.get('action_type')} target={a.get('target')!r} point={a.get('point')}")
            pt = a.get("point")
            if not pt:
                continue
            cx, cy = pt[0] / 2, pt[1] / 2
            info = await env.page.evaluate(
                """([x, y]) => {
                    const out = {chain: [], rows: []};
                    let el = document.elementFromPoint(x, y);
                    for (let d = 0; el && d < 6; el = el.parentElement, d++) {
                        const t = (el.innerText || '').replace(/\\n/g, '|').slice(0, 90);
                        out.chain.push(`${el.tagName}.${(el.className && el.className.toString().split(' ').slice(0,3).join('.')) || ''} [${t}]`);
                    }
                    document.querySelectorAll('label, [role=checkbox], li').forEach(n => {
                        const r = n.getBoundingClientRect();
                        const t = (n.innerText || '').replace(/\\n/g, '|').slice(0, 60);
                        if (t && r.width > 0 && r.top >= 300 && r.top <= 780)
                            out.rows.push(`${Math.round(r.top)}-${Math.round(r.bottom)} ${t}`);
                    });
                    return out;
                }""", [cx, cy])
            print("  hit-chain:")
            for c in info["chain"]:
                print(f"    {c}")
            print("  labelled rows 300-780px:")
            for row in info["rows"][:14]:
                print(f"    {row}")
            if args.fire:
                await env.step(Action(ActionType.CLICK, {"point": [float(pt[0]), float(pt[1])]}))
                for i in range(10):
                    await asyncio.sleep(0.4)
                    r = await env.get_route()
                    path = r.get("path") if isinstance(r, dict) else r
                    print(f"  +{(i + 1) * 0.4:.1f}s route: {path}")
                state = await env.get_state()
                sel = (state.get("apps") or {}).get(app_id) or {}
                print("  after fire: selectedTrain.passengerIds=",
                      (sel.get("selectedTrain") or {}).get("passengerIds"))
        if errors:
            print("  page errors:")
            for e in errors[:10]:
                print(f"    {e}")
    finally:
        await env.close()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="probe_step")
    ap.add_argument("--hf", required=True)
    ap.add_argument("--task", required=True)
    ap.add_argument("--step", type=int, required=True)
    ap.add_argument("--proxy")
    ap.add_argument("--url", default="http://localhost:3000")
    ap.add_argument("--fire", action="store_true")
    args = ap.parse_args(argv)
    asyncio.run(main_async(args))
    return 0


if __name__ == "__main__":
    sys.exit(main())
