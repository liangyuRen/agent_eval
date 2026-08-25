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
