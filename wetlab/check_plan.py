"""Check a wet-lab plan against its scenario and print its makespan beside the lower bounds.

    python check_plan.py scenario.json plan.json

plan.json lists timed actions (start, duration, action, arguments, agents), as in plans/. The check needs
no planner. Every step runs once, in the incubator that holds its culture and has its role, and no step
starts before the steps it waits for are done. Durations match the scenario. A manipulator works only on its
own side and only from the rail slot its carriage is at, and cells move forward one incubator at a time. No
agent (manipulator or incubator) runs two actions at once, and the makespan is the last finish. Exits 1 on
a violation.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_problem import bounds, random_cultures, step_id, step_label, waits  # noqa: E402

STEP_ARG = {"change-media": 4, "replace-cells": 4, "stimulate": 2}
KIND = {"change-media": "media", "replace-cells": "replace", "stimulate": "stim"}


def slot_no(slot):
    return int(slot.removeprefix("slot"))


def duration(row, ticks):
    action, args = row["action"], row["arguments"]
    if action == "move":
        return ticks["per_slot"] * abs(slot_no(args[1]) - slot_no(args[2]))
    if action == "transfer-cells":
        return ticks["transfer"] + ticks["per_slot"] * abs(slot_no(args[4]) - slot_no(args[5]))
    return ticks[KIND[action]]


def check_carriages(scn, rows, problems):
    """Each manipulator's actions start from the slot its carriage is at."""
    for m, at in scn["start"].items():
        own = sorted((r for r in rows if r["arguments"][0] == m), key=lambda r: r["start"])
        for row in own:
            action, args = row["action"], row["arguments"]
            if action == "move":
                need, after = args[1], args[2]
            elif action == "transfer-cells":
                need, after = args[4], args[5]
            else:
                need, after = args[2], args[2]
                if slot_no(args[2]) != int(args[1][1:]):
                    problems.append(f"{m} works on {args[1]} from {args[2]} at {row['start']}")
            if need != at:
                problems.append(f"{m} is at {at}, not {need}, for {action} at {row['start']}")
            at = after


def culture_moves(by_name, rows, problems):
    """The cell moves of each culture, checked to go forward one incubator at a time."""
    moves = {}
    for row in rows:
        if row["action"] == "transfer-cells":
            _, c, src, dst, a, b = row["arguments"]
            if dst != f"{src[0]}{int(src[1:]) + 1}" or (slot_no(a), slot_no(b)) != (int(src[1:]), int(dst[1:])):
                problems.append(f"{c} moves from {src} to {dst} via {a}, {b} at {row['start']}")
            moves.setdefault(c, []).append((row["start"], row["start"] + row["duration"], src, dst))
    for c, spans in moves.items():
        spans.sort()
        here = by_name[c]["at"]
        for start, _, src, dst in spans:
            if src != here:
                problems.append(f"{c} leaves {src} at {start} but is in {here}")
            here = dst
    return moves


def where(by_name, moves, c, t):
    """The incubator that holds culture c at time t, or None while its cells move."""
    here = by_name[c]["at"]
    for start, end, _, dst in sorted(moves.get(c, [])):
        if end <= t:
            here = dst
        elif start <= t:
            return None
    return here


def check(scn, plan):
    cultures = scn.get("cultures") or random_cultures(scn)
    by_name = {c["name"]: c for c in cultures}
    graph = waits(cultures)
    ids = {step_id(*key): key for key in graph}
    rows = plan["plan"]
    problems, ran = [], {}
    incubators = {f"{side}{k}" for side in "ns" for k in range(1, int(scn["per_side"]) + 1)}
    moves = culture_moves(by_name, rows, problems)
    for row in rows:
        args = row["arguments"]
        if row["duration"] != duration(row, scn["ticks"]):
            problems.append(f"{row['action']} {args} lasts {row['duration']}")
        if args[0] in ("m1", "m2"):
            side = "n" if args[0] == "m1" else "s"
            if any(a[0] != side for a in args if a in incubators):
                problems.append(f"{args[0]} works on the other side: {row['action']} {args}")
        if row["action"] not in STEP_ARG:
            continue
        tid = args[STEP_ARG[row["action"]]]
        if tid not in ids:
            problems.append(f"{tid} is not a step of the scenario")
            continue
        if tid in ran:
            problems.append(f"{tid} runs twice")
        ran[tid] = (row["start"], row["start"] + row["duration"])
        name, j = ids[tid]
        step = by_name[name]["steps"][j]
        inc = args[0] if row["action"] == "stimulate" else args[1]
        culture = args[1] if row["action"] == "stimulate" else args[3]
        home = f"{by_name[name]['at'][0]}{scn['roles'].index(step['role']) + 1}"
        if KIND[row["action"]] != step["kind"] or culture != name:
            problems.append(f"{step_label(name, j)} runs as {row['action']} on {culture}")
        if inc != home:
            problems.append(f"{step_label(name, j)} runs in {inc}, not in {home}")
        if where(by_name, moves, name, row["start"]) != inc:
            problems.append(f"{step_label(name, j)} starts at {row['start']} with {name} not in {inc}")
    for tid, key in ids.items():
        if tid not in ran:
            problems.append(f"{step_label(*key)} never runs")
            continue
        for p in graph[key]:
            pid = step_id(*p)
            if pid in ran and ran[pid][1] > ran[tid][0]:
                problems.append(
                    f"{step_label(*key)} starts at {ran[tid][0]} before {step_label(*p)} ends at {ran[pid][1]}"
                )
    check_carriages(scn, rows, problems)
    busy = {}
    for row in rows:
        for agent in row["robots"]:
            busy.setdefault(agent, []).append((row["start"], row["start"] + row["duration"], row["action"]))
    for agent, spans in busy.items():
        spans.sort()
        for a, b in zip(spans, spans[1:]):
            if b[0] < a[1]:
                problems.append(f"{agent} overlaps: {a} and {b}")
    end = max((r["start"] + r["duration"] for r in rows), default=0)
    if end != plan["makespan"]:
        problems.append(f"the plan says makespan {plan['makespan']}, its last action ends at {end}")
    return problems, bounds(scn, cultures)


if __name__ == "__main__":
    scenario = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    plan = json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))
    problems, b = check(scenario, plan)
    busy = {a: sum(r["duration"] for r in plan["plan"] if a in r["robots"]) for a in ("m1", "m2")}
    print(
        f"makespan {plan['makespan']}  lower bound {b['lower']} (arm {b['arm']['n']}/{b['arm']['s']}, "
        f"incubator {b['incubator']}, chain {b['chain']}, chain then work {b['tail']})  "
        f"busy m1 {busy['m1']} m2 {busy['m2']}  "
        f"{'OK' if not problems else str(len(problems)) + ' problems'}"
    )
    for p in problems[:20]:
        print("  " + p)
    sys.exit(1 if problems else 0)
