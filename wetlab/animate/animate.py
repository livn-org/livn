"""Fill the animated-plan page with a scenario and a plan.

    python animate.py scenario.json plan.json page.html                                  # one plan
    python animate.py --many page.html 0 scn1.json plan1.json scn2.json plan2.json ...   # with a picker

The data and the 3D view (lab3d.js) are embedded in one HTML file. Play, speed buttons and a time slider run
the plan.
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from make_problem import bounds, random_cultures, step_id, step_label, waits  # noqa: E402


def data(scn, plan):
    cultures = scn.get("cultures") or random_cultures(scn)
    ticks = scn["ticks"]
    info = plan.get("info", {})
    by_name = {c["name"]: c for c in cultures}
    graph = waits(cultures)
    steps, edges = {}, []
    for (name, j), preds in graph.items():
        c = by_name[name]
        steps[step_id(name, j)] = {"label": step_label(name, j), "culture": name,
                                   "inc": f"{c['at'][0]}{scn['roles'].index(c['steps'][j]['role']) + 1}",
                                   "preds": [step_id(*p) for p in preds]}
        for p in preds:
            kind = 0 if p[0] == name else 1 if by_name[p[0]]["at"][0] == c["at"][0] else 2
            edges.append([step_id(*p), step_id(name, j), kind])
    count = [sum(1 for e in edges if e[2] == k) for k in range(3)]
    seed = f", seed {scn['random']['seed']}" if not scn.get("cultures") else ""
    lower = bounds(scn, cultures)["lower"]
    return {
        "subtitle": (f"{scn.get('name', 'wet lab')}{seed}: {len(steps)} steps, {count[0]} waits inside cultures, "
                     f"{count[1]} between cultures on one side, {count[2]} across sides. "
                     f"{info.get('preset', 'MR-TAPS')} plan, makespan {plan['makespan']} ticks "
                     f"(lower bound {lower})."),
        "steps": steps,
        "edges": edges,
        "slots": int(scn["per_side"]),
        "roles": scn["roles"],
        "ticks": ticks,
        "start": {m: int(slot.replace("slot", "")) for m, slot in scn["start"].items()},
        "cultures": [{"name": c["name"], "at": c["at"], "steps": len(c["steps"])} for c in cultures],
        "plan": [[r["start"], r["duration"], r["action"], r["arguments"], r["robots"]] for r in plan["plan"]],
        "makespan": plan["makespan"],
        "note": scn.get("note") or ("" if scn.get("cultures") else
                                    f"Test data: cultures drawn at random (seed {scn['random']['seed']}), not a lab protocol."),
    }


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


if __name__ == "__main__":
    if sys.argv[1] == "--many":
        # animate.py --many out.html FIRST scenario1 plan1 scenario2 plan2 ...: one page with an instance picker,
        # opening on pair number FIRST (counted from 0).
        out, first, pairs = sys.argv[2], int(sys.argv[3]), sys.argv[4:]
        sets = []
        for scn_path, plan_path in zip(pairs[::2], pairs[1::2]):
            scn, plan = load(scn_path), load(plan_path)
            entry = data(scn, plan)
            seed = f"seed {scn['random']['seed']}, " if not scn.get("cultures") else ""
            entry["title"] = f"{seed}{plan.get('info', {}).get('preset', 'MR-TAPS')}, makespan {plan['makespan']}"
            sets.append(entry)
        payload = {"sets": sets, "first": first}
    else:
        out = sys.argv[3]
        payload = data(load(sys.argv[1]), load(sys.argv[2]))
    template = (HERE / "plan_view.template.html").read_text(encoding="utf-8")
    marker = "/*__DATA__*/ null"
    if template.count(marker) != 1:
        raise SystemExit("template marker missing")
    page = template.replace(marker, json.dumps(payload, separators=(",", ":")))
    if "/*__LAB3D__*/" in page:  # the 3D view, kept as its own source file
        page = page.replace("/*__LAB3D__*/", (HERE / "lab3d.js").read_text(encoding="utf-8"))
    Path(out).write_text(page, encoding="utf-8", newline="\n")
