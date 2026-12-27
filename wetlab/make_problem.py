"""Write a wet-lab problem from a scenario file.

    python make_problem.py scenario.json problem.pddl
    python make_problem.py scenario.json --scan 200     # random seeds 1..200 with their lower bounds

The scenario gives the incubators per side, the roles (one per rail slot, the same on both sides), the
durations in ticks, where each manipulator starts, and the cultures. A culture sits in one incubator and has
steps. A step has a kind ("media", "replace" or "stim"), a role it needs, and the steps it must wait for
("after"). An entry of "after" is an index of an earlier step of the same culture (counted from 0), or
"<culture>.<n>" for step n of any culture (counted from 1, as the page shows it), so a step can wait for a
step of another culture on either side. A step waits for at most three steps, and the waits may not form a
cycle. Cells move forward only, from slot k to slot k+1 on one side, so a step's role may not be behind the
roles of the same culture's steps it waits for.

Without "cultures", "random" builds a seeded test instance: random starts, kinds and roles. Its optional
knobs shape the waits: "branch" and "join" are the chances that a step forks off an earlier step or joins two
open branches of its culture (otherwise the culture is a chain), "cross_culture" is the number of waits added
between cultures of one side (per side), and "cross_side" the number added across the two sides. A random
instance is test data, not a proposed protocol.
"""
import json
import random
import sys
from pathlib import Path

KINDS = {"media": "is-media", "replace": "is-replace", "stim": "is-stim"}
WAITS = 3  # predecessor slots per step in domain.pddl (pre1..pre3)


def step_id(culture, j):
    return f"t-{culture}-{j}"


def step_label(culture, j):
    return f"{culture}.{j + 1}"


def waits(cultures):
    """Every step's predecessors as {(culture, index): [(culture, index), ...]}."""
    known = {c["name"]: len(c["steps"]) for c in cultures}
    graph = {}
    for c in cultures:
        for j, step in enumerate(c["steps"]):
            after = step.get("after")
            items = [] if after is None else after if isinstance(after, list) else [after]
            preds = []
            for item in items:
                if isinstance(item, int):
                    if not 0 <= item < j:
                        raise SystemExit(f"{c['name']}: step {j} can only follow an earlier step of its culture")
                    preds.append((c["name"], item))
                else:
                    name, _, n = str(item).rpartition(".")
                    if name not in known or not n.isdigit() or not 1 <= int(n) <= known[name]:
                        raise SystemExit(f"{c['name']}: step {j} waits for unknown step {item!r}")
                    preds.append((name, int(n) - 1))
            if len(set(preds)) > WAITS:
                raise SystemExit(f"{c['name']}: step {j} waits for more than {WAITS} steps")
            graph[(c["name"], j)] = sorted(set(preds))
    return graph


def orders(cultures, roles, graph=None):
    """The waits plus the order that forward-only cells impose: within a culture, a step at an earlier role
    comes before a step at a later role. A wait between cultures may not contradict it."""
    graph = {k: list(v) for k, v in (graph or waits(cultures)).items()}
    for c in cultures:
        rank = [roles.index(s["role"]) for s in c["steps"]]
        for j in range(len(rank)):
            for i in range(len(rank)):
                if rank[i] < rank[j] and (c["name"], i) not in graph[(c["name"], j)]:
                    graph[(c["name"], j)].append((c["name"], i))
    return graph


def topological(graph):
    order, state = [], {}

    def visit(key):
        if state.get(key) == 1:
            raise SystemExit(f"the waits form a cycle through {step_label(*key)}")
        if state.get(key) == 2:
            return
        state[key] = 1
        for p in graph[key]:
            visit(p)
        state[key] = 2
        order.append(key)

    for key in sorted(graph):
        visit(key)
    return order


def ancestors(graph, key, seen=None):
    seen = set() if seen is None else seen
    for p in graph[key]:
        if p not in seen:
            seen.add(p)
            ancestors(graph, p, seen)
    return seen


def random_cultures(scn):
    spec = scn["random"]
    rng = random.Random(spec["seed"])
    shape = random.Random(f"{spec['seed']}-waits")  # separate stream: knobs left out give the old instances
    roles, per_side = scn["roles"], int(scn["per_side"])
    lo, hi = spec["length"]
    branch, join = spec.get("branch", 0), spec.get("join", 0)
    cultures = []
    for side in ("n", "s"):
        for k, start in enumerate(rng.sample(range(per_side), min(spec["per_side"], per_side))):
            length = rng.randint(lo, hi)
            picks = sorted(rng.randint(start, per_side - 1) for _ in range(length))
            steps, has_next = [], [False] * length
            for j, idx in enumerate(picks):
                if j == 0:
                    after = None
                else:
                    open_ends = [u for u in range(j) if not has_next[u]]
                    inner = [u for u in range(j) if has_next[u]]
                    draw = shape.random() if (branch or join) else 1.0
                    if draw < join and len(open_ends) >= 2:
                        after = sorted(shape.sample(open_ends, 2))
                    elif draw < join + branch and inner:
                        after = [shape.choice(inner)]
                    else:
                        after = [shape.choice(open_ends)] if (branch or join) else [j - 1]
                    for u in after:
                        has_next[u] = True
                steps.append({"kind": rng.choice(sorted(KINDS)), "role": roles[idx], "after": after})
            cultures.append({"name": f"c{side}{k + 1}", "at": f"{side}{start + 1}", "steps": steps})
    for count, same_side in ((spec.get("cross_culture", 0), True), (spec.get("cross_side", 0), False)):
        sides = ("n", "s") if same_side else (None,)
        for side in sides:
            add_cross(cultures, roles, shape, count, side)
    return cultures


def add_cross(cultures, roles, shape, count, side):
    """Add count waits between cultures: of one side (side given) or across the two sides (side None)."""
    by_name = {c["name"]: c for c in cultures}
    keys = [(c["name"], j) for c in cultures for j in range(len(c["steps"]))]
    added, tries = 0, 0
    while added < count and tries < 2000:
        tries += 1
        explicit = waits(cultures)
        graph = orders(cultures, roles, explicit)
        t = shape.choice(keys)
        u = shape.choice(keys)
        tc, uc = by_name[t[0]], by_name[u[0]]
        if t[0] == u[0] or len(explicit[t]) >= WAITS:
            continue
        if side is None and tc["at"][0] == uc["at"][0]:
            continue
        if side is not None and not (tc["at"][0] == side == uc["at"][0]):
            continue
        if u in ancestors(graph, t) or t in ancestors(graph, u):
            continue  # already ordered, or the new wait would close a cycle
        step = tc["steps"][t[1]]
        after = step["after"]
        after = [] if after is None else after if isinstance(after, list) else [after]
        step["after"] = after + [f"{u[0]}.{u[1] + 1}"]
        added += 1


def bounds(scn, cultures=None):
    """Lower bounds on the makespan: each manipulator's work, each incubator's busy time, and the longest
    chain of waits (with the cell moves a culture needs between its steps). Carriage travel is left out."""
    cultures = cultures or scn.get("cultures") or random_cultures(scn)
    ticks, roles = scn["ticks"], scn["roles"]
    dur = {"media": ticks["media"], "replace": ticks["replace"], "stim": ticks["stim"]}
    hop = ticks["transfer"] + ticks["per_slot"]
    arm, inc = {"n": 0, "s": 0}, {}
    by_name = {c["name"]: c for c in cultures}
    for c in cultures:
        side, start = c["at"][0], int(c["at"][1:]) - 1
        top = max([start] + [roles.index(s["role"]) for s in c["steps"]])
        arm[side] += (top - start) * hop
        for k in range(start, top):
            for name in (f"{side}{k + 1}", f"{side}{k + 2}"):
                inc[name] = inc.get(name, 0) + hop
        for s in c["steps"]:
            name = f"{side}{roles.index(s['role']) + 1}"
            inc[name] = inc.get(name, 0) + dur[s["kind"]]
            if s["kind"] != "stim":
                arm[side] += dur[s["kind"]]
    graph = orders(cultures, roles)
    role = lambda key: roles.index(by_name[key[0]]["steps"][key[1]]["role"])
    finish = {}
    for key in topological(graph):
        c = by_name[key[0]]
        start = int(c["at"][1:]) - 1
        ready = [(role(key) - start) * hop]
        for p in graph[key]:
            ready.append(finish[p] + ((role(key) - role(p)) * hop if p[0] == key[0] else 0))
        finish[key] = max(ready) + dur[c["steps"][key[1]]["kind"]]
    chain = max(finish.values()) if finish else 0
    # A step's earliest finish plus the manipulator work that must follow it (media and replace steps
    # ordered after it on one side; their cell moves are left out).
    after = {key: set() for key in graph}
    for key in reversed(topological(graph)):
        for p in graph[key]:
            after[p] |= after[key] | {key}
    tail = 0
    for key, later in after.items():
        for side in ("n", "s"):
            work = sum(dur[by_name[s[0]]["steps"][s[1]]["kind"]] for s in later
                       if by_name[s[0]]["at"][0] == side and by_name[s[0]]["steps"][s[1]]["kind"] != "stim")
            tail = max(tail, finish[key] + work)
    return {"arm": arm, "incubator": max(inc.values()) if inc else 0, "chain": chain, "tail": tail,
            "lower": max(max(arm.values()), max(inc.values()) if inc else 0, chain, tail)}


def build(scn):
    per_side, ticks, roles = int(scn["per_side"]), scn["ticks"], scn["roles"]
    if len(roles) != per_side:
        raise SystemExit("roles: one per rail slot")
    slots = [f"slot{k}" for k in range(1, per_side + 1)]
    sides = {"n": [f"n{k}" for k in range(1, per_side + 1)], "s": [f"s{k}" for k in range(1, per_side + 1)]}
    index = {name: k for side in sides.values() for k, name in enumerate(side)}
    cultures = scn.get("cultures") or random_cultures(scn)
    graph = waits(cultures)
    topological(orders(cultures, roles, graph))

    init, goal, steps, names = ["(done s0)"], [], ["s0"], []
    for side, manipulator in (("n", "m1"), ("s", "m2")):
        for k, inc in enumerate(sides[side]):
            init += [f"(reach {manipulator} {inc})", f"(sited {inc} {slots[k]})", f"(has-role {inc} {roles[k]})"]
            if k + 1 < per_side:
                init.append(f"(next {inc} {sides[side][k + 1]})")
    for culture in cultures:
        name, start = culture["name"], culture["at"]
        if start not in index:
            raise SystemExit(f"{name}: unknown incubator {start!r}")
        names.append(name)
        init.append(f"(in {name} {start})")
        for j, step in enumerate(culture["steps"]):
            if step["kind"] not in KINDS or step["role"] not in roles:
                raise SystemExit(f"{name}: step {j} has an unknown kind or role")
            preds = graph[(name, j)]
            idx = roles.index(step["role"])
            floor = max([index[start]] + [roles.index(culture["steps"][p[1]]["role"]) for p in preds if p[0] == name])
            if idx < floor:
                raise SystemExit(f"{name}: step {j} needs role {step['role']}, which is behind the cells")
            tid = step_id(name, j)
            steps.append(tid)
            init += [f"(step-of {tid} {name})", f"({KINDS[step['kind']]} {tid})", f"(needs {tid} {step['role']})"]
            ids = [step_id(*p) for p in preds] + ["s0"] * (WAITS - len(preds))
            init += [f"(pre{k + 1} {pid} {tid})" for k, pid in enumerate(ids)]
            goal.append(f"(done {tid})")
    for manipulator, slot in scn["start"].items():
        init.append(f"(at {manipulator} {slot})")
    for a, sa in enumerate(slots):
        for b, sb in enumerate(slots):
            if a != b:
                init.append(f"(= (travel {sa} {sb}) {abs(a - b) * ticks['per_slot']})")
    init += [f"(= (media-time) {ticks['media']})", f"(= (replace-time) {ticks['replace']})",
             f"(= (stim-time) {ticks['stim']})", f"(= (transfer-time) {ticks['transfer']})"]
    objects = ["m1 m2 - manipulator", f"{' '.join(sides['n'] + sides['s'])} - incubator", f"{' '.join(slots)} - slot",
               f"{' '.join(roles)} - role", f"{' '.join(names)} - culture", f"{' '.join(steps)} - step"]
    return (f"(define (problem {scn.get('name', 'wet-lab')}) (:domain wet-lab)\n"
            f" (:objects {' '.join(objects)})\n"
            f" (:init {' '.join(init)})\n"
            f" (:goal (and {' '.join(goal)})))\n")


def scan(scn, count):
    for seed in range(1, count + 1):
        trial = dict(scn, random=dict(scn["random"], seed=seed))
        cultures = random_cultures(trial)
        b = bounds(trial, cultures)
        edges = sum(len(v) for v in waits(cultures).values())
        busiest = max(b["arm"].values())
        print(f"seed {seed:3d}  steps {sum(len(c['steps']) for c in cultures):2d}  waits {edges:2d}  "
              f"arm {b['arm']['n']:3d}/{b['arm']['s']:3d}  incubator {b['incubator']:3d}  chain {b['chain']:3d}  "
              f"chain/arm {b['chain'] / busiest:.2f}  lower {b['lower']}")


if __name__ == "__main__":
    scenario = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    if sys.argv[2] == "--scan":
        scan(scenario, int(sys.argv[3]))
    else:
        Path(sys.argv[2]).write_text(build(scenario), encoding="utf-8", newline="\n")
