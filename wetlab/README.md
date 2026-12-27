# Wet-lab plans for MiV incubators

<p align="center">
  <img src="images/lab3d.gif" width="800" alt="3D replay of a plan: a manipulator on a rail picks a culture plate from one incubator, carries it to the next and changes its media">
  <br><em>Manipulator M2 moves the cells of culture cs4 from incubator S3 to S4, then changes their media.</em>
</p>

This folder models a wet lab where two manipulators on a rail serve MiV incubators, and it holds ten plans
for that lab with an animated page that replays them. The plans come from MR-TAPS, a multi-robot task
planner. It chooses the actions, the agent that runs each one and when each one starts, so that all the work
finishes as early as possible (the makespan). The planner is not part of this folder. The scripts here check
and replay the plans, and they need only the Python standard library.

## The wet lab

<p align="center">
  <img src="images/lab3d-overview.jpg" width="800" alt="3D overview of the lab: a rail with two carriage-mounted arms between four glass incubators on the north side and four on the south side">
</p>

Two manipulators share one rail. M1 serves the four north incubators N1–N4 and M2 the four south ones S1–S4.
Each incubator has a role (r1–r4, one per rail slot). A culture is a batch of cells in one incubator, and
each of its steps needs a role, so cells move forward from incubator to incubator. They go from slot *k* to
slot *k*+1 on their own side and never move back.

| Action | Done by | Ticks (example scenarios) |
|---|---|---|
| move along the rail | manipulator | 1 per slot |
| change media | manipulator | 6 |
| replace cells | manipulator | 8 |
| move cells to the next incubator | manipulator | 8, plus 1 for the slot |
| stimulate | incubator | 5 |

A step can wait for up to three other steps, in its own culture, in another culture on the same side, or on
the other side. An incubator runs one action at a time, so it is scheduled like a manipulator. The actions
are in [`domain.pddl`](domain.pddl) (PDDL 2.1, durative actions).

## The plans

[`plans/`](plans/) holds five random instances of [`scenario.deps.json`](scenario.deps.json), each solved
with two settings of the planner (LZ and H) for 60 s on one core. Each plan is the best one found by then.
The instances were picked from seeds 1–60 because their longest chain of waits is close to the busier
manipulator's work.

| seed | steps | lower bound | LZ | H |
|---:|---:|---:|---:|---:|
| 9 | 30 | 132 | 149 | 149 |
| 24 | 29 | 115 | 143 | 137 |
| 39 | 31 | 116 | 141 | 137 |
| 41 | 32 | 150 | 225 | 228 |
| 53 | 31 | 136 | 155 | 168 |

A plan file lists timed actions with the agents each one occupies:

```json
{"solved": true, "makespan": 225, "info": {"planner": "MR-TAPS", "preset": "LZ", ...}, "plan": [
    {"start": 0, "action": "transfer-cells", "arguments": ["m2", "cs2", "s1", "s2", "slot1", "slot2"],
     "robots": ["m2", "s1", "s2"], "duration": 9},
    ...
]}
```

## Check a plan

```bash
cd plans
python ../check_plan.py scenario-41.json plan-41-LZ.json
```

```text
makespan 225  lower bound 150 (arm 134/124, incubator 81, chain 134, chain then work 150)  busy m1 147 m2 127  OK
```

The check needs no planner, and every plan here passes it. It confirms the following.

- Every step runs once, in the incubator that holds its culture and has the step's role.
- No step starts before the steps it waits for are done.
- Durations match the scenario.
- A manipulator works only on its own side and only from the rail slot its carriage is at.
- Cells move forward one incubator at a time.
- No agent runs two actions at once, and the makespan is the last finish.

The lower bound is the largest of four bounds on the makespan.

- **arm** is each manipulator's media, replacement and cell-move work on its side.
- **incubator** is each incubator's busy time.
- **chain** is the longest chain of waits, with the cell moves a culture needs between its steps.
- **chain then work** is a step's earliest finish plus the manipulator work that must follow it on one side.

Carriage travel is left out, so the bound can be loose when an arm crosses the rail often.

## The plan page

<p align="center">
  <img src="images/top-view.png" width="800" alt="Top view of the lab above a schedule chart with one row per manipulator and incubator, and arrows for the waits between steps">
</p>

[`plans/page.html`](plans/page.html) replays all ten plans on one clock in a 3D view and a top view. Download
it and open it in a browser. Below the views a schedule shows each manipulator's and each incubator's
actions, with arrows for the waits. An arrow turns red while a step that is otherwise ready still waits for
a step of another culture. Play, the time slider, the camera presets (or drag to orbit) and a plan picker
control the replay. In 3D a transfer is a pick and place, a cell replacement swaps the plate through a tray
on the carriage, a media change dips a pipette, and stimulation makes the incubator glow. The 3D view loads
three.js 0.170 from jsDelivr, and without WebGL or a network connection the page shows only the top view.

To rebuild it, or to make a page for one plan:

```bash
python animate/animate.py scenario.json plan.json page.html
python animate/animate.py --many page.html 0 scn1.json plan1.json scn2.json plan2.json ...   # picker, opens on pair 0
```

## Scenarios

A scenario describes the lab and the work, and `make_problem.py` turns it into a PDDL problem for
`domain.pddl`.

```bash
python make_problem.py scenario.tiny.json problem.pddl
python make_problem.py scenario.deps.json --scan 60      # random seeds 1-60 with their lower bounds
```

```json
{
  "per_side": 4,
  "roles": ["r1", "r2", "r3", "r4"],
  "ticks": {"per_slot": 1, "media": 6, "replace": 8, "stim": 5, "transfer": 8},
  "start": {"m1": "slot1", "m2": "slot1"},
  "cultures": [
    {"name": "c1", "at": "n1", "steps": [{"kind": "media", "role": "r1"},
                                         {"kind": "stim", "role": "r2", "after": 0}]}
  ]
}
```

- `roles` gives one role per rail slot, the same on both sides, so incubator `n2` has role `r2`.
- `ticks` sets the durations. Moving cells to the next incubator takes `transfer` plus `per_slot`.
- A culture starts in incubator `at` (`n1`..`n4` or `s1`..`s4`). Each step has a `kind` (`media`, `replace`
  or `stim`) and the `role` of the incubator it runs in.
- `after` lists the steps a step waits for, at most three. An index (from 0) names an earlier step of the
  same culture, and `"cs1.2"` names step 2 (from 1, as the page shows it) of any culture on either side. The
  waits may not form a cycle, and a step's role may not be behind the roles of the steps of its own culture
  that it waits for.
- Without `cultures`, `random` builds a seeded test instance. `length` is the range of steps per culture,
  `branch` and `join` are the chances that a step forks off or joins branches of its culture, and
  `cross_culture` (per side) and `cross_side` are the numbers of waits added between cultures.

## Limits

- The scenarios are random test data, not lab protocols, and the durations are placeholders.
- Deadlines and time windows are not modelled.
- The motions inside each action in the 3D view are illustrative. The plan fixes only when each action runs.
  There is no collision model, so the two carriages may pass each other.

## Files

| Path | Contents |
|---|---|
| `domain.pddl` | the wet-lab actions |
| `make_problem.py` | scenario to PDDL problem, and the lower bounds |
| `check_plan.py` | checks a plan against its scenario |
| `animate/` | the page builder, its template and `lab3d.js` (the 3D view) |
| `scenario.tiny.json` | one culture with two steps |
| `scenario.example.json` | a random instance with chains of steps |
| `scenario.deps.json` | random instances with waits inside cultures, between cultures and across sides |
| `plans/` | the five instances, their ten plans and the page |
| `images/` | the pictures on this page |
