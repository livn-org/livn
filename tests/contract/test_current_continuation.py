from __future__ import annotations

import contextlib
import gc
import os

import numpy as np
import pytest

from livn.backend import backend
from livn.stimulus import Stimulus
from testing import backend_supports, livn_test_env

pytestmark = [
    pytest.mark.needs("simulation"),
    pytest.mark.skipif(
        backend_supports("immutable"),
        reason="implicit continuation needs a mutable backend; diffrax passes run.state explicitly",
    ),
]

DT = 0.1
RUN_DT = 0.025
LEAD = 100.0
PULSE = 50.0
AFTER = 50.0
AMPLITUDE = 0.5  # nA


def _pulse(gids, duration: float, onset: float) -> Stimulus:
    values = np.zeros((round(duration / DT), len(gids)))
    first = round(onset / DT)
    values[first : first + round(PULSE / DT)] = AMPLITUDE
    return Stimulus.from_current(values, dt=DT, gids=gids)


def _spikes(split: bool):
    gc.collect()
    env = livn_test_env().init()
    try:
        env.apply_model_defaults()
        env.record_spikes()
        gids = np.asarray(env.active_gids())
        if split:
            lead = env.run(LEAD, dt=RUN_DT)
            run = env.run(
                PULSE + AFTER, stimulus=_pulse(gids, PULSE + AFTER, 0.0), dt=RUN_DT
            )
            ids = np.concatenate([lead.spike_ids, run.spike_ids])
            times = np.concatenate([lead.spike_times, run.spike_times + LEAD])
        else:
            total = LEAD + PULSE + AFTER
            run = env.run(total, stimulus=_pulse(gids, total, LEAD), dt=RUN_DT)
            ids, times = run.spike_ids, run.spike_times
    finally:
        with contextlib.suppress(Exception):
            env.close()
    ids, times = np.asarray(ids), np.asarray(times, dtype=np.float64)
    order = np.lexsort((times, ids))
    return ids[order], times[order]


@pytest.mark.timeout(600)
def test_a_current_pulse_in_a_continued_run_matches_one_run():
    ids, times = _spikes(split=False)
    driven = int(np.count_nonzero(times >= LEAD))
    assert driven >= 10, f"the pulse barely drives the cells ({driven} spikes)"

    split_ids, split_times = _spikes(split=True)
    assert split_ids.size == ids.size, (
        f"{split_ids.size} spikes in the continued run against {ids.size} in one run"
    )
    np.testing.assert_array_equal(split_ids, ids)

    adaptive = backend() == "brian2" and os.environ.get("LIVN_USE_LIBGSL") == "1"
    tolerance = RUN_DT + 1e-9 if adaptive else 1e-6
    np.testing.assert_allclose(split_times, times, rtol=0, atol=tolerance)
