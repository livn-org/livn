from __future__ import annotations

import contextlib
import copy
import gc
import logging
import math
import os
import weakref
from collections import defaultdict
from typing import TYPE_CHECKING, Self

import numpy as np

from livn.backend._primitives import (
    checked,
    connection_table,
    noise_scale_state,
    scaled_noise,
)
from livn.backend.neuron import mechanisms
from livn.backend.neuron.cells import CellBuilder, CellHandle
from livn.backend.neuron.synapses import SynapseBuilder
from livn.cells import CellRegistry
from livn.run import Run
from livn.stimulus import Stimulus
from livn.types import Capability, Snapshot
from livn.types import Env as EnvProtocol
from livn.utils import NOISE_STREAM_STRIDE, P

if TYPE_CHECKING:
    from mpi4py import MPI

    from livn.io import IO
    from livn.types import Model, System

try:
    import mpi4py  # noqa: F401
    import neuron  # noqa: F401
except ImportError as _missing:
    raise ImportError(
        "NEURON is missing, see https://livn-org.github.io/livn/installation/#advanced-setup"
    ) from _missing

logger = logging.getLogger(__name__)
logger.setLevel(os.getenv("LIVN_NEURON_LOGGING", "WARNING"))

BLOCK_MARGIN = 4


def _widen_block(previous, previous_start, n_rows, start_step, end_step, dtype):
    """A zeroed block spanning the previous one and `[start_step, end_step)`."""
    lo, hi = start_step, end_step
    if previous is not None:
        lo = min(lo, previous_start)
        hi = max(hi, previous_start + previous.shape[1])
    block = np.zeros((n_rows, hi - lo), dtype=dtype)
    if previous is not None:
        at = previous_start - lo
        block[: previous.shape[0], at : at + previous.shape[1]] = previous
    return block, lo


def _prune_block(block, start, idx):
    """Drop the columns more than BLOCK_MARGIN behind `idx`, keeping the last."""
    if block is None:
        return None, 0
    drop = min(idx - BLOCK_MARGIN - start, block.shape[1] - 1)
    if drop <= 0:
        return block, start
    return block[:, drop:].copy(), start + drop


def _held_column(block, start, idx):
    """The block's column at step `idx`, holding the last one after its end."""
    at = min(idx, start + block.shape[1] - 1) - start
    if at < 0:
        return np.zeros(block.shape[0], dtype=block.dtype)
    return block[:, at]


_SNAPSHOT = (
    "t",
    "_dt",
    "_noise_stream",
    "_plasticity_enabled",
    "_stim_rows",
    "_stim_backed_rows",
    "_stim_unbacked_warned",
    "_stim_clamps",
    "_stim_clamp_rows",
    "_stim_driven",
    "_stim_junctions",
    "_stim_j_row_a",
    "_stim_j_row_b",
    "_stim_j_clamp_a",
    "_stim_j_clamp_b",
    "_stim_j_inv_r",
    "_stim_mode",
    "_stim_plays",
    "_stim_play_times",
    "_stim_sources",
    "_stim_block",
    "_stim_block_start",
    "_stim_bounds",
    "_stim_streams",
    "_stim_idle",
    "_stim_dt",
    "_stim_step",
    "_stim_last_key",
    "_opsin_rows",
    "_opsin_pps",
    "_opsin_block",
    "_opsin_block_start",
    "_opsin_dt",
    "_opsin_step",
    "_iclamp_rows",
    "_iclamp_pps",
    "_iclamp_block",
    "_iclamp_block_start",
    "_iclamp_dt",
    "_iclamp_step",
)


def _snapshot_copy(value):
    if isinstance(value, dict):
        return dict(value)
    if isinstance(value, set):
        return set(value)
    if isinstance(value, list):
        return [dict(v) if isinstance(v, dict) else v for v in value]
    return value


def _mechanism_names(h, kind: int) -> list[str]:
    kinds = h.MechanismType(kind)
    names = []
    for index in range(int(kinds.count())):
        kinds.select(index)
        name = h.ref("")
        kinds.selected(name)
        names.append(name[0])
    return names


def _assigned_names(h, mechanism: str) -> list[str]:
    standard = h.MechanismStandard(mechanism, 2)
    names = []
    for index in range(int(standard.count())):
        name = h.ref("")
        standard.name(name, index)
        names.append(name[0])
    return names


class _EnvCallback:
    __slots__ = ("_env", "_flag", "_method")

    def __init__(self, env: Env, method: str, flag: str):
        self._env = weakref.ref(env)
        self._method = method
        self._flag = flag

    @property
    def env(self) -> Env | None:
        return self._env()

    @property
    def alive(self) -> bool:
        return self._env() is not None

    def __call__(self) -> None:
        env = self._env()
        if env is not None:
            getattr(env, self._method)()


_REGISTERED_CALLBACKS: list[_EnvCallback] = []


def _is_density_mechanism(h, name: str) -> bool:
    types = h.MechanismType(0)
    ref = h.ref("")
    for i in range(int(types.count())):
        types.select(i)
        types.selected(ref)
        if ref[0] == name:
            return True
    return False


def _register_callback(cvode, callback: _EnvCallback) -> None:
    cvode.extra_scatter_gather(0, callback)
    _REGISTERED_CALLBACKS.append(callback)


def _unregister_callback(cvode, callback: _EnvCallback) -> None:
    try:
        cvode.extra_scatter_gather_remove(callback)
    except Exception:
        logger.debug("failed to remove a cvode callback", exc_info=True)
    with contextlib.suppress(ValueError):
        _REGISTERED_CALLBACKS.remove(callback)


def _sweep_dead_callbacks(cvode) -> None:
    for callback in [c for c in _REGISTERED_CALLBACKS if not c.alive]:
        _unregister_callback(cvode, callback)


def _claim_callbacks(cvode, env: Env) -> None:
    """Take the process's cvode callbacks away from every other `Env`.

    There is one NEURON interpreter per process and `init()` claims it: it
    calls `pc.gid_clear()` and rebuilds every section. A previous `Env` that
    was never closed -- a test that raised mid-run still holds one alive
    through its traceback -- otherwise keeps its callbacks on the shared
    cvode, where they fire inside *this* env's `psolve` and report the dead
    env's stimulus as this one's error.
    """
    # a snapshot: _unregister_callback mutates _REGISTERED_CALLBACKS
    for callback in [c for c in _REGISTERED_CALLBACKS if c.env is not env]:
        other = callback.env
        _unregister_callback(cvode, callback)
        if other is not None:
            setattr(other, callback._flag, False)


def _overrides_init_ic(cell) -> bool:
    fn = getattr(cell, "init_ic", None)
    if fn is None:
        return False
    owner = getattr(fn, "__self__", None)
    if owner is None:
        return True  # a plain function set as an attribute
    return getattr(type(owner), "init_ic", None) is not getattr(fn, "__func__", None)


_SUBWORLD_SIZE: int | None = None


def _partition_subworlds(pc, subworld_size: int) -> None:
    global _SUBWORLD_SIZE

    wanted = int(subworld_size)
    if wanted == _SUBWORLD_SIZE:
        return
    if _SUBWORLD_SIZE is not None:
        raise RuntimeError(
            f"this process already partitioned the world into subworld size {_SUBWORLD_SIZE}; "
            f"this cannot change to requested size {wanted} without re-init."
        )
    pc.subworlds(wanted)
    _SUBWORLD_SIZE = wanted


def _parallel_context():
    return mechanisms.configure(None).pc


class Env(EnvProtocol):
    capabilities = Capability.spec(
        Capability.SIMULATION,
        Capability.MPI,
        Capability.NOISE,
        Capability.REPLAYABLE_NOISE,
        Capability.PLASTICITY,
        Capability.EXTRACELLULAR_STIMULUS,
        "per_gid_voltage:cpu",
        "snapshot:cpu",
        target=lambda: "coreneuron" if mechanisms.coreneuron_requested() else "cpu",
    )

    @classmethod
    def partition(cls, ranks_per_env: int = 1, comm: MPI.Intracomm | None = None):
        del comm  # pc.subworlds is over MPI_COMM_WORLD, whatever we were handed
        _partition_subworlds(_parallel_context(), int(ranks_per_env))

    @classmethod
    def finalize(cls) -> None:
        _parallel_context().done()

    @property
    def rank(self) -> int:
        return int(self.pc.id())

    def __init__(
        self,
        system: System | str | int,
        model: Model | None = None,
        io: IO | None = None,
        seed: int | None = 123,
        comm: MPI.Intracomm | None = None,
    ):
        from mpi4py import MPI

        from livn.system import resolve

        self.seed = seed
        self._select_spec = None
        self._select_method = "first"
        self._select_bounds = None
        self._selection: dict[str, object] | None = None
        self._selected_gids: set[int] | None = None
        self.comm = comm if comm is not None else MPI.COMM_WORLD
        self.system = resolve(system, comm=comm)
        self.model = (
            model if model is not None else self.system.default_model(comm=comm)
        )
        self.io = io if io is not None else self.system.default_io(comm=comm)
        self.store_kind = "auto"

        self.duration = None

        mech_dir = self.model.neuron_mechanisms_directory()
        if mech_dir is not None:
            self._compile_mechanisms(mech_dir)
        self._h = mechanisms.configure(mech_dir)
        self.pc = self._h.pc
        self._require_comm_spans_solve_domain()

        # graph state
        self.cells = CellRegistry(self, comm=self.comm)
        self._noise_stream = 0
        self._noise_epoch = 0  # counts reseeds, so a restore knows to re-key
        self._detectors: dict[int, dict] = {}  # gid -> {filter,in_nc,out_nc}
        self._detector_gid_base = 0
        self.syn = None
        self.conn = None
        self._input_vecstims: dict[int, object] = {}
        self._input_spike_vecs: dict[int, object] = {}
        self._pop_code: dict[str, int] = {}
        self._mech_code: dict[str, int] = {}
        self._receptor_code: dict[str, int] = {}
        self._sectype_code: dict[str, int] = {}
        self._mech_id_to_name: dict[int, str] = {}
        self._wplastic_slot: dict[str, int] = {}
        self._stdp_syn_rows = np.empty(0, dtype=np.int64)
        self._stdp_conn_rows = np.empty(0, dtype=np.int64)

        # plasticity / noise / weight-recording state
        self._plasticity_enabled = False
        self._flucts: dict[str, tuple] = {}
        self._noise_state: dict = {}
        self.w_recs: dict[tuple, object] = {}
        self._weight_nc_refs: dict[tuple, object] = {}
        self._weight_rec_dt = 0.1
        self._weight_recording_active = False
        self._w_rec_times = None

        # recording buffers (spike times/ids on this host, per-(gid, sec) traces)
        self.t_vec = self._h.Vector()
        self.id_vec = self._h.Vector()
        self._spike_gids: set[int] = set()
        self.v_recs: dict[tuple[int, int], object] = {}
        self.v_sections: dict[tuple[int, int], str] = {}
        self.v_dt: dict[str, float] = {}
        self.i_recs: dict[tuple[int, int], object] = {}
        self.i_sections: dict[tuple[int, int], str] = {}
        self.i_dt: dict[str, float] = {}

        # sim state
        self.t = 0.0
        # membrane potential the simulation initializes from at the next
        # (re)initialization; see the ``v_init`` property
        self._v_init = -75.0
        self._dt: float | None = None
        # dt whose 2*dt floor is currently applied to the NetCon delays (the
        # builder pre-applies DEFAULT_DT; re-applied only when run() uses another)
        from livn.backend.neuron.synapses import DEFAULT_DT

        self._delay_floor_dt: float = DEFAULT_DT
        self._closed = False

        self._refractory_period = (
            float(self.model.neuron_refractory_period())
            if hasattr(self.model, "neuron_refractory_period")
            else 0.0
        )

        self._celsius = (
            float(self.model.neuron_celsius())
            if hasattr(self.model, "neuron_celsius")
            else 36.0
        )
        self._h.celsius = self._celsius

        # Extracellular stimulus
        self._stim_rows: dict[tuple[int, int], int] = {}
        self._stim_clamps: list = []
        self._stim_clamp_rows: dict[tuple[int, int], int] = {}
        self._stim_driven: set[int] = set()
        self._stim_junctions: list[tuple[int, int, int, int, float]] = []
        self._stim_backed_rows: set[int] = set()
        self._stim_unbacked_warned = False
        self._stim_j_row_a = np.empty(0, dtype=np.int64)
        self._stim_j_row_b = np.empty(0, dtype=np.int64)
        self._stim_j_clamp_a = np.empty(0, dtype=np.int64)
        self._stim_j_clamp_b = np.empty(0, dtype=np.int64)
        self._stim_j_inv_r = np.empty(0, dtype=np.float64)
        self._stim_mode: str | None = None
        self._stim_plays: list = []
        self._stim_play_times = None
        self._stim_sources: list[dict] = []
        self._stim_block: np.ndarray | None = None
        self._stim_block_start = 0
        self._stim_bounds: tuple[float, float] | None = None
        self._stim_streams: list[dict] = []
        self._stim_idle = False
        self._stim_dt: float | None = None
        self._stim_step = 0
        self._stim_last_key: int | None = None
        self._stim_registered = False
        self._stim_cb = _EnvCallback(self, "_update_extracellular", "_stim_registered")
        self._opsin_cb = _EnvCallback(self, "_update_opsin_phi", "_opsin_registered")

        # opsin (irradiance) stimulus block
        # (gid, sec_id) -> the point process, or each segment's mechanism
        self._opsin_refs: dict[tuple[int, int], list] = {}
        self._opsin_variable = "phi"
        self._opsin_units = "photon_flux"
        # (gid, sec_id, site index) -> block row; _opsin_pps holds the sites in row order
        self._opsin_rows: dict[tuple[int, int, int], int] = {}
        self._opsin_pps: list = []
        self._opsin_block: np.ndarray | None = None
        self._opsin_block_start = 0
        self._opsin_dt: float | None = None
        self._opsin_step = 0
        self._opsin_registered = False

        # current-clamp (IClamp) stimulus block with one IClamp on the soma per gid,
        # amplitude (nA) updated per step like the extracellular block
        # gid -> block row; _iclamp_pps holds the clamps in row order
        self._iclamp_rows: dict[int, int] = {}
        self._iclamp_pps: list = []
        self._iclamp_block: np.ndarray | None = None
        self._iclamp_block_start = 0
        self._iclamp_dt: float | None = None
        self._iclamp_step = 0
        self._iclamp_registered = False
        self._iclamp_cb = _EnvCallback(self, "_update_iclamp", "_iclamp_registered")

    def selection(self, select, method: str = "first", bounds=None) -> Self:
        if self.cells:
            raise RuntimeError("selection() must be called before init()")
        self._select_spec = select
        self._select_method = method
        self._select_bounds = bounds
        return self

    @property
    def selection_name(self) -> str | None:
        spec = self._select_spec
        return spec if isinstance(spec, str) else None

    def init(self) -> Self:
        _claim_callbacks(self._h.cvode, self)
        self.pc.gid_clear()
        self._detector_gid_base = self._detector_gid_base_for(self.system)
        builder = CellBuilder(self.system, self.model, self.pc, self.comm)

        ignored = (
            set(self.model.ignored_populations())
            if hasattr(self.model, "ignored_populations")
            else set()
        )
        # only populations with a cell factory are simulated biophysically while
        # any other source population is driven as an external VecStim input
        factories = set(self.model.neuron_cells().keys())
        buildable = [
            p for p in self.system.populations if p not in ignored and p in factories
        ]
        self._resolve_selection(buildable)

        if self._selection is None:
            simulated_pops = set(buildable)
        else:
            simulated_pops = {
                p for p in buildable if len(self._selection.get(p, [])) > 0
            }

        for pop in buildable:
            if pop not in simulated_pops:
                continue
            sel = None
            if self._selection is not None:
                sel = {int(g) for g in self._selection.get(pop, [])}
            cells = builder.build_local(pop, selection=sel)
            self.cells.add(
                pop,
                {gid: CellHandle(self, pop, gid, cell) for gid, cell in cells.items()},
            )
            for gid, cell in cells.items():
                self._register_cell(gid, cell)

        self._h.define_shape()

        sb = SynapseBuilder(
            self.system,
            self.model,
            self.pc,
            self.comm,
            store=self.store_kind,
            selected_gids=self._selected_gids,
            simulated_pops=simulated_pops,
            io_size=int(self.pc.nhost()),
        )
        (
            self.syn,
            self.conn,
            self._pop_code,
            self._mech_code,
            self._sectype_code,
            self._input_vecstims,
            self._receptor_code,
        ) = sb.build(self.cells)
        self.store_kind = sb.store_kind  # resolved value when store="auto"
        from livn.weights import connection_scales

        # per-connection strength spread, applied wherever a weight is set
        self._wscale = connection_scales(
            self.model, self.conn, self.syn, self._pop_code
        )
        self._index_plastic_synapses()
        self._insert_opsins()

        self.pc.set_maxstep(10)
        return self

    def _insert_opsins(self) -> None:
        """Insert the opsin on the sections named by the model.

        Enabled when the model exposes ``neuron_opsin_config()`` though the opsins sit
        idle (no light) until an ``input_mode="irradiance"`` stimulus drives them.
        A point process (RhO3c) goes at the middle of each section, a density
        mechanism (ChR2H134R) on every segment; either way the stimulus sets the
        config's ``variable`` (default ``phi``) in its ``units`` (default
        ``photon_flux``) every step.
        """
        if not hasattr(self.model, "neuron_opsin_config"):
            return
        cfg = self.model.neuron_opsin_config()
        if not cfg:
            return
        mech_name = cfg.get("mechanism", "RhO3c")
        populations = cfg.get("populations", list(self.cells.keys()))
        target_sections = set(cfg.get("sections", ["soma"]))
        params = cfg.get("params", {})
        density = _is_density_mechanism(self._h, mech_name)
        mech = None if density else getattr(self._h, mech_name, None)
        if mech is None and not density:
            logger.warning("opsin mechanism %s not available", mech_name)
            return
        self._opsin_variable = cfg.get("variable", "phi")
        self._opsin_units = cfg.get("units", "photon_flux")

        for pop in populations:
            for gid, cell in self.cells.get(pop, {}).items():
                sections = getattr(cell, "sections", None)
                if sections is None:
                    continue
                for sec_id, sec in enumerate(sections):
                    sec_name = sec.name().split(".")[-1]
                    if sec_name not in target_sections:
                        continue
                    if density:
                        sec.insert(mech_name)
                        sites = [getattr(seg, mech_name) for seg in sec]
                    else:
                        sites = [mech(sec(0.5))]
                    for site in sites:
                        for pname, value in params.items():
                            setattr(site, pname, value)
                    self._opsin_refs[(int(gid), sec_id)] = sites

    def _index_plastic_synapses(self) -> None:
        """Precompute which mechanisms and rows are plastic / have a w_plastic slot"""
        rules = self.model.neuron_synapse_rules()
        self._mech_id_to_name = {v: k for k, v in self._mech_code.items()}
        self._wplastic_slot: dict[str, int] = {}
        plastic_ids: set[int] = set()
        for name, mid in self._mech_code.items():
            netcon_params = rules.get(name, {}).get("netcon_params", {})
            if "w_plastic" in netcon_params:
                self._wplastic_slot[name] = int(netcon_params["w_plastic"])
                plastic_ids.add(mid)

        if self.syn is not None and self.syn.size:
            self._stdp_syn_rows = np.flatnonzero(
                np.isin(self.syn.mech_id, list(plastic_ids))
            )
        else:
            self._stdp_syn_rows = np.empty(0, dtype=np.int64)
        if self.conn is not None and self.conn.size:
            self._stdp_conn_rows = np.flatnonzero(
                np.isin(self.conn.mech_id, list(plastic_ids))
            )
        else:
            self._stdp_conn_rows = np.empty(0, dtype=np.int64)

    def _resolve_selection(self, buildable: list[str]) -> None:
        self._selection = self.system.selection(
            self._select_spec,
            populations=buildable,
            seed=self.seed,
            method=self._select_method,
            bounds=self._select_bounds,
        )
        if self._selection is None:
            self._selected_gids = None
        else:
            self._selected_gids = {
                int(g) for gids in self._selection.values() for g in gids
            }

    @staticmethod
    def _detector_gid_base_for(system) -> int:
        ranges = getattr(system, "population_ranges", None) or {}
        try:
            highest = max(int(start) + int(count) for start, count in ranges.values())
        except (ValueError, TypeError):
            highest = 0
        return max(highest, int(getattr(system, "num_neurons", 0) or 0)) + 1

    def _register_cell(self, gid: int, cell) -> None:
        """Register the gid with a spike detector.

        When the model requests a refractory period and the ``SpikeFilter``
        mechanism is available, the threshold detector on the cell's spike source
        (the distal axon where the model names it, else the soma) is routed
        through it, otherwise a plain threshold NetCon is used.
        """
        h = self._h
        self.pc.set_gid2node(gid, self.rank)

        source = cell.spike_source()
        source_sec = source.sec

        use_filter = self._refractory_period > 0
        if use_filter and not hasattr(h, "SpikeFilter"):
            raise RuntimeError(
                f"{type(self.model).__name__} sets a {self._refractory_period} ms "
                "refractory period but its mechanisms do not provide `SpikeFilter`"
            )
        if use_filter:
            spike_filter = h.SpikeFilter()
            spike_filter.tref = float(self._refractory_period)
            in_nc = h.NetCon(source._ref_v, spike_filter, sec=source_sec)
            in_nc.threshold = float(cell.threshold)
            in_nc.delay = 0.0
            in_nc.weight[0] = 1.0
            out_nc = h.NetCon(spike_filter, None)
            out_nc.delay = max(2.0 * 0.025, 1e-3)
            out_nc.weight[0] = 1.0
            self.pc.cell(gid, out_nc)
            detector_gid = self._detector_gid_base + int(gid)
            self.pc.set_gid2node(detector_gid, self.rank)
            self.pc.cell(detector_gid, in_nc)
            self._detectors[gid] = {
                "filter": spike_filter,
                "in_nc": in_nc,
                "out_nc": out_nc,
            }
        else:
            det = h.NetCon(source._ref_v, None, sec=source_sec)
            det.threshold = float(cell.threshold)
            self.pc.cell(gid, det)
            self._detectors[gid] = {"out_nc": det}

    def active_populations(self) -> list[str]:
        ignored: set[str] = set()
        if hasattr(self.model, "ignored_populations"):
            ignored = set(self.model.ignored_populations())
        return [p for p in self.system.populations if p not in ignored]

    def _record_spikes(self, population: str) -> Self:
        for gid in self.cells.get(population, {}):
            gid = int(gid)
            if gid in self._spike_gids:
                continue
            self.pc.spike_record(gid, self.t_vec, self.id_vec)
            self._spike_gids.add(gid)
        return self

    def _refuse_under_coreneuron(self, what: str) -> None:
        if mechanisms.coreneuron_requested():
            raise RuntimeError(
                f"{what} cannot be recorded under CoreNEURON: it runs the solve "
                "in its own memory and does not carry per-timestep range "
                "recordings back, so the trace would come back as a single "
                "sample of the initial state with nothing to say it had. Spike "
                "recording does come back. Unset LIVN_CORENEURON to record it."
            )

    def _record_voltage(
        self, population: str, dt: float, gids=None, sections=None
    ) -> Self:
        self._refuse_under_coreneuron("voltage")
        previous = self.v_dt.get(population)
        if previous is not None and abs(previous - dt) > 1e-12 and self.v_recs:
            raise ValueError(
                f"{population} voltage is already being recorded at dt="
                f"{previous} ms, so asking for {dt} ms would leave two "
                "resolutions in one channel; call clear() first"
            )
        self.v_dt[population] = dt
        wanted = None if sections is None else {str(s) for s in sections}
        for gid, cell in self.cells.get(population, {}).items():
            if gids is not None and int(gid) not in gids:
                continue
            for sec_id, sec in enumerate(cell.sections):
                name = sec.name().split(".")[-1]
                if wanted is not None and name not in wanted:
                    continue
                if (int(gid), sec_id) in self.v_recs:
                    continue  # already recording this compartment
                vec = self._h.Vector()
                vec.record(sec(0.5)._ref_v, dt)
                self.v_recs[(int(gid), sec_id)] = vec
                self.v_sections[(int(gid), sec_id)] = name
        return self

    def _record_membrane_current(self, population: str, dt: float) -> Self:
        self._refuse_under_coreneuron("membrane current")
        cells = self.cells.get(population, {})
        if not cells:
            return self  # enabling fast_imem with no sections asserts in psolve
        spn = self.recording_sections_per_cell(population)
        if not spn:
            return self
        self._h.cvode.use_fast_imem(1)
        self.i_dt[population] = dt
        for gid, cell in cells.items():
            for sec_id, sec in enumerate(cell.sections[:spn]):
                if (int(gid), sec_id) in self.i_recs:
                    continue
                vec = self._h.Vector()
                vec.record(sec(0.5)._ref_i_membrane_, dt)
                self.i_recs[(int(gid), sec_id)] = vec
                self.i_sections[(int(gid), sec_id)] = sec.name().split(".")[-1]
        return self

    def clear_recordings(self) -> Self:
        self.t_vec.resize(0)
        self.id_vec.resize(0)
        for vec in self.v_recs.values():
            vec.resize(0)
        for vec in self.i_recs.values():
            vec.resize(0)
        return self

    def run(
        self,
        duration,
        stimulus: Stimulus | None = None,
        dt: float | None = None,
        **kwargs,
    ):
        h = self._h
        self.duration = duration
        current_time = self.t
        self._prune_stim(current_time)
        self._stim_idle = False
        self._stim_last_key = None

        if mechanisms.coreneuron_requested():
            if self._stim_mode is None:
                self._stim_mode = "play"
            if not self._stim_clamps:
                self._prearm_stim_drives()

        stimulus = Stimulus.from_arg(stimulus, env=self, duration=duration)
        stimuli = {} if stimulus is None else stimulus.groups()
        for stimulus in stimuli.values():
            stimulus = self.model.prepare_stimulus(stimulus)
            if stimulus.input_mode == "irradiance":
                self._setup_opsin_stimulus(stimulus, current_time)
            elif stimulus.input_mode == "current":
                self._setup_iclamp(stimulus, current_time)
            elif stimulus.input_mode == "extracellular":
                self._setup_extracellular(stimulus, current_time)
            else:
                raise ValueError(
                    f"the neuron backend has no mechanism for a "
                    f"{stimulus.input_mode!r} stimulus"
                )

        if self._stim_mode == "play":
            self._play_window(current_time, duration)

        first_run = self.t == 0
        requested_dt = (
            dt if dt is not None else (self._dt if self._dt is not None else 0.025)
        )
        if (
            not first_run
            and self._dt is not None
            and abs(requested_dt - self._dt) > 1e-12
        ):
            raise ValueError("Cannot change dt mid-simulation; call clear() first.")
        if first_run:
            self._dt = requested_dt
            self._apply_delay_floor(requested_dt)
        self._stim_step = round(current_time / self._dt)
        self._opsin_step = round(current_time / self._dt)
        self._iclamp_step = round(current_time / self._dt)
        self._apply_iclamp()  # the callback sets each later step's

        self.clear_recordings()

        if first_run:
            h.celsius = self._celsius
            h.v_init = self._v_init
            h.stdinit()
            h.secondorder = 2
            h.dt = requested_dt
            self.pc.timeout(600.0)
            self.apply_init_ic()
            h.finitialize(h.v_init)
            h.finitialize(h.v_init)
        else:
            self.pc.timeout(600.0)

        target_time = self.t + duration
        if self._weight_recording_active and self._weight_nc_refs:
            w_dt = self._weight_rec_dt
            while h.t < target_time - w_dt / 2:
                self.pc.psolve(min(h.t + w_dt, target_time))
                self._sample_weights()
            if h.t < target_time - 1e-6:
                self.pc.psolve(target_time)
        else:
            self.pc.psolve(target_time)
        self.t = target_time

        ii, tt, iv, v, sv, im, mp, sm = self._collect(current_time)
        self.duration = None

        return self._finish_extracellular(
            Run(t0=current_time, duration=duration)
            .add_spikes(ii, tt)
            .add_voltage(iv, v, dt=self.voltage_recording_dt, sections=sv)
            .add_current(im, mp, dt=self.membrane_current_recording_dt, sections=sm)
        )

    def _collect(self, current_time: float):
        """Assemble recorded buffers into the (it, tt, iv, v, im, mp) format."""
        tt = np.array(self.t_vec.as_numpy(), copy=True)
        ii = np.asarray(self.id_vec.as_numpy(), dtype=np.uint32)
        if current_time != 0.0 and tt.size > 0:
            tt = tt - current_time
            tt[tt < 0.0] = 0.0

        if self.v_recs:
            iv = np.asarray([gid for (gid, _sec) in self.v_recs], dtype=np.uint32)
            sv = np.asarray([self.v_sections[key] for key in self.v_recs])
            v = np.array(
                [rec.as_numpy() for rec in self.v_recs.values()], dtype=np.float32
            )
        else:
            iv = v = sv = None

        im = mp = sm = None
        T = max((len(rec) for rec in self.i_recs.values()), default=0)
        if T:
            im = np.asarray(self.recording_coordinates(simulated_only=True))[
                :, 0
            ].astype(np.int32)
            # i_membrane_ (fast_imem) is absolute nA per segment -> microampere
            mp = np.zeros((len(im), T), dtype=np.float32)
            names = []
            section_of = {}
            for row, gid in enumerate(im):
                sec_id = section_of.get(int(gid), 0)
                section_of[int(gid)] = sec_id + 1
                names.append(self._section_name(int(gid), sec_id))
                rec = self.i_recs.get((int(gid), sec_id))
                if rec is None:
                    continue
                arr = np.asarray(rec.as_numpy(), dtype=np.float32) * 1e-3
                n = min(arr.shape[0], T)
                mp[row, :n] = arr[:n]
            sm = np.asarray(names)

        return ii, tt, iv, v, sv, im, mp, sm

    def _section_name(self, gid: int, sec_id: int) -> str:
        name = self.i_sections.get((gid, sec_id))
        if name is not None:
            return name
        cell = self._find_cell(gid)
        if cell is not None and sec_id < len(cell.sections):
            return cell.sections[sec_id].name().split(".")[-1]
        return str(sec_id)

    def _apply_delay_floor(self, dt: float) -> None:
        """Ensure every NetCon delay is >= 2*dt."""
        if self.conn is None or self.conn.size == 0:
            return
        if abs(dt - self._delay_floor_dt) <= 1e-12:
            # builder pre-applies the default floor, so only needed if different dt
            return
        floor = 2.0 * dt
        phys = self.conn.delay  # physical delays (float32[C])
        store = self.conn.store
        for index, row in zip(*(a.tolist() for a in self.conn.netcons()), strict=True):
            d = float(phys[row])
            store.get(index).delay = d if d > floor else floor
        self._delay_floor_dt = dt

    def _compile_mechanisms(self, directory: str) -> None:
        error = None
        failure = None
        if self.comm.Get_rank() == 0:
            try:
                mechanisms.compile_mechanisms(directory)
            except Exception as e:
                error = e
                failure = f"{type(e).__name__}: {e}"

        if self.comm.Get_size() > 1:
            failure = self.comm.bcast(failure, root=0)

        if failure is None:
            return

        if error is not None:
            raise error

        raise RuntimeError(
            f"compiling the mechanisms in {directory} failed on rank 0, so this "
            f"rank has nothing to load: {failure}"
        )

    def _require_comm_spans_solve_domain(self) -> None:
        if self.comm is None:
            return

        solve_size = int(self.pc.nhost())
        comm_size = int(self.comm.Get_size())
        if comm_size == solve_size:
            return

        raise ValueError(
            f"Env was given a communicator of size {comm_size}, but NEURON's "
            f"ParallelContext solves over {solve_size} ranks. finitialize and "
            "psolve are collective over the ParallelContext, so the two must "
            "match or the simulation deadlocks. Pass the communicator the whole "
            "solve runs on, or carve the job to match it by calling "
            "livn.parallel.partition(<ranks per Env>) before building any Env."
        )

    def apply_init_ic(self) -> None:
        """Pin each cell's resting current, initializing once per potential."""
        ic_cells = []
        for cells in self.cells.values():
            for cell in cells.values():
                if not callable(getattr(cell, "init_ic", None)):
                    continue
                resting = getattr(cell, "resting_potential", None)
                v_rest = resting() if callable(resting) else None
                if v_rest is None and not _overrides_init_ic(cell):
                    continue
                ic_cells.append(cell)

        # grouped by potential, not collapsed to one call
        by_potential: dict[float, list] = {}
        separable = True
        for cell in ic_cells:
            resting = getattr(cell, "resting_potential", None)
            v_rest = resting() if callable(resting) else None
            if v_rest is None or not callable(getattr(cell, "measure_ic", None)):
                separable = False
                break
            if _overrides_init_ic(cell):
                separable = False
                break
            by_potential.setdefault(float(v_rest), []).append(cell)

        parallel = int(self.pc.nhost()) > 1 and self.comm is not None
        if parallel:
            from mpi4py import MPI

            separable = self.comm.allreduce(separable, op=MPI.LAND)

        if separable:
            potentials = set(by_potential)
            if parallel:
                for other in self.comm.allgather(potentials):
                    potentials |= other
            for v_rest in sorted(potentials):
                self._h.finitialize(v_rest)
                for cell in by_potential.get(v_rest, ()):
                    cell.measure_ic()
            return

        local_n = len(ic_cells)
        n_iter = local_n
        if parallel:
            n_iter = self.comm.allreduce(local_n, op=MPI.MAX)

        for i in range(n_iter):
            if i < local_n:
                ic_cells[i].init_ic()
            else:
                # balancing collective call (state reset only; ic params persist
                # and the final finitialize in run() re-initializes)
                self._h.finitialize(self._h.v_init)

    def _setup_extracellular(self, stimulus: Stimulus, current_time: float) -> None:
        n_neurons = len(self.active_neuron_coordinates())
        if stimulus.gids is None:
            if len(stimulus) % max(1, n_neurons):
                raise ValueError(
                    f"stimulus has {len(stimulus)} channels, which is not a "
                    f"whole number of sections per neuron over {n_neurons} "
                    "neurons, so its gids cannot be inferred. Please pass "
                    "`gids` naming the cell each channel belongs to"
                )
            stimulus.gids = np.repeat(
                self.active_gids(), max(1, len(stimulus) // max(1, n_neurons))
            )
        if self._stim_dt is None:
            self._stim_dt = stimulus.dt
        elif not math.isclose(self._stim_dt, stimulus.dt, rel_tol=0.0, abs_tol=1e-12):
            raise ValueError("Stimulus dt mismatch; call clear() before rerunning")

        declares = getattr(self.model, "stimulus_bounds", None)
        self._stim_bounds = declares(stimulus.input_mode) if declares else None

        start_step = round(current_time / stimulus.dt)
        rows, columns = self._stim_rows_for(stimulus)
        if not rows:
            return

        if self._stim_mode is None:
            self._stim_mode = (
                "play" if mechanisms.coreneuron_requested() else "callback"
            )

        if self._stim_mode == "play":
            self._stim_sources.append(
                {
                    "stimulus": stimulus,
                    "rows": np.asarray(rows, dtype=np.int64),
                    "columns": np.asarray(columns, dtype=np.int64),
                    "start_step": int(start_step),
                    "n_steps": round(stimulus.duration / stimulus.dt),
                }
            )
            return

        if stimulus.deferred:
            self._install_stim_stream(stimulus, rows, columns, start_step)
        else:
            self._install_stim_block(stimulus, rows, columns, start_step)

        if not self._stim_registered:
            _register_callback(self._h.cvode, self._stim_cb)
            self._stim_registered = True

    def _stim_row(self, gid: int, section_id: int) -> int:
        key = (int(gid), int(section_id))
        row = self._stim_rows.get(key)
        if row is None:
            row = len(self._stim_rows)
            self._stim_rows[key] = row
        return row

    def _stim_rows_for(self, stimulus: Stimulus) -> tuple[list, list]:
        """`(block rows, stimulus columns)` for what this rank can drive."""
        rows, columns, touched = [], [], set()
        for column, (gid, section_id) in enumerate(stimulus.columns()):
            if not self.pc.gid_exists(gid):
                continue
            cell = self._find_cell(gid)
            if cell is None or section_id >= len(cell.sections):
                continue
            rows.append(self._stim_row(gid, section_id))
            columns.append(column)
            touched.add(int(gid))
        self._stim_backed_rows.update(rows)
        if touched:
            self._build_stim_drives(touched)
        else:
            self._compile_stim_junctions()
        return rows, columns

    def _build_stim_drives(self, gids) -> None:
        h = self._h
        for gid in sorted(gids):
            if gid in self._stim_driven:
                continue
            self._stim_driven.add(gid)
            cell = self._find_cell(gid)
            couplings = getattr(cell, "axial_couplings", None)
            if cell is None or not callable(couplings):
                continue
            for index_a, seg_a, index_b, seg_b, resistance in couplings():
                clamps = []
                for index, seg in ((index_a, seg_a), (index_b, seg_b)):
                    key = (int(gid), int(index))
                    which = self._stim_clamp_rows.get(key)
                    if which is None:
                        clamp = h.IClamp(seg)
                        clamp.delay = 0.0
                        clamp.dur = 1e9  # amp is what carries the command
                        clamp.amp = 0.0
                        which = len(self._stim_clamps)
                        self._stim_clamps.append(clamp)
                        self._stim_clamp_rows[key] = which
                    clamps.append(which)
                self._stim_junctions.append(
                    (
                        self._stim_row(gid, index_a),
                        self._stim_row(gid, index_b),
                        clamps[0],
                        clamps[1],
                        1.0 / float(resistance),
                    )
                )

        self._compile_stim_junctions()

    def _compile_stim_junctions(self) -> None:
        backed = self._stim_backed_rows
        kept = [
            junction
            for junction in self._stim_junctions
            if junction[0] in backed and junction[1] in backed
        ]
        dropped = len(self._stim_junctions) - len(kept)
        if dropped and backed and not self._stim_unbacked_warned:
            self._stim_unbacked_warned = True
            logger.warning(
                "%d of %d axial junctions are not driven: the stimulus does not "
                "reach both of their sections, and driving them would inject a "
                "field difference against an unsampled 0 mV. Have %s."
                "stimulus_coordinates() name every section that appears in "
                "axial_couplings() to drive them all",
                dropped,
                len(self._stim_junctions),
                type(self.model).__name__ if self.model is not None else "the model",
            )

        if kept:
            j = np.asarray(kept, dtype=np.float64)
            self._stim_j_row_a = j[:, 0].astype(np.int64)
            self._stim_j_row_b = j[:, 1].astype(np.int64)
            self._stim_j_clamp_a = j[:, 2].astype(np.int64)
            self._stim_j_clamp_b = j[:, 3].astype(np.int64)
            self._stim_j_inv_r = j[:, 4]
        else:
            self._stim_j_row_a = np.empty(0, dtype=np.int64)
            self._stim_j_row_b = np.empty(0, dtype=np.int64)
            self._stim_j_clamp_a = np.empty(0, dtype=np.int64)
            self._stim_j_clamp_b = np.empty(0, dtype=np.int64)
            self._stim_j_inv_r = np.empty(0, dtype=np.float64)

    def _stim_currents(self, block) -> np.ndarray:
        currents = np.zeros((len(self._stim_clamps), block.shape[1]), dtype=np.float64)
        if len(self._stim_j_inv_r):
            delta = (
                block[self._stim_j_row_b] - block[self._stim_j_row_a]
            ) * self._stim_j_inv_r[:, None]
            np.add.at(currents, self._stim_j_clamp_a, delta)
            np.add.at(currents, self._stim_j_clamp_b, -delta)
        return currents

    def _prearm_stim_drives(self) -> None:
        """Give every local junction a clamp before the first `finitialize`."""
        gids = {int(g) for cells in self.cells.values() for g in cells}
        if gids:
            self._build_stim_drives(gids)

    def _render_stim_window(self, start_step: int, steps: int) -> np.ndarray:
        """The field over `[start_step, start_step + steps)`, in mV."""
        from livn.stimulus import check_bounds

        field = np.zeros((len(self._stim_rows), steps), dtype=np.float64)
        for source in self._stim_sources:
            stimulus = source["stimulus"]
            first = max(start_step, source["start_step"])
            last = min(start_step + steps, source["start_step"] + source["n_steps"])
            if last <= first:
                continue
            lo = first - source["start_step"]
            hi = last - source["start_step"]
            if stimulus.deferred:
                values = np.asarray(stimulus.window(lo * stimulus.dt, hi * stimulus.dt))
            else:
                values = np.asarray(stimulus.array)[lo:hi]
            if values.shape[0] == 0:
                continue
            check_bounds(values, self._stim_bounds, stimulus.input_mode, stimulus.units)
            n = min(values.shape[0], last - first)
            at = first - start_step
            field[source["rows"], at : at + n] += values[:n][:, source["columns"]].T
        return field

    def _stim_delivered_over(self, start_step: int, steps: int) -> bool:
        stop = start_step + steps
        return any(
            min(stop, source["start_step"] + source["n_steps"])
            > max(start_step, source["start_step"])
            for source in self._stim_sources
        )

    def _play_window(self, current_time: float, duration: float) -> None:
        """Point the plays at the window this run covers."""
        if not self._stim_clamps:
            return
        h = self._h
        stim_dt = float(self._stim_dt or 1.0)
        start_step = round(current_time / stim_dt)
        steps = max(2, math.ceil(duration / stim_dt) + 2)

        if not self._stim_delivered_over(start_step, steps):
            steps = 2

        from livn.io import MAX_STIMULUS_GB_ENV
        from livn.io.base import _max_stimulus_bytes

        rows = len(self._stim_rows)
        held = (2.0 * len(self._stim_clamps) + rows) * steps * 8.0
        limit = _max_stimulus_bytes()
        if held > limit:
            raise MemoryError(
                f"delivering {duration:g} ms in one run needs a "
                f"[{steps:,} x {rows:,}] field and a "
                f"[{2 * steps:,} x {len(self._stim_clamps):,}] play of 8-byte "
                f"values, {held / 2**30:.1f} GiB, over the "
                f"{limit / 2**30:.1f} GiB ceiling.\n"
                "Under CoreNEURON the command is handed over before the solve "
                "rather than computed during it. Run the protocol in pieces "
                f"or raise {MAX_STIMULUS_GB_ENV} (in GiB)."
            )

        field = self._render_stim_window(start_step, steps)
        times, currents = self._stim_play_arrays(field, start_step, stim_dt)

        if not self._stim_plays:
            self._stim_play_times = h.Vector(times)
            for row, clamp in zip(currents, self._stim_clamps, strict=True):
                vector = h.Vector(row)
                vector.play(clamp._ref_amp, self._stim_play_times, True)
                self._stim_plays.append(vector)
            return

        self._stim_play_times.from_python(times)
        for row, vector in zip(currents, self._stim_plays, strict=True):
            vector.from_python(row)

    def _stim_play_arrays(self, field, start_step: int, stim_dt: float):
        steps = int(field.shape[1])
        currents = self._stim_currents(field)
        sample_times = (np.arange(steps, dtype=np.float64) + start_step) * stim_dt

        dt = float(self._dt or 0.025)
        if stim_dt <= dt or steps < 2:
            return sample_times + dt, currents

        times = np.empty(2 * steps, dtype=np.float64)
        times[0::2] = sample_times + dt
        times[1::2] = sample_times + stim_dt
        return times, np.repeat(currents, 2, axis=1)

    def _apply_stim_column(self, col) -> None:
        """Drive the clamps from a field column, in mV.

        The equivalent current at compartment j is the sum over its neighbours
        of `(V_e,k - V_e,j) / R_jk`; mV over MOhm is nA, which is what
        `IClamp.amp` wants.
        """
        delta = (col[self._stim_j_row_b] - col[self._stim_j_row_a]) * self._stim_j_inv_r
        amps = np.zeros(len(self._stim_clamps), dtype=np.float64)
        np.add.at(amps, self._stim_j_clamp_a, delta)
        np.add.at(amps, self._stim_j_clamp_b, -delta)
        for clamp, amp in zip(self._stim_clamps, amps.tolist(), strict=True):
            clamp.amp = amp

    def _silence_stim(self) -> None:
        for clamp in self._stim_clamps:
            clamp.amp = 0.0

    def _install_stim_block(self, stimulus, rows, columns, start_step) -> None:
        """Hold the command, indexed `[section, step - _stim_block_start]`."""
        from livn.stimulus import check_bounds

        values = np.asarray(stimulus.array)
        check_bounds(values, self._stim_bounds, stimulus.input_mode, stimulus.units)
        dtype = np.promote_types(values.dtype, np.float32)
        previous = self._stim_block
        if previous is not None:
            dtype = np.promote_types(dtype, previous.dtype)

        block, lo = _widen_block(
            previous,
            self._stim_block_start,
            len(self._stim_rows),
            start_step,
            start_step + values.shape[0],
            dtype,
        )
        at = start_step - lo
        for row, column in zip(rows, columns, strict=False):
            block[row, at : at + values.shape[0]] = values[:, column]
        self._stim_block = block
        self._stim_block_start = lo

    def _install_stim_stream(self, stimulus, rows, columns, start_step) -> None:
        from livn.stimulus import chunk_bytes

        itemsize = np.dtype(np.float64).itemsize
        chunk_steps = max(1, int(chunk_bytes() // max(1, stimulus.width * itemsize)))

        self._stim_streams.append(
            {
                "stimulus": stimulus,
                "rows": np.asarray(rows, dtype=np.int64),
                "columns": np.asarray(columns, dtype=np.int64),
                "start_step": start_step,
                "n_steps": round(stimulus.duration / stimulus.dt),
                "chunk_steps": chunk_steps,
                "chunk": None,
                "chunk_start": 0,
                "chunk_stop": 0,
            }
        )

    def _prune_stim(self, current_time: float) -> None:
        if self._stim_dt:
            idx = int(current_time / self._stim_dt)
            self._stim_block, self._stim_block_start = _prune_block(
                self._stim_block, self._stim_block_start, idx
            )
            self._stim_streams = [
                stream
                for stream in self._stim_streams
                if idx < stream["start_step"] + stream["n_steps"]
            ]
        if self._opsin_dt:
            idx = int(current_time / self._opsin_dt)
            self._opsin_block, self._opsin_block_start = _prune_block(
                self._opsin_block, self._opsin_block_start, idx
            )
        if self._iclamp_dt:
            idx = int(current_time / self._iclamp_dt)
            self._iclamp_block, self._iclamp_block_start = _prune_block(
                self._iclamp_block, self._iclamp_block_start, idx
            )

    def _update_extracellular(self) -> None:
        if self._closed or not self._stim_clamps:
            return
        block = self._stim_block
        streams = self._stim_streams
        if block is None and not streams:
            if not self._stim_idle:
                self._silence_stim()
                self._stim_idle = True
            return

        current_time = self._stim_step * (self._dt or 0.025)
        idx = int(current_time / self._stim_dt) if self._stim_dt else 0
        self._stim_step += 1

        start = self._stim_block_start
        key = idx if streams else min(idx, start + block.shape[1] - 1)
        if key == self._stim_last_key:
            return
        self._stim_last_key = key

        if not streams:
            col = _held_column(block, start, key)
        else:
            col = np.zeros(len(self._stim_rows), dtype=np.float64)
            if block is not None:
                held = _held_column(block, start, idx)
                col[: len(held)] = held
            for stream in streams:
                self._accumulate_stim_stream(stream, idx, col)

        # skip the conversion and the clamp writes when the field is all zero
        if not col.any():
            if not self._stim_idle:
                self._silence_stim()
                self._stim_idle = True
            return

        self._stim_idle = False
        self._apply_stim_column(col)

    def _accumulate_stim_stream(self, stream, idx: int, col) -> None:
        offset = idx - stream["start_step"]
        if offset >= stream["n_steps"]:
            stream["chunk"] = None
            stream["chunk_start"] = stream["chunk_stop"] = 0
            return
        if offset < 0:
            return

        if not stream["chunk_start"] <= idx < stream["chunk_stop"]:
            self._refill_stim_stream(stream, idx)
            if not stream["chunk_start"] <= idx < stream["chunk_stop"]:
                return
        col[stream["rows"]] += stream["chunk"][:, idx - stream["chunk_start"]]

    def _refill_stim_stream(self, stream, idx: int) -> None:
        from livn.stimulus import check_bounds

        stimulus = stream["stimulus"]
        first = max(idx, stream["start_step"])
        start = (first - stream["start_step"]) * stimulus.dt
        stop = min(start + stream["chunk_steps"] * stimulus.dt, stimulus.duration)

        rendered = np.asarray(stimulus.window(start, stop))
        check_bounds(rendered, self._stim_bounds, stimulus.input_mode, stimulus.units)
        if rendered.shape[0] == 0:
            stream["chunk"] = None
            stream["chunk_start"] = stream["chunk_stop"] = 0
            return

        stream["chunk"] = np.ascontiguousarray(
            rendered[:, stream["columns"]].T, dtype=np.float64
        )
        stream["chunk_start"] = first
        stream["chunk_stop"] = first + rendered.shape[0]

    def _soma_seg(self, cell):
        """Middle segment of the cell's soma section (fallback: first section)."""
        for sec in getattr(cell, "sections", []):
            if sec.name().split(".")[-1] == "soma":
                return sec(0.5)
        return cell.sections[0](0.5)

    def _setup_iclamp(self, stimulus: Stimulus, current_time: float) -> None:
        """Give each stimulated cell one soma IClamp and write its amplitude (nA)
        into a block that `_update_iclamp` applies every step.

        Not `Vector.play`: a continuous play is armed by `finitialize`, so one
        installed in a continued run (t > 0) barely drives the cell."""
        if stimulus.gids is None:
            stimulus.gids = self.active_gids()
        if self._iclamp_dt is None:
            self._iclamp_dt = stimulus.dt
        elif not math.isclose(self._iclamp_dt, stimulus.dt, rel_tol=0.0, abs_tol=1e-12):
            raise ValueError("Stimulus dt mismatch; call clear() before rerunning")
        h = self._h
        start_step = round(current_time / stimulus.dt)

        pending: list[tuple[int, np.ndarray]] = []
        for gid, _section_id, series in stimulus:
            gid = int(gid)
            if not self.pc.gid_exists(gid):
                continue
            row = self._iclamp_rows.get(gid)
            if row is None:
                cell = self._find_cell(gid)
                if cell is None:
                    continue
                ic = h.IClamp(self._soma_seg(cell))
                ic.delay = 0.0
                ic.dur = 1e9  # amp is driven per step
                ic.amp = 0.0
                row = len(self._iclamp_pps)
                self._iclamp_rows[gid] = row
                self._iclamp_pps.append(ic)
            pending.append((row, np.asarray(series, dtype=np.float64)))

        if not pending:
            return

        block, lo = _widen_block(
            self._iclamp_block,
            self._iclamp_block_start,
            len(self._iclamp_pps),
            start_step,
            start_step + max(len(v) for _row, v in pending),
            np.float64,
        )
        at = start_step - lo
        for row, values in pending:
            block[row, at : at + len(values)] += values
        self._iclamp_block = block
        self._iclamp_block_start = lo

        if not self._iclamp_registered:
            _register_callback(h.cvode, self._iclamp_cb)
            self._iclamp_registered = True

    def _update_iclamp(self) -> None:
        # runs after step s, so it sets what step s + 1 holds
        self._iclamp_step += 1
        self._apply_iclamp()

    def _apply_iclamp(self) -> None:
        """Hold the sample under step `_iclamp_step`'s midpoint, 0 past the end."""
        block = self._iclamp_block
        if block is None or self._closed or not self._iclamp_pps:
            return
        idx = int((self._iclamp_step + 0.5) * self._dt / self._iclamp_dt)
        at = idx - self._iclamp_block_start
        col = block[:, at] if 0 <= at < block.shape[1] else np.zeros(block.shape[0])
        for i, clamp in enumerate(self._iclamp_pps):
            clamp.amp = float(col[i])

    def _setup_opsin_stimulus(self, stimulus: Stimulus, current_time: float) -> None:
        if not self._opsin_refs:
            raise ValueError(
                "Stimulus has input_mode='irradiance' but no opsins are attached; "
                "configure the model's neuron_opsin_config()."
            )
        phi_stim = stimulus.convert_to(self._opsin_units)
        if phi_stim.gids is None:
            phi_stim.gids = self.active_gids()
        if self._opsin_dt is None:
            self._opsin_dt = phi_stim.dt
        elif not math.isclose(self._opsin_dt, phi_stim.dt, rel_tol=0.0, abs_tol=1e-12):
            raise ValueError("Stimulus dt mismatch; call clear() before rerunning")

        start_step = round(current_time / phi_stim.dt)

        # one row per site, reused by every install that drives it
        pending: list[tuple[int, np.ndarray]] = []
        for gid, section_id, series in phi_stim:
            gid, section_id = int(gid), int(section_id)
            values = np.asarray(series, dtype=np.float64)
            for k, site in enumerate(self._opsin_refs.get((gid, section_id), ())):
                row = self._opsin_rows.get((gid, section_id, k))
                if row is None:
                    row = len(self._opsin_pps)
                    self._opsin_rows[(gid, section_id, k)] = row
                    self._opsin_pps.append(site)
                pending.append((row, values))

        if not pending:
            return

        block, lo = _widen_block(
            self._opsin_block,
            self._opsin_block_start,
            len(self._opsin_pps),
            start_step,
            start_step + max(len(v) for _row, v in pending),
            np.float64,
        )
        at = start_step - lo
        for row, values in pending:
            block[row, at : at + len(values)] = values
        self._opsin_block = block
        self._opsin_block_start = lo

        if not self._opsin_registered:
            _register_callback(self._h.cvode, self._opsin_cb)
            self._opsin_registered = True

    def _update_opsin_phi(self) -> None:
        block = self._opsin_block
        if block is None or self._closed or not self._opsin_pps:
            return
        current_time = self._opsin_step * (self._dt or 0.025)
        idx = int(current_time / self._opsin_dt) if self._opsin_dt else 0
        col = _held_column(block, self._opsin_block_start, idx)
        variable = self._opsin_variable
        for i, site in enumerate(self._opsin_pps):
            setattr(site, variable, float(col[i]))
        self._opsin_step += 1

    def _find_cell(self, gid: int):
        for cells in self.cells.values():
            if gid in cells:
                return cells[gid]
        return None

    @property
    def weight_names(self) -> list[str]:
        if self.conn is None:
            return []

        pop_of = {code: name for name, code in self._pop_code.items()}
        sec_of = {code: name for name, code in self._sectype_code.items()}
        receptor_of = {code: name for name, code in self._receptor_code.items()}

        # (post, pre, section, receptor) by name
        built = {
            (pop_of[po], pop_of[pr], sec_of[ds], receptor_of[rc])
            for po, pr, ds, rc in zip(
                self.conn.post_pop.tolist(),
                self.conn.pre_pop.tolist(),
                self.conn.dest_sectype.tolist(),
                self.conn.receptor.tolist(),
                strict=False,
            )
        }
        if self.comm is not None and self.comm.Get_size() > 1:
            for other in self.comm.allgather(built):
                built |= other

        names = []
        for (
            post,
            pre,
            _config_section,
            syn_name,
            _,
        ) in self.system.synapse_projections():
            for sec_type in sorted(
                {s for (po, pr, s, r) in built if (po, pr, r) == (post, pre, syn_name)}
            ):
                name = f"{post}_{pre}-{sec_type}-{syn_name}-weight"
                if name not in names:
                    names.append(name)
        return names

    def admissible_params(self, cells: bool = False) -> dict[str, list[str]]:
        import inspect

        found: dict[str, list[str]] = {}

        found["weights"] = list(self.weight_names)

        sites = set()
        if self.syn is not None and self.syn.size:
            post_pop = np.full(self.syn.size, -1, dtype=np.int16)
            if self.conn is not None and self.conn.size:
                post_pop[self.conn.syn_row] = self.conn.post_pop
            pop_of = {code: name for name, code in self._pop_code.items()}
            sec_of = {code: name for name, code in self._sectype_code.items()}
            mech_of = {code: name for name, code in self._mech_code.items()}
            receptor_of = {code: name for name, code in self._receptor_code.items()}
            for pp, sec, receptor, mech in zip(
                post_pop.tolist(),
                self.syn.dest_sectype.tolist(),
                self.syn.receptor.tolist(),
                self.syn.mech_id.tolist(),
                strict=False,
            ):
                if pp < 0 or pp not in pop_of:
                    continue
                sites.add(
                    (
                        pop_of[pp],
                        sec_of.get(sec, ""),
                        receptor_of.get(receptor, ""),
                        mech_of.get(mech, ""),
                    )
                )
        if self.comm is not None and self.comm.Get_size() > 1:
            for other in self.comm.allgather(sites):
                sites |= other

        rules = self.model.neuron_synapse_rules()
        mechanisms: list[str] = []
        for post, sec, receptor, pp_name in sorted(sites):
            if not sec or not pp_name:
                continue
            for param in (rules.get(pp_name) or {}).get("mech_params") or []:
                name = f"{post}-{sec}-{receptor}-{param}"
                if name not in mechanisms:
                    mechanisms.append(name)
        found["mechanisms"] = mechanisms

        noise: list[str] = []
        if hasattr(self.model, "neuron_noise_mechanism") and hasattr(
            self.model, "neuron_noise_configure"
        ):
            skip = {"self", "population", "mechanism", "state"}
            noise = [
                f"noise-{p}"
                for p in inspect.signature(self.model.neuron_noise_configure).parameters
                if p not in skip
            ]
        found["noise"] = noise

        found["cells"] = (
            [f"cells-{name}" for name in self.cells.get_params()] if cells else []
        )

        return found

    def _receptor_mask(self, table, syn_name: str) -> np.ndarray:
        if syn_name in self._receptor_code:
            return table.receptor == self._receptor_code[syn_name]
        if syn_name in self._mech_code:
            return table.mech_id == self._mech_code[syn_name]
        return np.zeros(table.size, dtype=bool)

    def _set_synapse_mech_params(self, params: dict) -> Self:
        """Set mechanism parameters on synaptic point processes."""
        from livn.types import SynapticParam

        if self.syn is None or self.syn.size == 0:
            return self

        post_pop = np.full(self.syn.size, -1, dtype=np.int16)
        if self.conn is not None and self.conn.size:
            post_pop[self.conn.syn_row] = self.conn.post_pop

        for key, value in params.items():
            try:
                p = SynapticParam.from_string(key)
            except ValueError:
                continue
            name = p.param_path
            if not isinstance(name, str):
                continue
            if p.source is not None:
                raise ValueError(
                    f"{key!r} names a source, but {name!r} is a property of the "
                    f"point process, which every source targeting that site "
                    f"shares. Drop the source: "
                    f"{p.population}-{p.sec_type}-{p.syn_name}-{name}"
                )

            mask = np.ones(self.syn.size, dtype=bool)
            if p.population is not None and p.population in self._pop_code:
                mask &= post_pop == self._pop_code[p.population]
            if p.syn_name is not None:
                mask &= self._receptor_mask(self.syn, p.syn_name)
            if p.sec_type is not None:
                if p.sec_type in self._sectype_code:
                    mask &= self.syn.dest_sectype == self._sectype_code[p.sec_type]
                else:
                    mask &= False

            for row in np.flatnonzero(mask):
                attribute = self.syn.attribute(int(row), name)
                if attribute is None:
                    continue
                pp = self.syn.store.get(int(row))
                if hasattr(pp, attribute):
                    setattr(pp, attribute, float(value))
        return self

    def set_weights(self, weights: dict) -> Self:
        from livn.types import SynapticParam

        mech = {}
        for key in list(weights):
            try:
                path = SynapticParam.from_string(key).param_path
            except ValueError:
                continue
            if isinstance(path, str) and path != "weight":
                mech[key] = weights.pop(key)
        if mech:
            self._set_synapse_mech_params(mech)

        if self.conn is None or self.conn.size == 0:
            return self
        for key, val in weights.items():
            try:
                p = SynapticParam.from_string(key)
            except ValueError:
                continue
            mask = np.ones(self.conn.size, dtype=bool)
            if p.population is not None and p.population in self._pop_code:
                mask &= self.conn.post_pop == self._pop_code[p.population]
            if p.source is not None and p.source in self._pop_code:
                mask &= self.conn.pre_pop == self._pop_code[p.source]
            if p.syn_name is not None:
                mask &= self._receptor_mask(self.conn, p.syn_name)
            if p.sec_type is not None:
                if p.sec_type in self._sectype_code:
                    mask &= self.conn.dest_sectype == self._sectype_code[p.sec_type]
                else:
                    # sec_type names a destination section that this network
                    # has no synapses on -> selects nothing
                    mask &= False
            idx = np.flatnonzero(mask)
            scaled = float(val) * self._connection_scales()[idx]
            self.conn.weight[idx] = scaled
            for i, w in zip(idx, scaled, strict=True):
                nc = self.conn.netcon(int(i))
                nc.weight[int(self.conn.wslot[i])] = float(w)
        return self

    def _connection_scales(self) -> np.ndarray:
        scales = getattr(self, "_wscale", None)
        if scales is None or len(scales) != self.conn.size:
            scales = np.ones(self.conn.size, dtype=np.float64)
        factor = getattr(self, "_conn_factor", None)
        if factor is not None and len(factor) == self.conn.size:
            scales = scales * factor
        return scales

    def get_weights(self) -> dict:
        weights: dict[tuple, float] = {}
        for gid, syn_id, mech_name, _pp, nc in self._iter_stdp_connections():
            slot = self._wplastic_slot.get(mech_name, 2)
            weights[(int(gid), int(syn_id), mech_name)] = float(nc.weight[slot])
        return weights

    def normalize_weights(self, target: float | None = None) -> Self:
        from livn.weights import normalize_weights

        rows = []
        weight, w_min, w_max, group = [], [], [], []
        for gid, _syn_id, mech_name, pp, nc in self._iter_stdp_connections():
            slot = self._wplastic_slot.get(mech_name, 2)
            rows.append((nc, slot))
            weight.append(float(nc.weight[slot]))
            w_min.append(float(pp.w_min))
            w_max.append(float(pp.w_max))
            group.append(int(gid))
        if not rows:
            return self
        new_w = normalize_weights(
            np.asarray(weight),
            np.asarray(w_min),
            np.asarray(w_max),
            np.asarray(group),
            target=target,
        )
        for (nc, slot), w in zip(rows, new_w, strict=False):
            nc.weight[slot] = float(w)
        return self

    def record_weights(self, dt: float = 0.1) -> Self:
        h = self._h
        self._weight_rec_dt = dt
        self._weight_nc_refs = {}
        for gid, syn_id, mech_name, _pp, nc in self._iter_stdp_connections():
            slot = self._wplastic_slot.get(mech_name, 2)
            key = (int(gid), int(syn_id), mech_name)
            self._weight_nc_refs[key] = (nc, slot)
            self.w_recs.setdefault(key, h.Vector())
        if self._w_rec_times is None:
            self._w_rec_times = h.Vector()
        self._weight_recording_active = True
        return self

    def _sample_weights(self) -> None:
        if self._w_rec_times is not None:
            self._w_rec_times.append(float(self._h.t))
        for key, (nc, slot) in self._weight_nc_refs.items():
            self.w_recs[key].append(float(nc.weight[slot]))

    def _iter_stdp_point_processes(self):
        if self.syn is None:
            return
        for row in self._stdp_syn_rows:
            row = int(row)
            pp = self.syn.store.get(row)
            name = self._mech_id_to_name.get(int(self.syn.mech_id[row]))
            yield int(self.syn.post_gid[row]), int(self.syn.syn_id[row]), name, pp

    def _iter_stdp_connections(self):
        if self.conn is None:
            return
        for row in self._stdp_conn_rows:
            row = int(row)
            syn_row = int(self.conn.syn_row[row])
            pp = self.syn.store.get(syn_row)
            nc = self.conn.netcon(row)
            name = self._mech_id_to_name.get(int(self.conn.mech_id[row]))
            yield (
                int(self.syn.post_gid[syn_row]),
                int(self.syn.syn_id[syn_row]),
                name,
                pp,
                nc,
            )

    def enable_plasticity(self, config: dict | None = None) -> Self:
        if config is None:
            config = (
                self.model.neuron_plasticity_defaults()
                if hasattr(self.model, "neuron_plasticity_defaults")
                else {}
            )

        per_population = bool(config) and isinstance(next(iter(config.values())), dict)
        mech_to_group: dict[str, str] = {}
        if per_population and hasattr(self.model, "neuron_plasticity_mechanism_groups"):
            for group, mechs in self.model.neuron_plasticity_mechanism_groups().items():
                for m in mechs:
                    mech_to_group[m] = group

        for _gid, _syn_id, mech_name, pp in self._iter_stdp_point_processes():
            if per_population:
                group = mech_to_group.get(mech_name)
                group_config = config.get(group, {}) if group else {}
            else:
                group_config = config
            for param, value in group_config.items():
                if hasattr(pp, param):
                    setattr(pp, param, value)
            pp.plasticity_on = 1

        self._plasticity_enabled = True
        return self

    def disable_plasticity(self) -> Self:
        for _gid, _syn_id, _mech_name, pp in self._iter_stdp_point_processes():
            pp.plasticity_on = 0
        self._plasticity_enabled = False
        return self

    def set_noise(self, noise: dict) -> Self:
        if not hasattr(self.model, "neuron_noise_mechanism"):
            return self
        self._noise_state.update(noise)
        merged = self._noise_by_population(dict(self._noise_state))
        for population, cells in self.cells.items():
            for gid, cell in cells.items():
                for idx, sec in enumerate(cell.sections):
                    sec.push()
                    key = f"{gid}-{idx}"
                    fluct, state = self._flucts.get(key, (None, None))
                    if fluct is None:
                        fluct, state = self.model.neuron_noise_mechanism(
                            sec(0.5), gid=int(gid), index=int(idx), seed=self.seed
                        )
                        self._flucts[key] = (fluct, state)
                    self.model.neuron_noise_configure(
                        population,
                        fluct,
                        state,
                        **self._cell_noise(population, gid, merged[population]),
                    )
                    self._h.pop_section()
        return self

    def _cell_noise(self, population, gid, params: dict) -> dict:
        """`params`, with this cell's `set_noise_scale` factor on the scaled keys."""
        return scaled_noise(self, gid, params)

    def connections(self) -> dict[str, np.ndarray]:
        return connection_table(self)

    def set_holding_current(self, currents) -> Self:
        wanted = {int(g): float(a) for g, a in dict(currents).items()}
        clamps = getattr(self, "_holding_clamps", None)
        if clamps is None:
            clamps = self._holding_clamps = {}
        for cells in self.cells.values():
            for gid, cell in cells.items():
                gid = int(gid)
                amp = wanted.get(gid, 0.0)
                if amp != 0.0 and gid not in clamps:
                    template = getattr(cell, "_template", None)
                    soma = getattr(template, "soma", None) or cell._soma
                    ic = self._h.IClamp(soma(0.5))
                    ic.delay, ic.dur = 0.0, 1e9
                    clamps[gid] = ic
                if gid in clamps:
                    clamps[gid].amp = amp
        return self

    def set_noise_scale(self, scales, keys: tuple[str, ...] = ()) -> Self:
        self._noise_scale = noise_scale_state(scales, keys)
        if hasattr(self.model, "neuron_noise_mechanism") and self._flucts:
            self.set_noise({})
        return self

    def set_connection_factors(self, factors) -> Self:
        if self.conn is None or not self.conn.size:
            return self
        factor = checked(factors, self.conn.size, "factors")
        old = getattr(self, "_conn_factor", None)
        if old is None or len(old) != self.conn.size:
            old = np.ones(self.conn.size)
        ratio = factor / old
        done = set()
        for i in np.flatnonzero(ratio != 1.0):
            self.conn.weight[i] = self.conn.weight[i] * ratio[i]
            index = int(i if self.conn.nc_row is None else self.conn.nc_row[i])
            slot = int(self.conn.wslot[i])
            if (index, slot) in done:
                continue
            done.add((index, slot))
            nc = self.conn.netcon(int(i))
            nc.weight[slot] = nc.weight[slot] * float(ratio[i])
        self._conn_factor = factor
        return self

    def set_delay_offsets(self, offsets) -> Self:
        if self.conn is None or not self.conn.size:
            return self
        offset = checked(offsets, self.conn.size, "offsets")
        base = getattr(self, "_base_delay", None)
        if base is None:
            base = self._base_delay = np.array(self.conn.delay, dtype=np.float64)
        self.conn.delay[:] = (base + offset).astype(self.conn.delay.dtype)
        floor = 2.0 * self._delay_floor_dt
        for index, row in zip(*(a.tolist() for a in self.conn.netcons()), strict=True):
            d = float(self.conn.delay[row])
            self.conn.store.get(index).delay = d if d > floor else floor
        return self

    def _noise_by_population(self, state: dict) -> dict[str, dict]:
        populations = set(self.cells)
        shared, per_population = {}, {p: {} for p in populations}
        for key, value in state.items():
            prefix, _, rest = key.partition("-")
            if not rest:
                shared[key] = value
                continue
            if prefix not in populations:
                raise KeyError(
                    f"{key!r} names population {prefix!r}, which this env does "
                    f"not build (has: {', '.join(sorted(populations))})"
                )
            per_population[prefix][rest] = value
        return {p: {**shared, **per_population[p]} for p in populations}

    @property
    def v_init(self) -> float:
        """Membrane potential (mV) the simulation initializes from."""
        return self._v_init

    @v_init.setter
    def v_init(self, value: float) -> None:
        if self.t != 0.0:
            raise RuntimeError(
                "v_init only takes effect at initialization and cannot be changed "
                "after the simulation has started; call clear() to reset first."
            )
        self._v_init = float(value)

    @staticmethod
    def _recorded_dt(dts: dict[str, float], default: float) -> float:
        """Resolve a single recording dt from a per-population map.

        Returns the common dt if all populations agree, the finest (min) dt if
        they differ, or ``default`` if nothing has been recorded yet.
        """
        if not dts:
            return default
        vals = set(dts.values())
        return next(iter(vals)) if len(vals) == 1 else min(vals)

    @property
    def voltage_recording_dt(self) -> float:
        """Recording dt (ms) for voltage traces.

        Reflects the ``dt`` passed to ``record_voltage`` (0.1 ms until anything
        is recorded), rather than a fixed constant.
        """
        return self._recorded_dt(self.v_dt, 0.1)

    @property
    def membrane_current_recording_dt(self) -> float:
        """Recording dt (ms) for membrane-current traces (see
        ``voltage_recording_dt``)."""
        return self._recorded_dt(self.i_dt, 0.1)

    @property
    def input_gids(self) -> list[int]:
        """Gids of external input sources wired into the local network."""
        return sorted(self._input_vecstims.keys())

    def play_input_spikes(self, spikes: dict) -> Self:
        """Play spike trains into external input sources.

        ``spikes`` maps an input source gid to a sequence of spike times (ms).
        Only gids that project onto local cells (i.e. in ``input_gids``) have a
        VecStim to receive them; others are ignored. Replaces any previously
        played train for that gid.
        """
        for gid, times in spikes.items():
            vs = self._input_vecstims.get(int(gid))
            if vs is None:
                continue
            vec = self._h.Vector(np.asarray(times, dtype=np.float64))
            self._input_spike_vecs[int(gid)] = vec  # keep alive
            vs.play(vec)
        return self

    def apply_stimulus_from_h5(
        self,
        filepath: str,
        namespace: str,
        attribute: str = "Spike Train",
        onset: float = 0.0,
        io_size: int = 1,
        microcircuit_inputs: bool = True,
        n_trials: int = 1,
        equilibration_duration: float = 250.0,
    ) -> Self:
        """Play spike trains read from an H5 file into external input sources."""
        local = set(self._input_vecstims.keys())

        by_pop: dict[str, list[int]] = defaultdict(list)
        ranges = self.system.population_ranges
        for gid in local:
            for pop, (start, count) in ranges.items():
                if start <= gid < start + count:
                    by_pop[pop].append(gid)
                    break

        shift = float(equilibration_duration) + float(onset)
        syn_cfg = self.system.connections_config["synapses"]
        input_pops = sorted({pre for post in syn_cfg for pre in syn_cfg[post]})
        for pop in input_pops:
            gids = by_pop.get(pop, [])
            if not gids:
                continue
            try:
                trains = self._read_spike_trains(
                    filepath, namespace, attribute, pop, gids, int(ranges[pop][0])
                )
            except Exception:
                logger.warning(
                    "no spike input for %s in %s (namespace %r, attribute %r); its "
                    "%d input sources stay silent",
                    pop,
                    filepath,
                    namespace,
                    attribute,
                    len(gids),
                    exc_info=True,
                )
                continue
            self.play_input_spikes(
                {gid: train + shift for gid, train in trains.items()}
            )
        return self

    def _read_spike_trains(
        self,
        filepath: str,
        namespace: str,
        attribute: str,
        population: str,
        gids,
        first_gid: int,
    ) -> dict[int, np.ndarray]:
        """``gid -> spike times`` for ``gids`` of one population."""
        import h5py

        with h5py.File(filepath, "r") as fh:
            group = fh["Populations"][population][namespace][attribute]
            pointer = group["Attribute Pointer"][:].astype(np.int64)
            # written interleaved by writing rank, so not in ascending order
            index = group["Cell Index"][:].astype(np.int64)
            values = group["Attribute Value"]
            chunk = (values.chunks or (1,))[0]

            order = np.argsort(index)
            ordered = index[order]
            wanted = np.asarray(sorted(gids), dtype=np.int64) - first_gid
            at = np.searchsorted(ordered, wanted)
            found = (at < ordered.size) & (
                ordered[np.minimum(at, ordered.size - 1)] == wanted
            )
            rows = order[at[found]]
            start, stop = pointer[rows], pointer[rows + 1]
            gid_of = wanted[found] + first_gid

            keep = stop > start  # cells that never fire own no values
            start, stop, gid_of = start[keep], stop[keep], gid_of[keep]
            if not start.size:
                return {}

            # walk the wanted spans in file order, cutting a new read wherever
            # the gap from everything seen so far exceeds one chunk
            by_offset = np.argsort(start)
            start, stop, gid_of = start[by_offset], stop[by_offset], gid_of[by_offset]
            reach = np.maximum.accumulate(stop)
            cut = np.flatnonzero(start[1:] - reach[:-1] > chunk) + 1
            run_first = np.concatenate(([0], cut))
            run_last = np.concatenate((cut, [start.size]))

            trains: dict[int, np.ndarray] = {}
            for lo, hi in zip(run_first, run_last, strict=True):
                base = int(start[lo])
                block = values[base : int(reach[hi - 1])]
                for i in range(lo, hi):
                    # astype, not asarray: a view would hold the whole run alive
                    trains[int(gid_of[i])] = block[
                        int(start[i]) - base : int(stop[i]) - base
                    ].astype(np.float64)
            return trains

    def _unregister_stim_callback(self) -> None:
        if self._stim_registered:
            _unregister_callback(self._h.cvode, self._stim_cb)
            self._stim_registered = False
        if self._opsin_registered:
            _unregister_callback(self._h.cvode, self._opsin_cb)
            self._opsin_registered = False
        if self._iclamp_registered:
            _unregister_callback(self._h.cvode, self._iclamp_cb)
            self._iclamp_registered = False

    def reseed_noise(self, stream: int | None = None) -> Self:
        if not self._flucts:
            return self
        self._noise_epoch += 1

        if stream is None:
            self._noise_stream += 1
            stream = self._noise_stream
        else:
            self._noise_stream = int(stream)

        base = int(self.seed if self.seed is not None else 0)
        reseed = getattr(self.model, "neuron_noise_reseed", None)

        for key, (fluct, state) in self._flucts.items():
            gid, _, index = key.rpartition("-")
            gid, index = int(gid), int(index)
            if reseed is not None:
                reseed(fluct, state, gid=gid, index=index, seed=base, stream=stream)
                continue
            self._reseed_mechanism(
                fluct, gid=gid, index=index, seed=base, stream=stream
            )

        return self

    def save_state(self) -> Snapshot:
        h = self._h
        if mechanisms.coreneuron_requested():
            raise NotImplementedError(
                "CoreNEURON runs the solve in its own memory, so the NEURON "
                "backend cannot save its state there; unset LIVN_CORENEURON"
            )
        if self.t == 0.0 or self._dt is None:
            raise RuntimeError(
                "nothing to save before the first run(); a snapshot at t=0 is "
                "what clear() already gives"
            )
        self._refresh_topology()
        saved = h.SaveState()
        saved.save()
        refs = self._assigned_refs()
        state = {
            "savestate": saved,
            "h_t": float(h.t),
            "refs": refs,
            "assigned": [ref[0] for ref in refs],
            "noise": [(fluct, position) for fluct, position in self._noise_positions()],
            "python": {name: _snapshot_copy(getattr(self, name)) for name in _SNAPSHOT},
            "noise_state": copy.deepcopy(self._noise_state),
            "noise_epoch": self._noise_epoch,
            "recorders": (tuple(self.v_recs), tuple(self.i_recs)),
            "weight_samples": {
                key: int(vec.size()) for key, vec in self.w_recs.items()
            },
            "weight_times": (
                None if self._w_rec_times is None else int(self._w_rec_times.size())
            ),
            "callbacks": (
                self._stim_registered,
                self._opsin_registered,
                self._iclamp_registered,
            ),
            # the field the last step computed drives the next one
            "clamp_amps": [float(clamp.amp) for clamp in self._stim_clamps],
            "iclamp_amps": [float(clamp.amp) for clamp in self._iclamp_pps],
            "delays": [float(netcon.delay) for netcon in self._netcons()],
        }
        return Snapshot(self, self.t, self._noise_stream, state)

    def restore_state(
        self, snapshot: Snapshot, noise_stream: int | None = None
    ) -> Self:
        state = self._snapshot_state(snapshot)
        if self._closed:
            raise RuntimeError("the env is closed")
        if state["recorders"] != (tuple(self.v_recs), tuple(self.i_recs)):
            raise ValueError(
                "the voltage or membrane-current recordings changed since the "
                "snapshot was saved; set up recording before save_state()"
            )
        h = self._h

        # drop what later runs built (stimulus clamps and plays) before NEURON
        # compares the structure against the saved one
        for name, value in state["python"].items():
            setattr(self, name, _snapshot_copy(value))
        self._noise_state = copy.deepcopy(state["noise_state"])
        self._refresh_topology()
        for clamp, amp in zip(self._stim_clamps, state["clamp_amps"], strict=True):
            clamp.amp = amp
            clamp.dur = 1e9
        for clamp, amp in zip(self._iclamp_pps, state["iclamp_amps"], strict=True):
            clamp.amp = amp
            clamp.dur = 1e9

        try:
            state["savestate"].restore()
        except RuntimeError as error:
            raise RuntimeError(
                "NEURON refused the snapshot because the network changed since "
                "it was saved (cells, synapses, connections or point processes "
                "were added or removed)"
            ) from error
        for ref, value in zip(state["refs"], state["assigned"], strict=True):
            ref[0] = value
        if self._noise_epoch != state["noise_epoch"]:
            self.reseed_noise(stream=snapshot.noise_stream)
        for source, position in state["noise"]:
            if hasattr(source, "setNoiseSequence"):
                source.setNoiseSequence(position)
            else:
                source.seq(position)

        h.t = state["h_t"]
        h.dt = self._dt
        h.secondorder = 2
        h.celsius = self._celsius
        # SaveState keeps NetCon weights but not delays
        for netcon, delay in zip(self._netcons(), state["delays"], strict=True):
            netcon.delay = delay
        self._delay_floor_dt = self._dt

        stim, opsin, iclamp = state["callbacks"]
        if stim != self._stim_registered:
            if stim:
                _register_callback(h.cvode, self._stim_cb)
            else:
                _unregister_callback(h.cvode, self._stim_cb)
            self._stim_registered = stim
        if opsin != self._opsin_registered:
            if opsin:
                _register_callback(h.cvode, self._opsin_cb)
            else:
                _unregister_callback(h.cvode, self._opsin_cb)
            self._opsin_registered = opsin
        if iclamp != self._iclamp_registered:
            if iclamp:
                _register_callback(h.cvode, self._iclamp_cb)
            else:
                _unregister_callback(h.cvode, self._iclamp_cb)
            self._iclamp_registered = iclamp

        self.clear_recordings()
        for key, vec in self.w_recs.items():
            vec.resize(min(int(vec.size()), state["weight_samples"].get(key, 0)))
        if self._w_rec_times is not None:
            kept = state["weight_times"] or 0
            self._w_rec_times.resize(min(int(self._w_rec_times.size()), kept))

        self._continue_noise(snapshot, noise_stream)
        return self

    def _refresh_topology(self) -> None:
        self._h.define_shape()

    def _netcons(self):
        if self.conn is None or not self.conn.size:
            return []
        store = self.conn.store
        return [store.get(index) for index in self.conn.netcons()[0].tolist()]

    def _noise_positions(self):
        for key, (fluct, extra) in self._flucts.items():
            position = getattr(fluct, "noiseSequence", None)
            if position is not None:
                yield fluct, float(position())
            elif extra is not None and hasattr(extra, "seq"):
                yield extra, float(extra.seq())
            else:
                raise NotImplementedError(
                    f"the noise mechanism at {key} does not say where its "
                    "random stream is, so its state cannot be saved; give it "
                    "noiseSequence() and setNoiseSequence()"
                )

    def _assigned_refs(self) -> list:
        h = self._h
        sections = [
            sec
            for cells in self.cells.values()
            for cell in cells.values()
            for sec in getattr(cell, "sections", ())
        ]
        layout = (len(sections), sum(int(sec.nseg) for sec in sections))
        cached = getattr(self, "_assigned_cache", None)
        if cached is not None and cached[0] == layout:
            refs = cached[1]
        else:
            refs = []
            names = _mechanism_names(h, 0)
            variables = {name: _assigned_names(h, name) for name in names}
            for sec in sections:
                present = [
                    variables[name]
                    for name in names
                    if variables[name] and sec.has_membrane(name)
                ]
                for seg in sec:
                    for assigned in present:
                        refs.extend(getattr(seg, f"_ref_{var}") for var in assigned)
            self._assigned_cache = (layout, refs)
        point = []
        kinds = h.MechanismType(1)
        for index, name in enumerate(_mechanism_names(h, 1)):
            if kinds.has_net_event(index):
                continue  # SaveState keeps all of these
            variables = _assigned_names(h, name)
            if not variables:
                continue
            for process in h.List(name):
                if process.has_loc():  # not one a closed env left behind
                    point.extend(getattr(process, f"_ref_{var}") for var in variables)
        return refs + point

    @staticmethod
    def _reseed_mechanism(mechanism, *, gid: int, index: int, seed: int, stream: int):
        """Put a noise mechanism on a stream of its own, the same on every rank."""
        random123 = getattr(mechanism, "noiseFromRandom123", None)
        if random123 is not None:
            random123(gid + 1, index + 1, seed + stream * NOISE_STREAM_STRIDE)
            return
        new_seed = getattr(mechanism, "new_seed", None)
        if new_seed is not None:
            # nested, not summed: `gid + index` would give the same value for
            # (0, 1) and (1, 0), seeding two different sites identically
            site = P.stable_hash(index, seed=int(P.stable_hash(gid)))
            drawn = P.stable_hash(site, seed=seed + stream * NOISE_STREAM_STRIDE)
            new_seed(int(drawn % 2_147_483_647))

    def clear(self, reseed: bool = True) -> Self:
        if reseed:
            self.reseed_noise()
        self.clear_recordings()
        for vec in self.w_recs.values():
            vec.resize(0)
        if self._w_rec_times is not None:
            self._w_rec_times.resize(0)
        self._unregister_stim_callback()
        # a snapshot may keep these alive past the clear
        for clamp in self._stim_clamps:
            clamp.amp = 0.0
            clamp.dur = 0.0
        for clamp in self._iclamp_pps:
            clamp.amp = 0.0
            clamp.dur = 0.0
        self.t = 0.0
        self._dt = None
        self._stim_rows = {}
        self._stim_backed_rows = set()
        self._stim_unbacked_warned = False
        self._stim_clamps = []
        self._stim_clamp_rows = {}
        self._stim_driven = set()
        self._stim_junctions = []
        self._stim_j_row_a = np.empty(0, dtype=np.int64)
        self._stim_j_row_b = np.empty(0, dtype=np.int64)
        self._stim_j_clamp_a = np.empty(0, dtype=np.int64)
        self._stim_j_clamp_b = np.empty(0, dtype=np.int64)
        self._stim_j_inv_r = np.empty(0, dtype=np.float64)
        self._stim_mode = None
        self._stim_plays = []
        self._stim_play_times = None
        self._stim_sources = []
        self._stim_block = None
        self._stim_block_start = 0
        self._stim_streams = []
        self._stim_idle = False
        self._stim_dt = None
        self._stim_step = 0
        self._stim_last_key = None
        for site in self._opsin_pps:
            setattr(site, self._opsin_variable, 0.0)
        self._opsin_rows = {}
        self._opsin_pps = []
        self._opsin_block = None
        self._opsin_block_start = 0
        self._opsin_dt = None
        self._opsin_step = 0
        self._iclamp_rows = {}
        self._iclamp_pps = []
        self._iclamp_block = None
        self._iclamp_block_start = 0
        self._iclamp_dt = None
        self._iclamp_step = 0
        return self

    def close(self) -> Self:
        if self._closed:
            return self
        self._closed = True
        self._release_snapshots()

        # Detach the cvode callbacks before any section they reference is freed.
        self._unregister_stim_callback()
        self._stim_rows = {}
        self._stim_clamps = []
        self._stim_clamp_rows = {}
        self._stim_driven = set()
        self._stim_junctions = []
        self._stim_j_row_a = np.empty(0, dtype=np.int64)
        self._stim_j_row_b = np.empty(0, dtype=np.int64)
        self._stim_j_clamp_a = np.empty(0, dtype=np.int64)
        self._stim_j_clamp_b = np.empty(0, dtype=np.int64)
        self._stim_j_inv_r = np.empty(0, dtype=np.float64)
        self._stim_mode = None
        self._stim_plays = []
        self._stim_play_times = None
        self._stim_sources = []
        self._stim_block = None
        self._stim_block_start = 0
        self._stim_streams = []
        self._opsin_rows = {}
        self._opsin_pps = []
        self._opsin_block = None
        self._opsin_block_start = 0
        self._opsin_refs.clear()
        self._iclamp_rows = {}
        self._iclamp_pps = []
        self._iclamp_block = None
        self._iclamp_block_start = 0

        # Drop every NEURON reference that points at this env's sections, so
        # deleting the cells does not leave dangling recorders / point
        # processes / NetCons that would crash a later env's psolve. A recording
        # Vector detaches from its _ref_ pointer when deallocated, so clearing the
        # dicts (and the GC below) is what stops the recording.
        try:
            self.t_vec.resize(0)
            self.id_vec.resize(0)
        except Exception:
            pass
        self.v_recs.clear()
        self.v_sections.clear()
        self.i_recs.clear()
        self.i_sections.clear()
        if self.syn is not None:
            self.syn.store.clear()
        if self.conn is not None:
            self.conn.store.clear()
        self.syn = None
        self.conn = None
        self.w_recs.clear()
        self._weight_nc_refs.clear()
        self._flucts.clear()
        self._detectors.clear()
        self._input_vecstims.clear()
        self._input_spike_vecs.clear()

        # Drop cells (Python-managed sections delete on GC), then explicitly
        # delete any sections that survive, then release gids.
        self.cells.clear()
        gc.collect()
        try:
            for sec in list(self._h.allsec()):
                self._h.delete_section(sec=sec)
        except Exception:
            logger.debug("section teardown failed", exc_info=True)
        with contextlib.suppress(Exception):
            self.pc.gid_clear()
        gc.collect()
        _sweep_dead_callbacks(self._h.cvode)
        return self
