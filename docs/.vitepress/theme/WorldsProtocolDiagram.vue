<script setup lang="ts">
import { computed, ref } from "vue";
import { BRANCH_ROLES, DEGRADATION_META } from "./worldsMeta";

type Modality = "optical" | "electrical" | "somatic";

interface ModalitySpec {
    id: Modality;
    label: string;
    warmup: number;
    logged: number;
    snapshots: number[];
    trainPulses: string;
    matchedSpec: string;
    oodSiteSpec: string;
    oodDoseSpec: string;
    streams: string;
    circuits: string;
}

const MODALITIES: Record<Modality, ModalitySpec> = {
    optical: {
        id: "optical",
        label: "Optical (ChR2H134R / RhO3c)",
        warmup: 1,
        logged: 30,
        snapshots: [16, 31],
        trainPulses: "10 or 25 ms monophasic light pulses (15 mW/mm²) every 500 ms across sites 0, 1, 2",
        matchedSpec: "Site 0 · 25 ms · 1× irradiance",
        oodSiteSpec: "Site 3 (unseen) · 25 ms · 1× irradiance",
        oodDoseSpec: "Site 0 · 50 ms (2× width) · 1× irradiance",
        streams: "3 matched noise streams per snapshot (24 branch runs/world)",
        circuits: "E, EI, E3I (19 worlds)",
    },
    electrical: {
        id: "electrical",
        label: "Electrical MEA",
        warmup: 1,
        logged: 30,
        snapshots: [16, 31],
        trainPulses: "0.2 ms/phase charge-balanced biphasic pulses (15 or 25 µA) every 500 ms across electrodes 0, 1, 2",
        matchedSpec: "Electrode 0 · 25 µA (1×) biphasic",
        oodSiteSpec: "Electrode 3 (unseen) · 25 µA (1×) biphasic",
        oodDoseSpec: "Electrode 0 · 50 µA (2× amplitude) biphasic",
        streams: "3 matched noise streams per snapshot (24 branch runs/world)",
        circuits: "E, EI, E3I (3 worlds)",
    },
    somatic: {
        id: "somatic",
        label: "CA1 Somatic Current",
        warmup: 2,
        logged: 30,
        snapshots: [32],
        trainPulses: "10 or 25 ms monophasic current pulses (0.5 nA) every 500 ms across 3 of 4 PYR spatial zones",
        matchedSpec: "Zone 0 · 25 ms · 0.5 nA",
        oodSiteSpec: "Zone 3 (unseen) · 25 ms · 0.5 nA",
        oodDoseSpec: "Zone 0 · 50 ms (2× width) · 0.5 nA",
        streams: "Prefix-matched checkpoint at t = 32 s (4 branch runs/world)",
        circuits: "CA1 (3 worlds)",
    },
};

const selectedModality = ref<Modality>("optical");
const selectedSegment = ref<"warmup" | "train" | "val" | "test">("train");
const selectedBranch = ref<"quiet" | "matched" | "ood_site" | "ood_dose">("ood_site");
const selectedDegradation = ref<string>("none");

const spec = computed(() => MODALITIES[selectedModality.value]);
const totalTime = computed(() => spec.value.warmup + spec.value.logged);

const segments = computed(() => {
    const w = spec.value.warmup;
    const L = spec.value.logged;
    const tTrainEnd = w + L * 0.65;
    const tValEnd = w + L * 0.8;
    const tEnd = w + L;
    return [
        {
            id: "warmup" as const,
            label: "Warmup",
            pct: (w / tEnd) * 100,
            start: 0,
            end: w,
            color: "#94a3b8",
            role: "Discarded transient so the network reaches stationary spontaneous activity before probing begins.",
        },
        {
            id: "train" as const,
            label: "Train (65%)",
            pct: ((L * 0.65) / tEnd) * 100,
            start: w,
            end: tTrainEnd,
            color: "#2563eb",
            role: "Chronological parameter estimation split. Windows (100 ms context → 100 ms horizon, stride 2) are constructed strictly inside this interval.",
        },
        {
            id: "val" as const,
            label: "Validation (15%)",
            pct: ((L * 0.15) / tEnd) * 100,
            start: tTrainEnd,
            end: tValEnd,
            color: "#0d9488",
            role: "Chronological checkpoint selection split (lowest validation Poisson NLL). No overlap with train or test windows.",
        },
        {
            id: "test" as const,
            label: "Test (20%)",
            pct: ((L * 0.2) / tEnd) * 100,
            start: tValEnd,
            end: tEnd,
            color: "#7c3aed",
            role: "Held-out Forward Forecasting split. Scored by Poisson NLL per 10 ms spatial zone-bin across the final 6 s of the session.",
        },
    ];
});

// Deterministic sparse probe pulses (every 0.5 s after warmup + 0.2 s) across sites 0, 1, 2
const pulseTicks = computed(() => {
    const w = spec.value.warmup;
    const end = totalTime.value;
    const ticks: { t: number; pct: number; site: number }[] = [];
    let idx = 0;
    for (let t = w + 0.2; t < end - 0.1; t += 0.5) {
        // Deterministic pseudo-random site in {0, 1, 2}
        const site = (idx * 7 + 2) % 3;
        ticks.push({ t, pct: (t / end) * 100, site });
        idx += 1;
    }
    return ticks;
});

const siteColors = ["#2563eb", "#0d9488", "#d97706"];

const activeSegment = computed(
    () => segments.value.find((s) => s.id === selectedSegment.value) ?? segments.value[1]
);

const activeBranch = computed(
    () => BRANCH_ROLES.find((b) => b.id === selectedBranch.value) ?? BRANCH_ROLES[1]
);

const activeDegradation = computed(
    () => DEGRADATION_META.find((d) => d.id === selectedDegradation.value) ?? DEGRADATION_META[0]
);

function branchDetail(roleId: "quiet" | "matched" | "ood_site" | "ood_dose"): string {
    if (roleId === "quiet") return "No stimulus (control baseline)";
    if (roleId === "matched") return spec.value.matchedSpec;
    if (roleId === "ood_site") return spec.value.oodSiteSpec;
    return spec.value.oodDoseSpec;
}
</script>

<template>
    <div class="wp-shell">
        <div class="wp-header">
            <div>
                <div class="wp-kicker">Interactive Protocol Overview</div>
                <div class="wp-title">Continuous Probed Session &amp; Counterfactual Branching</div>
            </div>
            <div class="wp-modality-pills" role="tablist" aria-label="Stimulation modality">
                <button
                    v-for="m in Object.values(MODALITIES)"
                    :key="m.id"
                    type="button"
                    class="wp-pill"
                    :class="{ active: selectedModality === m.id }"
                    @click="selectedModality = m.id"
                >
                    {{ m.label }}
                </button>
            </div>
        </div>

        <!-- Stage 1: Macro 30s timeline -->
        <div class="wp-card">
            <div class="wp-section-row">
                <span class="wp-step-badge">1</span>
                <span class="wp-section-title">Logged Session Timeline (0 → {{ totalTime }} s)</span>
                <span class="wp-section-sub">Click any split to inspect · ticks show sparse stimulation vs spontaneous intervals</span>
            </div>

            <div class="wp-timeline-wrap">
                <!-- Split bar -->
                <div class="wp-split-bar">
                    <button
                        v-for="seg in segments"
                        :key="seg.id"
                        type="button"
                        class="wp-seg"
                        :class="{ active: selectedSegment === seg.id }"
                        :style="{ width: seg.pct + '%', '--seg-color': seg.color }"
                        @click="selectedSegment = seg.id"
                    >
                        <span class="wp-seg-label">{{ seg.label }}</span>
                    </button>
                </div>

                <!-- Stimulus pulse track -->
                <div class="wp-pulse-track" title="Randomised sparse probe pulses across training sites 0, 1, 2 (site 3 never stimulated)">
                    <span class="wp-track-caption">Probes (sites 0–2)</span>
                    <div class="wp-pulse-rail">
                        <span
                            v-for="(p, i) in pulseTicks"
                            :key="i"
                            class="wp-pulse-tick"
                            :style="{ left: p.pct + '%', backgroundColor: siteColors[p.site] }"
                            :title="`t = ${p.t.toFixed(1)} s · Site ${p.site}`"
                        />
                        <!-- Snapshot markers -->
                        <span
                            v-for="snapT in spec.snapshots"
                            :key="snapT"
                            class="wp-snap-pin"
                            :style="{ left: (snapT / totalTime) * 100 + '%' }"
                            :title="`Biophysical checkpoint at t = ${snapT} s`"
                        >
                            <span class="wp-snap-label">Snap {{ snapT }}s</span>
                        </span>
                    </div>
                </div>

                <div class="wp-axis-ticks">
                    <span>0 s</span>
                    <span>{{ spec.warmup }} s (probe start)</span>
                    <span>{{ (spec.warmup + spec.logged * 0.65).toFixed(1) }} s</span>
                    <span>{{ (spec.warmup + spec.logged * 0.8).toFixed(1) }} s</span>
                    <span>{{ totalTime }} s</span>
                </div>
            </div>

            <div class="wp-callout">
                <div class="wp-callout-main">
                    <span class="wp-dot" :style="{ backgroundColor: activeSegment.color }" />
                    <strong>{{ activeSegment.label }} ({{ activeSegment.start.toFixed(1) }}–{{ activeSegment.end.toFixed(1) }} s):</strong>
                    {{ activeSegment.role }}
                </div>
                <div class="wp-callout-meta">
                    <strong>Stimulus schedule:</strong> {{ spec.trainPulses }}.
                    <strong>Inter-pulse windows (~475–490 ms)</strong> remain unstimulated spontaneous activity.
                </div>
            </div>
        </div>

        <!-- Stage 2: Counterfactual Branching Fork -->
        <div class="wp-card">
            <div class="wp-section-row">
                <span class="wp-step-badge">2</span>
                <span class="wp-section-title">Counterfactual Fork from Exact Biophysical Checkpoints</span>
                <span class="wp-section-sub">{{ spec.streams }}</span>
            </div>

            <div class="wp-fork-grid">
                <!-- Left: Shared history + checkpoint -->
                <div class="wp-fork-origin">
                    <div class="wp-origin-box">
                        <div class="wp-origin-tag">Shared Context</div>
                        <div class="wp-origin-val">100 ms</div>
                        <div class="wp-origin-desc">
                            True preceding spike history (10 × 10 ms bins) fed into each surrogate.
                        </div>
                    </div>
                    <div class="wp-fork-arrow">
                        <span class="wp-snap-badge">Checkpoint<br />{{ spec.snapshots.map((t) => `t=${t}s`).join(" & ") }}</span>
                    </div>
                </div>

                <!-- Right: 4 branch cards -->
                <div class="wp-branch-list">
                    <button
                        v-for="b in BRANCH_ROLES"
                        :key="b.id"
                        type="button"
                        class="wp-branch-card"
                        :class="{ active: selectedBranch === b.id }"
                        :style="{ '--b-color': b.color }"
                        @click="selectedBranch = b.id"
                    >
                        <div class="wp-branch-top">
                            <span class="wp-dot" :style="{ backgroundColor: b.color }" />
                            <span class="wp-branch-name">{{ b.label }}</span>
                            <span class="wp-branch-spec">{{ branchDetail(b.id) }}</span>
                        </div>
                        <div class="wp-mini-rollout">
                            <span class="wp-mini-pre">0–50 ms</span>
                            <span
                                class="wp-mini-pulse"
                                :class="{
                                    none: b.id === 'quiet',
                                    wide: b.id === 'ood_dose',
                                }"
                                :style="{ backgroundColor: b.id === 'quiet' ? 'transparent' : b.color }"
                            >
                                {{ b.id === "quiet" ? "no pulse" : b.id === "ood_dose" ? "2×" : "1×" }}
                            </span>
                            <span class="wp-mini-post">→ 250 ms rollout (32 MC samples)</span>
                        </div>
                    </button>
                </div>
            </div>

            <div class="wp-callout">
                <div class="wp-callout-main">
                    <span class="wp-dot" :style="{ backgroundColor: activeBranch.color }" />
                    <strong>{{ activeBranch.label }}:</strong> {{ activeBranch.description }}
                </div>
                <div class="wp-callout-meta">
                    <strong>Evoked contrast:</strong>
                    <code>Δ_b = E[Σ spikes_stimulated(b)] − E[Σ spikes_quiet]</code>
                    · Scored by Counterfactual MAE, Decision Regret (<code>[0, 1]</code>), and Kendall Rank τ (<code>[-1, 1]</code>).
                </div>
            </div>
        </div>

        <!-- Stage 3: Observation Robustness -->
        <div class="wp-card wp-card-compact">
            <div class="wp-section-row">
                <span class="wp-step-badge">3</span>
                <span class="wp-section-title">Observation Noise Modes (Applied Consistently to Logged &amp; Branches)</span>
            </div>
            <div class="wp-deg-row">
                <div class="wp-deg-pills">
                    <button
                        v-for="d in DEGRADATION_META"
                        :key="d.id"
                        type="button"
                        class="wp-pill"
                        :class="{ active: selectedDegradation === d.id }"
                        @click="selectedDegradation = d.id"
                    >
                        {{ d.label }}
                    </button>
                </div>
                <div class="wp-deg-desc">{{ activeDegradation.description }}</div>
            </div>
        </div>
    </div>
</template>

<style scoped>
.wp-shell {
    display: flex;
    flex-direction: column;
    gap: 14px;
    margin: 18px 0 24px;
}

.wp-header {
    display: flex;
    flex-wrap: wrap;
    align-items: flex-end;
    justify-content: space-between;
    gap: 12px;
}

.wp-kicker {
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: var(--vp-c-brand-1);
}

.wp-title {
    font-size: 17px;
    font-weight: 700;
    color: var(--vp-c-text-1);
}

.wp-modality-pills,
.wp-deg-pills {
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
}

.wp-pill {
    padding: 5px 11px;
    border-radius: 999px;
    border: 1px solid var(--vp-c-divider);
    background: var(--vp-c-bg-soft);
    color: var(--vp-c-text-2);
    font-size: 12px;
    font-weight: 600;
    cursor: pointer;
    transition: all 0.15s ease;
}

.wp-pill:hover {
    border-color: var(--vp-c-brand-1);
    color: var(--vp-c-text-1);
}

.wp-pill.active {
    background: var(--vp-c-brand-1);
    border-color: var(--vp-c-brand-1);
    color: #fff;
}

.wp-card {
    border: 1px solid var(--vp-c-divider);
    border-radius: 12px;
    background: var(--vp-c-bg-soft);
    padding: 14px 16px;
    display: flex;
    flex-direction: column;
    gap: 12px;
}

.wp-card-compact {
    gap: 10px;
}

.wp-section-row {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 8px;
}

.wp-step-badge {
    width: 22px;
    height: 22px;
    border-radius: 50%;
    background: var(--vp-c-brand-soft);
    color: var(--vp-c-brand-1);
    font-size: 12px;
    font-weight: 700;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    flex-shrink: 0;
}

.wp-section-title {
    font-size: 14px;
    font-weight: 700;
    color: var(--vp-c-text-1);
}

.wp-section-sub {
    font-size: 12px;
    color: var(--vp-c-text-3);
    margin-left: auto;
}

.wp-timeline-wrap {
    display: flex;
    flex-direction: column;
    gap: 8px;
}

.wp-split-bar {
    display: flex;
    width: 100%;
    height: 36px;
    border-radius: 8px;
    overflow: hidden;
    gap: 2px;
}

.wp-seg {
    position: relative;
    border: none;
    background: color-mix(in srgb, var(--seg-color) 20%, var(--vp-c-bg));
    border-bottom: 3px solid var(--seg-color);
    color: var(--vp-c-text-1);
    font-size: 12px;
    font-weight: 600;
    cursor: pointer;
    display: flex;
    align-items: center;
    justify-content: center;
    padding: 0 4px;
    overflow: hidden;
    transition: all 0.15s ease;
}

.wp-seg:hover,
.wp-seg.active {
    background: color-mix(in srgb, var(--seg-color) 32%, var(--vp-c-bg));
    box-shadow: inset 0 0 0 1.5px var(--seg-color);
}

.wp-seg-label {
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
}

.wp-pulse-track {
    display: flex;
    align-items: center;
    gap: 10px;
    padding-top: 14px;
}

.wp-track-caption {
    font-size: 11px;
    font-weight: 600;
    color: var(--vp-c-text-3);
    white-space: nowrap;
}

.wp-pulse-rail {
    position: relative;
    flex: 1;
    height: 16px;
    border-radius: 4px;
    background: var(--vp-c-bg);
    border: 1px solid var(--vp-c-divider);
}

.wp-pulse-tick {
    position: absolute;
    top: 2px;
    bottom: 2px;
    width: 2.5px;
    border-radius: 1px;
    opacity: 0.85;
}

.wp-snap-pin {
    position: absolute;
    top: -16px;
    bottom: -2px;
    width: 2px;
    background: #e11d48;
    transform: translateX(-1px);
}

.wp-snap-label {
    position: absolute;
    top: -2px;
    right: 4px;
    font-size: 10px;
    font-weight: 700;
    color: #e11d48;
    white-space: nowrap;
}

.wp-axis-ticks {
    display: flex;
    justify-content: space-between;
    font-size: 11px;
    color: var(--vp-c-text-3);
    font-variant-numeric: tabular-nums;
}

.wp-callout {
    background: var(--vp-c-bg);
    border: 1px solid var(--vp-c-divider);
    border-radius: 8px;
    padding: 10px 12px;
    font-size: 13px;
    line-height: 1.5;
    color: var(--vp-c-text-2);
    display: flex;
    flex-direction: column;
    gap: 4px;
}

.wp-callout-main strong,
.wp-callout-meta strong {
    color: var(--vp-c-text-1);
}

.wp-callout-meta {
    font-size: 12px;
    color: var(--vp-c-text-3);
}

.wp-dot {
    display: inline-block;
    width: 8px;
    height: 8px;
    border-radius: 50%;
    margin-right: 6px;
    vertical-align: middle;
}

.wp-fork-grid {
    display: grid;
    grid-template-columns: 200px 1fr;
    gap: 12px;
    align-items: center;
}

.wp-fork-origin {
    display: flex;
    flex-direction: column;
    gap: 8px;
}

.wp-origin-box {
    background: var(--vp-c-bg);
    border: 1px solid var(--vp-c-divider);
    border-radius: 8px;
    padding: 10px 12px;
}

.wp-origin-tag {
    font-size: 11px;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: var(--vp-c-text-3);
}

.wp-origin-val {
    font-size: 20px;
    font-weight: 800;
    color: var(--vp-c-text-1);
    margin: 2px 0;
}

.wp-origin-desc {
    font-size: 12px;
    line-height: 1.4;
    color: var(--vp-c-text-2);
}

.wp-fork-arrow {
    display: flex;
    justify-content: center;
}

.wp-snap-badge {
    display: inline-block;
    text-align: center;
    font-size: 11px;
    font-weight: 700;
    color: #e11d48;
    background: color-mix(in srgb, #e11d48 10%, var(--vp-c-bg));
    border: 1px solid color-mix(in srgb, #e11d48 35%, transparent);
    border-radius: 8px;
    padding: 5px 10px;
    width: 100%;
}

.wp-branch-list {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 8px;
}

.wp-branch-card {
    text-align: left;
    background: var(--vp-c-bg);
    border: 1px solid var(--vp-c-divider);
    border-left: 3px solid var(--b-color);
    border-radius: 8px;
    padding: 9px 11px;
    cursor: pointer;
    display: flex;
    flex-direction: column;
    gap: 6px;
    transition: all 0.15s ease;
}

.wp-branch-card:hover,
.wp-branch-card.active {
    border-color: var(--b-color);
    background: color-mix(in srgb, var(--b-color) 7%, var(--vp-c-bg));
}

.wp-branch-top {
    display: flex;
    flex-direction: column;
    gap: 2px;
}

.wp-branch-name {
    font-size: 13px;
    font-weight: 700;
    color: var(--vp-c-text-1);
}

.wp-branch-spec {
    font-size: 11px;
    color: var(--vp-c-text-3);
}

.wp-mini-rollout {
    display: flex;
    align-items: center;
    gap: 6px;
    font-size: 10.5px;
    color: var(--vp-c-text-3);
    font-variant-numeric: tabular-nums;
}

.wp-mini-pulse {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    padding: 1px 6px;
    border-radius: 3px;
    color: #fff;
    font-weight: 700;
    font-size: 10px;
}

.wp-mini-pulse.wide {
    padding: 1px 11px;
}

.wp-mini-pulse.none {
    border: 1px dashed var(--vp-c-divider);
    color: var(--vp-c-text-3);
}

.wp-deg-row {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 10px;
}

.wp-deg-desc {
    font-size: 12.5px;
    color: var(--vp-c-text-2);
}

@media (max-width: 760px) {
    .wp-fork-grid {
        grid-template-columns: 1fr;
    }
    .wp-branch-list {
        grid-template-columns: 1fr;
    }
    .wp-section-sub {
        margin-left: 0;
    }
}
</style>
