<script setup lang="ts">
import { computed, ref } from "vue";
import data from "../../benchmarks/baselines.json";
import { DEGRADATION_META, MODEL_META, type ModelMeta } from "./worldsMeta";

type TaskTab = "overview" | "forward" | "counterfactual" | "robustness";
type ViewMode = "table" | "visual";

interface WorldMeta {
    id: string;
    family: string;
    regime: string;
    actuation: string;
}

interface RecordRow {
    world: string;
    family: string;
    regime: string;
    actuation: string;
    degradation: string;
    model: string;
    forward_nll: number;
    dev_nll: number;
    counterfactual_mae: number;
    mae_ci95: number[];
    diverged?: boolean;
    decision_regret: number | null;
    ranking_tau: number | null;
    top1_acc: number | null;
    matched_err: number | null;
    spatial_ood_err: number | null;
    dose_ood_err: number | null;
    pr_ratio: number | null;
    state_probe_r2: number | null;
    fit_s: number;
}

const records: RecordRow[] = data.records;

const models: ModelMeta[] = (() => {
    const seen = new Set(records.map((r) => r.model));
    const ordered = [
        ...Object.keys(MODEL_META).filter((k) => seen.has(k)),
        ...Array.from(seen)
            .filter((k) => !(k in MODEL_META))
            .sort(),
    ];
    return ordered.map((id) => ({
        id,
        label: MODEL_META[id]?.label ?? id,
        family: MODEL_META[id]?.family ?? "Custom",
        color: MODEL_META[id]?.color ?? "#6366f1",
    }));
})();

const worlds: WorldMeta[] = (() => {
    const byId = new Map<string, WorldMeta>();
    for (const r of records) {
        if (!byId.has(r.world)) {
            byId.set(r.world, {
                id: r.world,
                family: r.family,
                regime: r.regime,
                actuation: r.actuation,
            });
        }
    }
    return Array.from(byId.values()).sort((a, b) => a.id.localeCompare(b.id));
})();

const degradations = DEGRADATION_META;

const activeTab = ref<TaskTab>("overview");
const viewMode = ref<ViewMode>("table");
const selectedDegradation = ref<string>("none");
const selectedFamily = ref<string>("all");
const selectedRegime = ref<string>("all");
const selectedActuation = ref<string>("all");
const selectedWorld = ref<string>("all");
const robustnessMetric = ref<"forward_nll" | "counterfactual_mae">("counterfactual_mae");
const hoveredModel = ref<string | null>(null);
const pinnedModel = ref<string | null>(null);
const logScaleY = ref<boolean>(false);

const sortKey = ref<string>("counterfactual_mae");
const sortAsc = ref<boolean>(true);

const families = computed(() => ["all", ...Array.from(new Set(worlds.map((w) => w.family)))]);
const regimes = computed(() => ["all", ...Array.from(new Set(worlds.map((w) => w.regime)))]);
const actuations = computed(() => ["all", ...Array.from(new Set(worlds.map((w) => w.actuation)))]);

const availableRegimes = computed(() => {
    const subset =
        selectedFamily.value === "all"
            ? worlds
            : worlds.filter((w) => w.family === selectedFamily.value);
    return new Set(subset.map((w) => w.regime));
});

const availableActuations = computed(() => {
    const subset =
        selectedFamily.value === "all"
            ? worlds
            : worlds.filter((w) => w.family === selectedFamily.value);
    return new Set(subset.map((w) => w.actuation));
});

function onFamilyChange() {
    selectedWorld.value = "all";
    if (selectedRegime.value !== "all" && !availableRegimes.value.has(selectedRegime.value)) {
        selectedRegime.value = "all";
    }
    if (
        selectedActuation.value !== "all" &&
        !availableActuations.value.has(selectedActuation.value)
    ) {
        selectedActuation.value = "all";
    }
}

const matchingWorlds = computed(() =>
    worlds.filter((w) => {
        if (selectedFamily.value !== "all" && w.family !== selectedFamily.value) return false;
        if (selectedRegime.value !== "all" && w.regime !== selectedRegime.value) return false;
        if (selectedActuation.value !== "all" && w.actuation !== selectedActuation.value) return false;
        return true;
    })
);

const activeWorldIds = computed(() => {
    const ids = new Set(matchingWorlds.value.map((w) => w.id));
    if (selectedWorld.value !== "all" && ids.has(selectedWorld.value)) {
        return new Set([selectedWorld.value]);
    }
    return ids;
});

function mean(vals: (number | null | undefined)[]): number | null {
    const valid = vals.filter((v): v is number => typeof v === "number" && Number.isFinite(v));
    if (!valid.length) return null;
    return valid.reduce((a, b) => a + b, 0) / valid.length;
}

function setTab(tab: TaskTab) {
    activeTab.value = tab;
    if (tab === "forward") {
        sortKey.value = "forward_nll";
        sortAsc.value = true;
    } else if (tab === "counterfactual" || tab === "overview") {
        sortKey.value = "counterfactual_mae";
        sortAsc.value = true;
    } else if (tab === "robustness") {
        sortKey.value = "clean";
        sortAsc.value = true;
    }
}

function toggleSort(key: string) {
    if (sortKey.value === key) {
        sortAsc.value = !sortAsc.value;
    } else {
        sortKey.value = key;
        sortAsc.value = key !== "ranking_tau" && key !== "top1_acc" && key !== "state_probe_r2";
    }
}

function formatActuation(a: string): string {
    if (a === "somatic_current") return "Somatic current";
    if (a === "optical") return "Optical";
    if (a === "electrical") return "Electrical";
    return a;
}

function formatNum(v: number | null, digits = 2): string {
    if (v === null || !Number.isFinite(v)) return "—";
    if (Math.abs(v) >= 1e5) return v.toExponential(1);
    return v.toFixed(digits);
}

function robustCeiling(vals: number[]): number {
    const clean = vals.filter((v) => Number.isFinite(v) && v >= 0).sort((a, b) => a - b);
    if (!clean.length) return 1;
    const med = clean[Math.floor(clean.length / 2)];
    const threshold = Math.max(med * 5, 1e-6);
    const inliers = clean.filter((v) => v <= threshold);
    const top = inliers.length ? inliers[inliers.length - 1] : clean[clean.length - 1];
    return Math.max(top, 1e-6);
}

function isValidCounterfactual(r: RecordRow): boolean {
    return !r.diverged && Number.isFinite(r.counterfactual_mae) && r.counterfactual_mae <= 1e6;
}

const aggregatedRows = computed(() => {
    const ids = activeWorldIds.value;
    const filtered = records.filter(
        (r) => ids.has(r.world) && r.degradation === selectedDegradation.value
    );

    const nullRecs = filtered.filter((r) => r.model === "null");
    const nullNll = mean(nullRecs.map((r) => r.forward_nll));

    const rows = models
        .map((m) => {
            const mRecs = filtered.filter((r) => r.model === m.id);
            const validCfRecs = mRecs.filter(isValidCounterfactual);
            const nDiverged = mRecs.length - validCfRecs.length;
            const fwd = mean(mRecs.map((r) => r.forward_nll));
            const dev = mean(mRecs.map((r) => r.dev_nll));
            const cf = mean(validCfRecs.map((r) => r.counterfactual_mae));
            const singleCi: [number, number] | null =
                mRecs.length === 1 &&
                validCfRecs.length === 1 &&
                mRecs[0].mae_ci95 &&
                mRecs[0].mae_ci95.length === 2
                    ? [mRecs[0].mae_ci95[0], mRecs[0].mae_ci95[1]]
                    : null;
            const regret = mean(mRecs.map((r) => r.decision_regret));
            const tau = mean(mRecs.map((r) => r.ranking_tau));
            const top1 = mean(mRecs.map((r) => r.top1_acc));
            const matched = mean(validCfRecs.map((r) => r.matched_err));
            const spatial = mean(validCfRecs.map((r) => r.spatial_ood_err));
            const dose = mean(validCfRecs.map((r) => r.dose_ood_err));
            const prRatio = mean(mRecs.map((r) => r.pr_ratio));
            const stateR2 = mean(mRecs.map((r) => r.state_probe_r2));
            const fit = mean(mRecs.map((r) => r.fit_s));
            const deltaNull = fwd !== null && nullNll !== null ? fwd - nullNll : null;
            return {
                id: m.id,
                label: m.label,
                family: m.family,
                color: m.color,
                n_worlds: mRecs.length,
                n_diverged: nDiverged,
                forward_nll: fwd,
                dev_nll: dev,
                delta_null: deltaNull,
                counterfactual_mae: cf,
                cf_ci_range: singleCi,
                decision_regret: regret,
                ranking_tau: tau,
                top1_acc: top1,
                matched_err: matched,
                spatial_ood_err: spatial,
                dose_ood_err: dose,
                pr_ratio: prRatio,
                state_probe_r2: stateR2,
                fit_s: fit,
            };
        })
        .filter((r) => r.n_worlds > 0);

    return rows.sort((a, b) => {
        const av = (a as Record<string, unknown>)[sortKey.value];
        const bv = (b as Record<string, unknown>)[sortKey.value];
        const an = typeof av === "number" ? av : Number.POSITIVE_INFINITY;
        const bn = typeof bv === "number" ? bv : Number.POSITIVE_INFINITY;
        return sortAsc.value ? an - bn : bn - an;
    });
});

const robustnessRows = computed(() => {
    const ids = activeWorldIds.value;
    const metric = robustnessMetric.value;
    const filtered = records.filter((r) => ids.has(r.world));

    const rows = models
        .map((m) => {
            const byDeg = (deg: string) => {
                const degRecs = filtered.filter((r) => r.model === m.id && r.degradation === deg);
                if (metric === "counterfactual_mae") {
                    const validRecs = degRecs.filter(isValidCounterfactual);
                    return {
                        val: mean(validRecs.map((r) => r.counterfactual_mae)),
                        nDiverged: degRecs.length - validRecs.length,
                        count: degRecs.length,
                    };
                }
                return {
                    val: mean(degRecs.map((r) => r[metric])),
                    nDiverged: 0,
                    count: degRecs.length,
                };
            };
            const clean = byDeg("none");
            const drop = byDeg("channel_drop_50");
            const thin = byDeg("spike_thin_50");
            return {
                id: m.id,
                label: m.label,
                family: m.family,
                color: m.color,
                clean: clean.val,
                channel_drop_50: drop.val,
                spike_thin_50: thin.val,
                clean_diverged: clean.nDiverged,
                channel_drop_50_diverged: drop.nDiverged,
                spike_thin_50_diverged: thin.nDiverged,
                n_total: clean.count + drop.count + thin.count,
            };
        })
        .filter((r) => r.n_total > 0);

    return rows.sort((a, b) => {
        const av = (a as Record<string, unknown>)[sortKey.value];
        const bv = (b as Record<string, unknown>)[sortKey.value];
        const an = typeof av === "number" ? av : Number.POSITIVE_INFINITY;
        const bn = typeof bv === "number" ? bv : Number.POSITIVE_INFINITY;
        return sortAsc.value ? an - bn : bn - an;
    });
});

function minOf(rows: Record<string, unknown>[], key: string): number | null {
    const vals = rows
        .map((r) => r[key])
        .filter((v): v is number => typeof v === "number" && Number.isFinite(v));
    return vals.length ? Math.min(...vals) : null;
}

function maxOf(rows: Record<string, unknown>[], key: string): number | null {
    const vals = rows
        .map((r) => r[key])
        .filter((v): v is number => typeof v === "number" && Number.isFinite(v));
    return vals.length ? Math.max(...vals) : null;
}

function robustMaxOf(rows: Record<string, unknown>[], key: string): number | null {
    const vals = rows
        .map((r) => r[key])
        .filter((v): v is number => typeof v === "number" && Number.isFinite(v));
    return vals.length ? robustCeiling(vals) : null;
}

const bestForward = computed(() => minOf(aggregatedRows.value, "forward_nll"));
const maxForward = computed(() => robustMaxOf(aggregatedRows.value, "forward_nll"));
const bestCF = computed(() => minOf(aggregatedRows.value, "counterfactual_mae"));
const maxCF = computed(() => robustMaxOf(aggregatedRows.value, "counterfactual_mae"));
const bestRegret = computed(() => minOf(aggregatedRows.value, "decision_regret"));
const bestTau = computed(() => maxOf(aggregatedRows.value, "ranking_tau"));
const bestMatched = computed(() => minOf(aggregatedRows.value, "matched_err"));
const bestSpatial = computed(() => minOf(aggregatedRows.value, "spatial_ood_err"));
const bestDose = computed(() => minOf(aggregatedRows.value, "dose_ood_err"));

const bestRobClean = computed(() => minOf(robustnessRows.value, "clean"));
const bestRobDrop = computed(() => minOf(robustnessRows.value, "channel_drop_50"));
const bestRobThin = computed(() => minOf(robustnessRows.value, "spike_thin_50"));

function barWidth(val: number | null, maxVal: number | null): string {
    if (val === null || maxVal === null || maxVal <= 0) return "0%";
    const pct = Math.max(4, Math.min(100, (val / maxVal) * 100));
    return `${pct.toFixed(1)}%`;
}

function isBest(val: number | null, best: number | null): boolean {
    return val !== null && best !== null && Math.abs(val - best) < 1e-6;
}

// --- SVG Chart Geometry Helpers ---
const scatterLayout = computed(() => {
    const W = 720;
    const H = 360;
    const pad = { top: 34, right: 145, bottom: 52, left: 74 };
    const iw = W - pad.left - pad.right;
    const ih = H - pad.top - pad.bottom;

    const pts = aggregatedRows.value.filter(
        (r) => r.forward_nll !== null && r.counterfactual_mae !== null
    );
    const xs = pts.map((p) => p.forward_nll as number);
    const ys = pts.map((p) => p.counterfactual_mae as number);

    const xLo = xs.length ? Math.min(...xs) : 0;
    const xHi = xs.length ? robustCeiling(xs) : 1;
    const xMin = Math.max(0, xLo * 0.85);
    const xMax = xHi * 1.12 + 0.2;

    const useLog = logScaleY.value;
    let yMin = 0;
    let yMax = (ys.length ? robustCeiling(ys) : 100) * 1.18 + 10;
    let yTicks: number[] = [];
    let sy: (v: number) => number;

    if (useLog) {
        const posYs = ys.filter((v) => v > 0);
        const logLo = Math.floor(Math.log10(Math.max(1, posYs.length ? Math.min(...posYs) : 1)));
        const logHi = Math.ceil(Math.log10(Math.max(10, posYs.length ? Math.max(...posYs) : 1000)));
        yMin = 10 ** logLo;
        yMax = 10 ** logHi;
        const span = Math.max(logHi - logLo, 1);
        sy = (v: number) => {
            const lv = Math.log10(Math.max(v, yMin));
            return pad.top + ih - ((lv - logLo) / span) * ih;
        };
        const step = Math.max(1, Math.ceil(span / 5));
        for (let p = logLo; p <= logHi; p += step) yTicks.push(10 ** p);
    } else {
        sy = (v: number) => pad.top + ih - ((v - yMin) / Math.max(yMax - yMin, 1e-6)) * ih;
        yTicks = [0, 0.25, 0.5, 0.75, 1].map((f) => yMin + f * (yMax - yMin));
    }

    const sx = (v: number) => pad.left + ((v - xMin) / Math.max(xMax - xMin, 1e-6)) * iw;
    const xTicks = [0, 0.25, 0.5, 0.75, 1].map((f) => xMin + f * (xMax - xMin));

    const rawNodes = pts.map((p) => {
        const rawX = p.forward_nll as number;
        const rawY = p.counterfactual_mae as number;
        const clampedY = !useLog && rawY > yMax;
        const clampedX = rawX > xMax;
        const cx = clampedX ? pad.left + iw : sx(rawX);
        const cy = clampedY ? pad.top + 6 : sy(rawY);
        const r = p.decision_regret !== null ? 7 + (1 - Math.min(1, p.decision_regret)) * 7 : 9;
        const ciRange = p.cf_ci_range;
        const ciLoY =
            !clampedY && ciRange
                ? Math.min(pad.top + ih, sy(Math.max(yMin, ciRange[0])))
                : cy;
        const ciHiY =
            !clampedY && ciRange
                ? Math.max(pad.top, sy(Math.min(yMax, ciRange[1])))
                : cy;
        const placeLeft = cx > pad.left + iw * 0.78;
        return {
            ...p,
            clamped: clampedX || clampedY,
            cx,
            cy,
            r,
            ciLoY,
            ciHiY,
            lx: placeLeft ? cx - r - 8 : cx + r + 8,
            ly: cy,
            anchor: placeLeft ? "end" : "start",
            text: `${p.label}${clampedX || clampedY ? ` (↑ ${formatNum(rawY, 1)})` : ""}`,
        };
    });

    // Deterministic collision-avoidance for nearby labels (vertical relaxation)
    const minGap = 18;
    const minY = pad.top + 10;
    const maxY = H - pad.bottom - 8;
    const sorted = [...rawNodes].sort((a, b) => a.ly - b.ly);
    for (let iter = 0; iter < 8; iter++) {
        for (let i = 1; i < sorted.length; i++) {
            const prev = sorted[i - 1];
            const curr = sorted[i];
            const horizOverlap = Math.abs(prev.cx - curr.cx) < 170;
            if (horizOverlap && curr.ly - prev.ly < minGap) {
                const shift = (minGap - (curr.ly - prev.ly)) / 2;
                prev.ly = Math.max(minY, prev.ly - shift);
                curr.ly = Math.min(maxY, curr.ly + shift);
            }
        }
        // Second pass to clamp from bottom up if pushed against maxY
        for (let i = sorted.length - 2; i >= 0; i--) {
            const curr = sorted[i];
            const next = sorted[i + 1];
            const horizOverlap = Math.abs(curr.cx - next.cx) < 170;
            if (horizOverlap && next.ly - curr.ly < minGap) {
                curr.ly = Math.max(minY, next.ly - minGap);
            }
        }
    }

    return { W, H, pad, iw, ih, xTicks, yTicks, sx, sy, nodes: rawNodes, useLog };
});

const nullForwardVal = computed(() => {
    const row = aggregatedRows.value.find((r) => r.id === "null");
    return row?.forward_nll ?? null;
});

const maxCfRole = computed(() => {
    const vals: number[] = [];
    for (const r of aggregatedRows.value) {
        for (const v of [r.matched_err, r.spatial_ood_err, r.dose_ood_err]) {
            if (typeof v === "number" && Number.isFinite(v)) vals.push(v);
        }
    }
    return vals.length ? robustCeiling(vals) * 1.1 : 1;
});

const maxRobVal = computed(() => {
    const vals: number[] = [];
    for (const r of robustnessRows.value) {
        for (const v of [r.clean, r.channel_drop_50, r.spike_thin_50]) {
            if (typeof v === "number" && Number.isFinite(v)) vals.push(v);
        }
    }
    return vals.length ? robustCeiling(vals) * 1.1 : 1;
});

const activeModelId = computed(() => hoveredModel.value ?? pinnedModel.value);

const hoveredRow = computed(
    () => aggregatedRows.value.find((r) => r.id === activeModelId.value) ?? null
);

function togglePinnedModel(id: string) {
    pinnedModel.value = pinnedModel.value === id ? null : id;
}
</script>

<template>
    <div class="wl-root">
        <div v-if="data.status === 'preliminary'" class="wl-banner">
            <strong>livn v{{ data.livn_version }} (preliminary):</strong>
            showing {{ worlds.length }} completed worlds across
            {{ degradations.length }} recording conditions. Updated automatically as the full
            25-world release completes.
        </div>

        <div class="wl-topbar">
            <div class="wl-tabs" role="tablist">
                <button
                    type="button"
                    role="tab"
                    :aria-selected="activeTab === 'overview'"
                    :class="['wl-tab', { active: activeTab === 'overview' }]"
                    @click="setTab('overview')"
                >
                    Overview
                </button>
                <button
                    type="button"
                    role="tab"
                    :aria-selected="activeTab === 'forward'"
                    :class="['wl-tab', { active: activeTab === 'forward' }]"
                    @click="setTab('forward')"
                >
                    Forward Forecasting
                </button>
                <button
                    type="button"
                    role="tab"
                    :aria-selected="activeTab === 'counterfactual'"
                    :class="['wl-tab', { active: activeTab === 'counterfactual' }]"
                    @click="setTab('counterfactual')"
                >
                    Counterfactual Interventions
                </button>
                <button
                    type="button"
                    role="tab"
                    :aria-selected="activeTab === 'robustness'"
                    :class="['wl-tab', { active: activeTab === 'robustness' }]"
                    @click="setTab('robustness')"
                >
                    Observation Robustness
                </button>
            </div>

            <div class="wl-mode-switch" role="group" aria-label="Display mode">
                <button
                    type="button"
                    :class="['wl-mode-btn', { active: viewMode === 'table' }]"
                    @click="viewMode = 'table'"
                >
                    Table
                </button>
                <button
                    type="button"
                    :class="['wl-mode-btn', { active: viewMode === 'visual' }]"
                    @click="viewMode = 'visual'"
                >
                    Visual
                </button>
            </div>
        </div>

        <div v-if="activeTab !== 'robustness'" class="wl-noise-bar">
            <span class="wl-noise-label">Observation noise <em>(same worlds)</em></span>
            <div class="wl-mode-switch" role="group" aria-label="Observation noise">
                <button
                    v-for="d in degradations"
                    :key="d.id"
                    type="button"
                    :class="['wl-mode-btn', { active: selectedDegradation === d.id }]"
                    @click="selectedDegradation = d.id"
                >
                    {{ d.label }}
                </button>
            </div>
        </div>

        <div class="wl-filters">
            <label v-if="activeTab === 'robustness'" class="wl-filter">
                <span>Metric</span>
                <select v-model="robustnessMetric">
                    <option value="counterfactual_mae">Counterfactual Contrast MAE (↓)</option>
                    <option value="forward_nll">Forward Forecast NLL (↓)</option>
                </select>
            </label>

            <label class="wl-filter">
                <span>Circuit</span>
                <select v-model="selectedFamily" @change="onFamilyChange">
                    <option v-for="f in families" :key="f" :value="f">
                        {{ f === "all" ? "All circuits" : f }}
                    </option>
                </select>
            </label>

            <label class="wl-filter">
                <span>Regime</span>
                <select v-model="selectedRegime" @change="selectedWorld = 'all'">
                    <option
                        v-for="r in regimes"
                        :key="r"
                        :value="r"
                        :disabled="r !== 'all' && !availableRegimes.has(r)"
                    >
                        {{ r === "all" ? "All regimes" : r }}
                    </option>
                </select>
            </label>

            <label class="wl-filter">
                <span>Actuation</span>
                <select v-model="selectedActuation" @change="selectedWorld = 'all'">
                    <option
                        v-for="a in actuations"
                        :key="a"
                        :value="a"
                        :disabled="a !== 'all' && !availableActuations.has(a)"
                    >
                        {{ a === "all" ? "All modalities" : formatActuation(a) }}
                    </option>
                </select>
            </label>

            <label class="wl-filter wl-filter-wide">
                <span>World</span>
                <select v-model="selectedWorld">
                    <option value="all">
                        All matching ({{ matchingWorlds.length }})
                    </option>
                    <option v-for="w in matchingWorlds" :key="w.id" :value="w.id">
                        {{ w.id }}
                    </option>
                </select>
            </label>
        </div>

        <div v-if="activeWorldIds.size === 0" class="wl-empty">
            No worlds match the selected filters.
        </div>

        <!-- ==================== VISUAL MODE ==================== -->
        <div v-else-if="viewMode === 'visual'" class="wl-visual">
            <!-- Overview: 2D Pareto scatter (Forward NLL vs Counterfactual MAE) -->
            <div v-if="activeTab === 'overview'" class="wl-chart-card">
                <div class="wl-chart-header">
                    <div>
                        <h4>Forward Forecasting vs. Counterfactual Accuracy</h4>
                        <p class="wl-chart-sub">
                            Closer to the bottom-left corner is better. Larger circles indicate
                            lower Decision Regret.
                        </p>
                    </div>
                    <div class="wl-chart-controls">
                        <div class="wl-mode-switch" role="group" aria-label="Y-axis scale">
                            <button
                                type="button"
                                :class="['wl-mode-btn', { active: !logScaleY }]"
                                @click="logScaleY = false"
                            >
                                Linear
                            </button>
                            <button
                                type="button"
                                :class="['wl-mode-btn', { active: logScaleY }]"
                                @click="logScaleY = true"
                            >
                                Log Y
                            </button>
                        </div>
                    </div>
                </div>

                <svg
                    :viewBox="`0 0 ${scatterLayout.W} ${scatterLayout.H}`"
                    class="wl-svg"
                    role="img"
                    aria-label="Forward NLL vs Counterfactual MAE scatter plot"
                >
                    <!-- Gridlines -->
                    <g class="wl-grid">
                        <line
                            v-for="(t, i) in scatterLayout.xTicks"
                            :key="'gx-' + i"
                            :x1="scatterLayout.sx(t)"
                            :x2="scatterLayout.sx(t)"
                            :y1="scatterLayout.pad.top"
                            :y2="scatterLayout.H - scatterLayout.pad.bottom"
                        />
                        <line
                            v-for="(t, i) in scatterLayout.yTicks"
                            :key="'gy-' + i"
                            :x1="scatterLayout.pad.left"
                            :x2="scatterLayout.W - scatterLayout.pad.right"
                            :y1="scatterLayout.sy(t)"
                            :y2="scatterLayout.sy(t)"
                        />
                    </g>

                    <!-- Axes -->
                    <line
                        class="wl-axis"
                        :x1="scatterLayout.pad.left"
                        :x2="scatterLayout.W - scatterLayout.pad.right"
                        :y1="scatterLayout.H - scatterLayout.pad.bottom"
                        :y2="scatterLayout.H - scatterLayout.pad.bottom"
                    />
                    <line
                        class="wl-axis"
                        :x1="scatterLayout.pad.left"
                        :x2="scatterLayout.pad.left"
                        :y1="scatterLayout.pad.top"
                        :y2="scatterLayout.H - scatterLayout.pad.bottom"
                    />

                    <!-- Ticks -->
                    <text
                        v-for="(t, i) in scatterLayout.xTicks"
                        :key="'tx-' + i"
                        class="wl-tick"
                        :x="scatterLayout.sx(t)"
                        :y="scatterLayout.H - scatterLayout.pad.bottom + 18"
                        text-anchor="middle"
                    >
                        {{ t.toFixed(1) }}
                    </text>
                    <text
                        v-for="(t, i) in scatterLayout.yTicks"
                        :key="'ty-' + i"
                        class="wl-tick"
                        :x="scatterLayout.pad.left - 10"
                        :y="scatterLayout.sy(t) + 4"
                        text-anchor="end"
                    >
                        {{ formatNum(t, 0) }}
                    </text>

                    <!-- Axis labels -->
                    <text
                        class="wl-axis-label"
                        :x="scatterLayout.pad.left + scatterLayout.iw / 2"
                        :y="scatterLayout.H - 10"
                        text-anchor="middle"
                    >
                        Forward Forecast NLL (↓ better)
                    </text>
                    <text
                        class="wl-axis-label"
                        :transform="`translate(18, ${scatterLayout.pad.top + scatterLayout.ih / 2}) rotate(-90)`"
                        text-anchor="middle"
                    >
                        Counterfactual Contrast MAE (↓ better)
                    </text>

                    <!-- Quadrant cue -->
                    <text
                        class="wl-cue"
                        :x="scatterLayout.pad.left + 10"
                        :y="scatterLayout.H - scatterLayout.pad.bottom - 10"
                    >
                        ↙ Better
                    </text>

                    <!-- Layer 1: 95% CI whiskers + data points -->
                    <g
                        v-for="n in scatterLayout.nodes"
                        :key="'pt-' + n.id"
                        class="wl-point"
                        @mouseenter="hoveredModel = n.id"
                        @mouseleave="hoveredModel = null"
                        @click="togglePinnedModel(n.id)"
                    >
                        <line
                            v-if="!n.clamped && Math.abs(n.ciLoY - n.ciHiY) > 2"
                            :x1="n.cx"
                            :x2="n.cx"
                            :y1="n.ciHiY"
                            :y2="n.ciLoY"
                            :stroke="n.color"
                            stroke-width="2"
                            stroke-opacity="0.45"
                        />
                        <circle
                            :cx="n.cx"
                            :cy="n.cy"
                            :r="n.r"
                            :fill="n.clamped ? 'none' : n.color"
                            :fill-opacity="activeModelId && activeModelId !== n.id ? 0.35 : 0.85"
                            :stroke="n.color"
                            :stroke-dasharray="n.clamped ? '3 2' : undefined"
                            :stroke-width="pinnedModel === n.id ? 3 : 2"
                        />
                    </g>

                    <!-- Layer 2: Collision-resolved labels (always above all dots) -->
                    <g
                        v-for="n in scatterLayout.nodes"
                        :key="'lbl-' + n.id"
                        class="wl-point"
                        @mouseenter="hoveredModel = n.id"
                        @mouseleave="hoveredModel = null"
                        @click="togglePinnedModel(n.id)"
                    >
                        <line
                            v-if="Math.abs(n.ly - n.cy) > 4"
                            :x1="n.cx"
                            :y1="n.cy"
                            :x2="n.lx + (n.anchor === 'end' ? 3 : -3)"
                            :y2="n.ly"
                            :stroke="n.color"
                            stroke-width="1"
                            stroke-opacity="0.55"
                        />
                        <text
                            class="wl-point-label"
                            :x="n.lx"
                            :y="n.ly + 4"
                            :text-anchor="n.anchor"
                            :fill-opacity="activeModelId && activeModelId !== n.id ? 0.45 : 1"
                        >
                            {{ n.text }}
                        </text>
                    </g>
                </svg>

                <!-- Dedicated fixed-height readout bar below SVG (zero layout shift on hover/click) -->
                <div class="wl-readout-bar">
                    <template v-if="hoveredRow">
                        <span class="wl-dot" :style="{ background: hoveredRow.color }" />
                        <strong>{{ hoveredRow.label }}</strong>:
                        NLL {{ formatNum(hoveredRow.forward_nll, 3) }},
                        MAE {{ formatNum(hoveredRow.counterfactual_mae, 1) }},
                        Regret {{ formatNum(hoveredRow.decision_regret, 3) }},
                        τ {{ hoveredRow.ranking_tau !== null ? hoveredRow.ranking_tau.toFixed(2) : "—" }}
                        <span v-if="pinnedModel === hoveredRow.id" class="wl-pin-tag">
                            (pinned · click again to clear)
                        </span>
                    </template>
                    <span v-else class="wl-readout-hint">
                        Hover or click any model point to inspect exact metrics.
                    </span>
                </div>
            </div>

            <!-- Forward Forecasting: Horizontal Bar Chart with Null Reference -->
            <div v-else-if="activeTab === 'forward'" class="wl-chart-card">
                <div class="wl-chart-header">
                    <div>
                        <h4>Forward Forecasting NLL by Model (↓ better)</h4>
                        <p class="wl-chart-sub">
                            Solid bar: held-out test NLL. Faint bar: validation NLL.
                            Dashed line marks the Empirical Null reference.
                        </p>
                    </div>
                </div>
                <div class="wl-hbar-list">
                    <div
                        v-for="row in aggregatedRows"
                        :key="row.id"
                        class="wl-hbar-row"
                    >
                        <div class="wl-hbar-label">
                            <span class="wl-dot" :style="{ background: row.color }" />
                            <span>{{ row.label }}</span>
                        </div>
                        <div class="wl-hbar-track-wrap">
                            <div class="wl-hbar-track">
                                <div
                                    class="wl-hbar-fill"
                                    :style="{
                                        width: barWidth(row.forward_nll, maxForward),
                                        background: row.color,
                                    }"
                                />
                                <div
                                    v-if="nullForwardVal !== null && maxForward"
                                    class="wl-null-line"
                                    :style="{ left: barWidth(nullForwardVal, maxForward) }"
                                    title="Empirical Null"
                                />
                            </div>
                            <div class="wl-hbar-track wl-hbar-track-thin">
                                <div
                                    class="wl-hbar-fill wl-hbar-faint"
                                    :style="{
                                        width: barWidth(row.dev_nll, maxForward),
                                        background: row.color,
                                    }"
                                />
                            </div>
                        </div>
                        <div class="wl-hbar-val" :class="{ best: isBest(row.forward_nll, bestForward) }">
                            {{ formatNum(row.forward_nll, 3) }}
                            <span class="muted">({{ formatNum(row.dev_nll, 3) }})</span>
                        </div>
                    </div>
                </div>
            </div>

            <!-- Counterfactual Interventions: Perturbation Role Breakdown + Decision Regret -->
            <div v-else-if="activeTab === 'counterfactual'" class="wl-chart-grid">
                <div class="wl-chart-card">
                    <div class="wl-chart-header">
                        <div>
                            <h4>Counterfactual Error by Perturbation Role (↓ better)</h4>
                            <div class="wl-legend">
                                <span><i class="wl-swatch" style="background: #2563eb" /> Matched Pulse</span>
                                <span><i class="wl-swatch" style="background: #d97706" /> Unseen Site (OOD)</span>
                                <span><i class="wl-swatch" style="background: #7c3aed" /> 2× Dose/Width (OOD)</span>
                            </div>
                        </div>
                    </div>
                    <div class="wl-grouped-list">
                        <div v-for="row in aggregatedRows" :key="row.id" class="wl-grouped-row">
                            <div class="wl-grouped-label">{{ row.label }}</div>
                            <div class="wl-grouped-bars">
                                <div class="wl-mini-bar">
                                    <div
                                        class="wl-mini-fill"
                                        style="background: #2563eb"
                                        :style="{ width: barWidth(row.matched_err, maxCfRole) }"
                                    />
                                    <span>{{ formatNum(row.matched_err, 1) }}</span>
                                </div>
                                <div class="wl-mini-bar">
                                    <div
                                        class="wl-mini-fill"
                                        style="background: #d97706"
                                        :style="{ width: barWidth(row.spatial_ood_err, maxCfRole) }"
                                    />
                                    <span>{{ formatNum(row.spatial_ood_err, 1) }}</span>
                                </div>
                                <div class="wl-mini-bar">
                                    <div
                                        class="wl-mini-fill"
                                        style="background: #7c3aed"
                                        :style="{ width: barWidth(row.dose_ood_err, maxCfRole) }"
                                    />
                                    <span>{{ formatNum(row.dose_ood_err, 1) }}</span>
                                </div>
                            </div>
                        </div>
                    </div>
                </div>

                <div class="wl-chart-card">
                    <div class="wl-chart-header">
                        <div>
                            <h4>Decision Regret (↓) &amp; Rank τ (↑)</h4>
                            <p class="wl-chart-sub">
                                0.0 = oracle intervention choice; 1.0 = worst choice.
                            </p>
                        </div>
                    </div>
                    <div class="wl-hbar-list">
                        <div v-for="row in aggregatedRows" :key="row.id" class="wl-hbar-row">
                            <div class="wl-hbar-label">
                                <span class="wl-dot" :style="{ background: row.color }" />
                                <span>{{ row.label }}</span>
                            </div>
                            <div class="wl-hbar-track-wrap">
                                <div class="wl-hbar-track">
                                    <div
                                        class="wl-hbar-fill"
                                        :style="{
                                            width: barWidth(row.decision_regret, 1.0),
                                            background: row.color,
                                        }"
                                    />
                                </div>
                            </div>
                            <div class="wl-hbar-val">
                                <span :class="{ best: isBest(row.decision_regret, bestRegret) }">
                                    {{ formatNum(row.decision_regret, 3) }}
                                </span>
                                <span class="muted">
                                    (τ {{ row.ranking_tau !== null ? (row.ranking_tau >= 0 ? "+" : "") + row.ranking_tau.toFixed(2) : "—" }})
                                </span>
                            </div>
                        </div>
                    </div>
                </div>
            </div>

            <!-- Observation Robustness: Clean vs 50% Channel Dropout vs 50% Spike Thinning -->
            <div v-else class="wl-chart-card">
                <div class="wl-chart-header">
                    <div>
                        <h4>
                            Observation Robustness:
                            {{ robustnessMetric === "forward_nll" ? "Forward Forecast NLL (↓)" : "Counterfactual Contrast MAE (↓)" }}
                        </h4>
                        <div class="wl-legend">
                            <span><i class="wl-swatch" style="background: #0d9488" /> Clean</span>
                            <span><i class="wl-swatch" style="background: #d97706" /> 50% Channel Dropout</span>
                            <span><i class="wl-swatch" style="background: #e11d48" /> 50% Spike Thinning</span>
                        </div>
                    </div>
                </div>
                <div class="wl-grouped-list">
                    <div v-for="row in robustnessRows" :key="row.id" class="wl-grouped-row">
                        <div class="wl-grouped-label">{{ row.label }}</div>
                        <div class="wl-grouped-bars">
                            <div class="wl-mini-bar">
                                <div
                                    class="wl-mini-fill"
                                    style="background: #0d9488"
                                    :style="{ width: barWidth(row.clean, maxRobVal) }"
                                />
                                <span>
                                    {{ formatNum(row.clean, robustnessMetric === "forward_nll" ? 3 : 1) }}
                                    <small v-if="row.clean_diverged > 0" class="wl-ci">
                                        ({{ row.clean_diverged }} div.)
                                    </small>
                                </span>
                            </div>
                            <div class="wl-mini-bar">
                                <div
                                    class="wl-mini-fill"
                                    style="background: #d97706"
                                    :style="{ width: barWidth(row.channel_drop_50, maxRobVal) }"
                                />
                                <span>
                                    {{ formatNum(row.channel_drop_50, robustnessMetric === "forward_nll" ? 3 : 1) }}
                                    <small v-if="row.channel_drop_50_diverged > 0" class="wl-ci">
                                        ({{ row.channel_drop_50_diverged }} div.)
                                    </small>
                                </span>
                            </div>
                            <div class="wl-mini-bar">
                                <div
                                    class="wl-mini-fill"
                                    style="background: #e11d48"
                                    :style="{ width: barWidth(row.spike_thin_50, maxRobVal) }"
                                />
                                <span>
                                    {{ formatNum(row.spike_thin_50, robustnessMetric === "forward_nll" ? 3 : 1) }}
                                    <small v-if="row.spike_thin_50_diverged > 0" class="wl-ci">
                                        ({{ row.spike_thin_50_diverged }} div.)
                                    </small>
                                </span>
                            </div>
                        </div>
                    </div>
                </div>
            </div>
        </div>

        <!-- ==================== TABLE MODE ==================== -->
        <div v-else class="wl-table-wrap">
            <table v-if="activeTab === 'overview'" class="wl-table">
                <thead>
                    <tr>
                        <th>Model</th>
                        <th>Family</th>
                        <th class="num sortable" @click="toggleSort('forward_nll')">
                            Forward NLL ↓
                            <span v-if="sortKey === 'forward_nll'">{{ sortAsc ? "▲" : "▼" }}</span>
                        </th>
                        <th class="num sortable" @click="toggleSort('counterfactual_mae')">
                            Counterfactual MAE ↓
                            <span v-if="sortKey === 'counterfactual_mae'">{{ sortAsc ? "▲" : "▼" }}</span>
                        </th>
                        <th class="num sortable" @click="toggleSort('decision_regret')">
                            Decision Regret ↓
                            <span v-if="sortKey === 'decision_regret'">{{ sortAsc ? "▲" : "▼" }}</span>
                        </th>
                        <th class="num sortable" @click="toggleSort('ranking_tau')">
                            Rank τ ↑
                            <span v-if="sortKey === 'ranking_tau'">{{ sortAsc ? "▲" : "▼" }}</span>
                        </th>
                        <th class="num sortable" @click="toggleSort('fit_s')">
                            Fit (s)
                            <span v-if="sortKey === 'fit_s'">{{ sortAsc ? "▲" : "▼" }}</span>
                        </th>
                    </tr>
                </thead>
                <tbody>
                    <tr v-for="row in aggregatedRows" :key="row.id">
                        <td class="model-name">
                            <span class="wl-dot" :style="{ background: row.color }" />
                            {{ row.label }}
                        </td>
                        <td class="muted">{{ row.family }}</td>
                        <td class="num" :class="{ best: isBest(row.forward_nll, bestForward) }">
                            <div class="metric-cell">
                                <span>{{ formatNum(row.forward_nll, 3) }}</span>
                                <div class="bar-track">
                                    <div
                                        class="bar-fill"
                                        :style="{ width: barWidth(row.forward_nll, maxForward) }"
                                    />
                                </div>
                            </div>
                        </td>
                        <td class="num" :class="{ best: isBest(row.counterfactual_mae, bestCF) }">
                            <div class="metric-cell">
                                <span>
                                    {{ formatNum(row.counterfactual_mae, 1) }}
                                    <small v-if="row.cf_ci_range" class="wl-ci">
                                        [{{ formatNum(row.cf_ci_range[0], 1) }}, {{ formatNum(row.cf_ci_range[1], 1) }}]
                                    </small>
                                    <small v-if="row.n_diverged > 0" class="wl-ci">
                                        ({{ row.n_diverged }} div.)
                                    </small>
                                </span>
                                <div class="bar-track">
                                    <div
                                        class="bar-fill bar-accent"
                                        :style="{ width: barWidth(row.counterfactual_mae, maxCF) }"
                                    />
                                </div>
                            </div>
                        </td>
                        <td class="num" :class="{ best: isBest(row.decision_regret, bestRegret) }">
                            {{ formatNum(row.decision_regret, 3) }}
                        </td>
                        <td class="num" :class="{ best: isBest(row.ranking_tau, bestTau) }">
                            {{
                                row.ranking_tau === null
                                    ? "—"
                                    : `${row.ranking_tau >= 0 ? "+" : ""}${row.ranking_tau.toFixed(2)}`
                            }}
                        </td>
                        <td class="num muted">{{ formatNum(row.fit_s, 1) }}</td>
                    </tr>
                </tbody>
            </table>

            <table v-else-if="activeTab === 'forward'" class="wl-table">
                <thead>
                    <tr>
                        <th>Model</th>
                        <th>Family</th>
                        <th class="num sortable" @click="toggleSort('forward_nll')">
                            Test NLL ↓
                            <span v-if="sortKey === 'forward_nll'">{{ sortAsc ? "▲" : "▼" }}</span>
                        </th>
                        <th class="num sortable" @click="toggleSort('dev_nll')">
                            Val NLL ↓
                            <span v-if="sortKey === 'dev_nll'">{{ sortAsc ? "▲" : "▼" }}</span>
                        </th>
                        <th class="num sortable" @click="toggleSort('delta_null')">
                            Δ vs Null ↓
                            <span v-if="sortKey === 'delta_null'">{{ sortAsc ? "▲" : "▼" }}</span>
                        </th>
                    </tr>
                </thead>
                <tbody>
                    <tr v-for="row in aggregatedRows" :key="row.id">
                        <td class="model-name">
                            <span class="wl-dot" :style="{ background: row.color }" />
                            {{ row.label }}
                        </td>
                        <td class="muted">{{ row.family }}</td>
                        <td class="num" :class="{ best: isBest(row.forward_nll, bestForward) }">
                            <div class="metric-cell">
                                <span>{{ formatNum(row.forward_nll, 3) }}</span>
                                <div class="bar-track">
                                    <div
                                        class="bar-fill"
                                        :style="{ width: barWidth(row.forward_nll, maxForward) }"
                                    />
                                </div>
                            </div>
                        </td>
                        <td class="num muted">{{ formatNum(row.dev_nll, 3) }}</td>
                        <td class="num">
                            {{
                                row.delta_null === null
                                    ? "—"
                                    : `${row.delta_null > 0 ? "+" : ""}${row.delta_null.toFixed(3)}`
                            }}
                        </td>
                    </tr>
                </tbody>
            </table>

            <table v-else-if="activeTab === 'counterfactual'" class="wl-table">
                <thead>
                    <tr>
                        <th>Model</th>
                        <th class="num sortable" @click="toggleSort('counterfactual_mae')">
                            Mean Contrast MAE ↓
                            <span v-if="sortKey === 'counterfactual_mae'">{{ sortAsc ? "▲" : "▼" }}</span>
                        </th>
                        <th class="num sortable" @click="toggleSort('matched_err')">
                            Matched Pulse ↓
                            <span v-if="sortKey === 'matched_err'">{{ sortAsc ? "▲" : "▼" }}</span>
                        </th>
                        <th class="num sortable" @click="toggleSort('spatial_ood_err')">
                            Unseen Site (OOD) ↓
                            <span v-if="sortKey === 'spatial_ood_err'">{{ sortAsc ? "▲" : "▼" }}</span>
                        </th>
                        <th class="num sortable" @click="toggleSort('dose_ood_err')">
                            2× Dose/Width (OOD) ↓
                            <span v-if="sortKey === 'dose_ood_err'">{{ sortAsc ? "▲" : "▼" }}</span>
                        </th>
                        <th class="num sortable" @click="toggleSort('decision_regret')">
                            Decision Regret ↓
                            <span v-if="sortKey === 'decision_regret'">{{ sortAsc ? "▲" : "▼" }}</span>
                        </th>
                        <th class="num sortable" @click="toggleSort('ranking_tau')">
                            Rank τ ↑
                            <span v-if="sortKey === 'ranking_tau'">{{ sortAsc ? "▲" : "▼" }}</span>
                        </th>
                    </tr>
                </thead>
                <tbody>
                    <tr v-for="row in aggregatedRows" :key="row.id">
                        <td class="model-name">
                            <span class="wl-dot" :style="{ background: row.color }" />
                            {{ row.label }}
                        </td>
                        <td class="num" :class="{ best: isBest(row.counterfactual_mae, bestCF) }">
                            <div class="metric-cell">
                                <span>
                                    {{ formatNum(row.counterfactual_mae, 1) }}
                                    <small v-if="row.cf_ci_range" class="wl-ci">
                                        [{{ formatNum(row.cf_ci_range[0], 1) }}, {{ formatNum(row.cf_ci_range[1], 1) }}]
                                    </small>
                                    <small v-if="row.n_diverged > 0" class="wl-ci">
                                        ({{ row.n_diverged }} div.)
                                    </small>
                                </span>
                                <div class="bar-track">
                                    <div
                                        class="bar-fill bar-accent"
                                        :style="{ width: barWidth(row.counterfactual_mae, maxCF) }"
                                    />
                                </div>
                            </div>
                        </td>
                        <td class="num" :class="{ best: isBest(row.matched_err, bestMatched) }">
                            {{ formatNum(row.matched_err, 1) }}
                        </td>
                        <td class="num" :class="{ best: isBest(row.spatial_ood_err, bestSpatial) }">
                            {{ formatNum(row.spatial_ood_err, 1) }}
                        </td>
                        <td class="num" :class="{ best: isBest(row.dose_ood_err, bestDose) }">
                            {{ formatNum(row.dose_ood_err, 1) }}
                        </td>
                        <td class="num" :class="{ best: isBest(row.decision_regret, bestRegret) }">
                            {{ formatNum(row.decision_regret, 3) }}
                        </td>
                        <td class="num" :class="{ best: isBest(row.ranking_tau, bestTau) }">
                            {{
                                row.ranking_tau === null
                                    ? "—"
                                    : `${row.ranking_tau >= 0 ? "+" : ""}${row.ranking_tau.toFixed(2)}`
                            }}
                        </td>
                    </tr>
                </tbody>
            </table>

            <table v-else class="wl-table">
                <thead>
                    <tr>
                        <th>Model</th>
                        <th>Family</th>
                        <th class="num sortable" @click="toggleSort('clean')">
                            Clean ↓
                            <span v-if="sortKey === 'clean'">{{ sortAsc ? "▲" : "▼" }}</span>
                        </th>
                        <th class="num sortable" @click="toggleSort('channel_drop_50')">
                            50% Channel Dropout ↓
                            <span v-if="sortKey === 'channel_drop_50'">{{ sortAsc ? "▲" : "▼" }}</span>
                        </th>
                        <th class="num sortable" @click="toggleSort('spike_thin_50')">
                            50% Spike Thinning ↓
                            <span v-if="sortKey === 'spike_thin_50'">{{ sortAsc ? "▲" : "▼" }}</span>
                        </th>
                    </tr>
                </thead>
                <tbody>
                    <tr v-for="row in robustnessRows" :key="row.id">
                        <td class="model-name">
                            <span class="wl-dot" :style="{ background: row.color }" />
                            {{ row.label }}
                        </td>
                        <td class="muted">{{ row.family }}</td>
                        <td class="num" :class="{ best: isBest(row.clean, bestRobClean) }">
                            {{ formatNum(row.clean, robustnessMetric === "forward_nll" ? 3 : 1) }}
                            <small v-if="row.clean_diverged > 0" class="wl-ci">
                                ({{ row.clean_diverged }} div.)
                            </small>
                        </td>
                        <td
                            class="num"
                            :class="{ best: isBest(row.channel_drop_50, bestRobDrop) }"
                        >
                            {{
                                formatNum(
                                    row.channel_drop_50,
                                    robustnessMetric === "forward_nll" ? 3 : 1
                                )
                            }}
                            <small v-if="row.channel_drop_50_diverged > 0" class="wl-ci">
                                ({{ row.channel_drop_50_diverged }} div.)
                            </small>
                        </td>
                        <td
                            class="num"
                            :class="{ best: isBest(row.spike_thin_50, bestRobThin) }"
                        >
                            {{
                                formatNum(
                                    row.spike_thin_50,
                                    robustnessMetric === "forward_nll" ? 3 : 1
                                )
                            }}
                            <small v-if="row.spike_thin_50_diverged > 0" class="wl-ci">
                                ({{ row.spike_thin_50_diverged }} div.)
                            </small>
                        </td>
                    </tr>
                </tbody>
            </table>
        </div>
    </div>
</template>

<style>
/* Expand VitePress content column on desktop strictly for the baselines page */
@media (min-width: 960px) {
    .worlds-baselines-page .VPDoc .container,
    .worlds-baselines-page .VPDoc .content,
    .worlds-baselines-page .VPDoc .content-container {
        max-width: 100% !important;
    }
}
</style>

<style scoped>
.wl-root {
    margin: 1.5rem 0;
}

.wl-banner {
    padding: 0.75rem 1rem;
    margin-bottom: 1rem;
    border-radius: 8px;
    border: 1px solid var(--vp-c-border);
    background: var(--vp-c-bg-soft);
    font-size: 0.9rem;
    color: var(--vp-c-text-2);
}

.wl-topbar {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 0.75rem;
    border-bottom: 1px solid var(--vp-c-divider);
    margin-bottom: 1rem;
    padding-bottom: 0.5rem;
}

.wl-tabs {
    display: flex;
    flex-wrap: wrap;
    gap: 0.4rem;
}

.wl-tab {
    padding: 0.4rem 0.85rem;
    border-radius: 6px;
    border: 1px solid transparent;
    background: transparent;
    color: var(--vp-c-text-2);
    font-size: 0.9rem;
    font-weight: 500;
    cursor: pointer;
    transition: background 0.15s, color 0.15s, border-color 0.15s;
}

.wl-tab:hover {
    color: var(--vp-c-text-1);
    background: var(--vp-c-bg-soft);
}

.wl-tab.active {
    color: var(--vp-c-brand-1);
    background: var(--vp-c-brand-soft);
    border-color: var(--vp-c-brand-1);
}

.wl-mode-switch {
    display: inline-flex;
    padding: 2px;
    border-radius: 8px;
    background: var(--vp-c-bg-soft);
    border: 1px solid var(--vp-c-border);
}

.wl-mode-btn {
    padding: 0.3rem 0.75rem;
    border-radius: 6px;
    border: none;
    background: transparent;
    color: var(--vp-c-text-2);
    font-size: 0.85rem;
    font-weight: 500;
    cursor: pointer;
    transition: background 0.15s, color 0.15s;
}

.wl-mode-btn.active {
    background: var(--vp-c-bg);
    color: var(--vp-c-brand-1);
    box-shadow: 0 1px 2px rgba(0, 0, 0, 0.08);
}

.wl-noise-bar {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 0.75rem;
    margin-bottom: 0.65rem;
    padding: 0.5rem 0.9rem;
    border-radius: 8px;
    background: var(--vp-c-bg-soft);
    border: 1px solid var(--vp-c-border);
}

.wl-noise-label {
    font-size: 0.84rem;
    font-weight: 600;
    color: var(--vp-c-text-1);
}

.wl-noise-label em {
    font-style: normal;
    font-weight: 400;
    color: var(--vp-c-text-2);
}

.wl-ci {
    font-weight: 400;
    font-size: 0.78rem;
    color: var(--vp-c-text-2);
    margin-left: 0.15rem;
}

.wl-filters {
    display: flex;
    flex-wrap: wrap;
    gap: 0.75rem;
    margin-bottom: 1rem;
    padding: 0.75rem 0.9rem;
    border-radius: 8px;
    background: var(--vp-c-bg-soft);
    border: 1px solid var(--vp-c-border);
}

.wl-filter {
    display: flex;
    flex-direction: column;
    gap: 0.25rem;
    font-size: 0.78rem;
    color: var(--vp-c-text-2);
    min-width: 130px;
}

.wl-filter-wide {
    min-width: 220px;
    flex: 1 1 220px;
}

.wl-filter select {
    padding: 0.35rem 0.55rem;
    border-radius: 6px;
    border: 1px solid var(--vp-c-border);
    background: var(--vp-c-bg);
    color: var(--vp-c-text-1);
    font-size: 0.85rem;
}

.wl-dot {
    display: inline-block;
    width: 8px;
    height: 8px;
    border-radius: 50%;
    margin-right: 0.45rem;
    vertical-align: middle;
}

/* --- Visual Mode --- */
.wl-visual {
    display: flex;
    flex-direction: column;
    gap: 1rem;
}

.wl-chart-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(380px, 1fr));
    gap: 1rem;
}

.wl-chart-card {
    padding: 1rem 1.2rem;
    border-radius: 10px;
    border: 1px solid var(--vp-c-border);
    background: var(--vp-c-bg-soft);
}

.wl-chart-header {
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: flex-start;
    gap: 0.5rem;
    margin-bottom: 0.85rem;
}

.wl-chart-header h4 {
    margin: 0;
    font-size: 0.98rem;
    font-weight: 600;
    color: var(--vp-c-text-1);
}

.wl-chart-sub {
    margin: 0.2rem 0 0;
    font-size: 0.82rem;
    color: var(--vp-c-text-2);
}

.wl-chart-controls {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 0.5rem;
}

.wl-tooltip-pill {
    padding: 0.3rem 0.65rem;
    border-radius: 6px;
    background: var(--vp-c-bg);
    border: 1px solid var(--vp-c-border);
    font-size: 0.8rem;
    color: var(--vp-c-text-1);
    font-variant-numeric: tabular-nums;
}

.wl-readout-bar {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 6px;
    min-height: 34px;
    padding: 6px 12px;
    margin-top: 8px;
    border-radius: 8px;
    border: 1px solid var(--vp-c-divider);
    background: var(--vp-c-bg-soft);
    font-size: 0.82rem;
    color: var(--vp-c-text-1);
    font-variant-numeric: tabular-nums;
}

.wl-readout-hint,
.wl-pin-tag {
    color: var(--vp-c-text-3);
    font-size: 0.78rem;
}

.wl-legend {
    display: flex;
    flex-wrap: wrap;
    gap: 0.85rem;
    margin-top: 0.35rem;
    font-size: 0.8rem;
    color: var(--vp-c-text-2);
}

.wl-swatch {
    display: inline-block;
    width: 10px;
    height: 10px;
    border-radius: 2px;
    margin-right: 0.3rem;
    vertical-align: middle;
}

.wl-svg {
    width: 100%;
    max-height: 420px;
    display: block;
}

.wl-grid line {
    stroke: var(--vp-c-divider);
    stroke-dasharray: 3 3;
    stroke-width: 1;
}

.wl-axis {
    stroke: var(--vp-c-text-3);
    stroke-width: 1.2;
}

.wl-tick {
    fill: var(--vp-c-text-2);
    font-size: 11px;
    font-variant-numeric: tabular-nums;
}

.wl-axis-label {
    fill: var(--vp-c-text-2);
    font-size: 12px;
    font-weight: 500;
}

.wl-cue {
    fill: var(--vp-c-brand-1);
    font-size: 11px;
    font-weight: 600;
    opacity: 0.8;
}

.wl-point {
    cursor: pointer;
}

.wl-point-label {
    fill: var(--vp-c-text-1);
    font-size: 12px;
    font-weight: 600;
    paint-order: stroke;
    stroke: var(--vp-c-bg-soft);
    stroke-width: 4px;
    stroke-linejoin: round;
}

.wl-hbar-list {
    display: flex;
    flex-direction: column;
    gap: 0.75rem;
}

.wl-hbar-row {
    display: grid;
    grid-template-columns: 185px 1fr 125px;
    align-items: center;
    gap: 0.75rem;
    font-size: 0.86rem;
}

.wl-hbar-label {
    font-weight: 600;
    color: var(--vp-c-text-1);
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
}

.wl-hbar-track-wrap {
    display: flex;
    flex-direction: column;
    gap: 3px;
}

.wl-hbar-track {
    position: relative;
    height: 14px;
    border-radius: 4px;
    background: var(--vp-c-bg);
    overflow: hidden;
}

.wl-hbar-track-thin {
    height: 6px;
}

.wl-hbar-fill {
    height: 100%;
    border-radius: 4px;
    transition: width 0.25s ease;
}

.wl-hbar-faint {
    opacity: 0.35;
}

.wl-null-line {
    position: absolute;
    top: 0;
    bottom: 0;
    width: 2px;
    border-left: 2px dashed var(--vp-c-text-2);
}

.wl-hbar-val {
    text-align: right;
    font-variant-numeric: tabular-nums;
    white-space: nowrap;
}

.wl-grouped-list {
    display: flex;
    flex-direction: column;
    gap: 0.85rem;
}

.wl-grouped-row {
    display: grid;
    grid-template-columns: 175px 1fr;
    align-items: center;
    gap: 0.75rem;
}

.wl-grouped-label {
    font-size: 0.86rem;
    font-weight: 600;
    color: var(--vp-c-text-1);
}

.wl-grouped-bars {
    display: flex;
    flex-direction: column;
    gap: 4px;
}

.wl-mini-bar {
    display: grid;
    grid-template-columns: 1fr 56px;
    align-items: center;
    gap: 0.5rem;
    font-size: 0.78rem;
    font-variant-numeric: tabular-nums;
    color: var(--vp-c-text-2);
}

.wl-mini-fill {
    height: 9px;
    border-radius: 3px;
    transition: width 0.25s ease;
}

/* --- Table Mode --- */
.wl-table-wrap {
    overflow-x: auto;
}

.wl-table {
    width: 100%;
    border-collapse: collapse;
    font-size: 0.9rem;
    margin: 0;
}

.wl-table th,
.wl-table td {
    padding: 0.65rem 0.85rem;
    border-bottom: 1px solid var(--vp-c-divider);
    text-align: left;
    white-space: nowrap;
}

.wl-table th {
    font-weight: 600;
    color: var(--vp-c-text-2);
    background: var(--vp-c-bg-soft);
}

.wl-table th.sortable {
    cursor: pointer;
    user-select: none;
}

.wl-table th.sortable:hover {
    color: var(--vp-c-text-1);
}

.wl-table .num {
    text-align: right;
    font-variant-numeric: tabular-nums;
}

.wl-table .model-name {
    font-weight: 600;
    color: var(--vp-c-text-1);
}

.wl-table .muted,
.muted {
    color: var(--vp-c-text-2);
}

.wl-table .best,
.best {
    font-weight: 700;
    color: var(--vp-c-brand-1);
}

.metric-cell {
    display: inline-flex;
    flex-direction: column;
    align-items: flex-end;
    gap: 0.25rem;
    min-width: 84px;
}

.bar-track {
    width: 84px;
    height: 4px;
    border-radius: 2px;
    background: var(--vp-c-divider);
    overflow: hidden;
}

.bar-fill {
    height: 100%;
    border-radius: 2px;
    background: var(--vp-c-brand-2);
}

.bar-accent {
    background: var(--vp-c-brand-1);
}

.wl-empty {
    padding: 2rem;
    text-align: center;
    color: var(--vp-c-text-2);
    border: 1px dashed var(--vp-c-border);
    border-radius: 8px;
}

@media (max-width: 640px) {
    .wl-hbar-row {
        grid-template-columns: 120px 1fr 90px;
    }
    .wl-grouped-row {
        grid-template-columns: 1fr;
    }
}
</style>
