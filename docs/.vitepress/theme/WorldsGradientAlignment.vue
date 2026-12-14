<script setup lang="ts">
import { computed, ref } from "vue";
import rawData from "../../benchmarks/gradient_alignment.json";
import { MODEL_META } from "./worldsMeta";

type TaskId = "all" | "pendulum" | "mountain_car" | "reacher";
type DecoderId = "linear_spatial" | "nonlinear_tanh";
type ConditionId = "overall" | "id" | "ood_site";

interface MetricBlock {
    grad_cosine: number;
    sign_agreement: number;
    first_order_transfer: number;
}

interface ModelRow {
    id: string;
    label: string;
    family: string;
    color: string;
    forward_nll: number;
    grad_cosine: number;
    sign_agreement: number;
    first_order_transfer: number;
}

const TASKS: { id: TaskId; label: string; desc: string }[] = [
    {
        id: "all",
        label: "All 3 Tasks (Mean)",
        desc: "Mean across Pendulum-v1, MountainCarContinuous-v0, and Reacher-2D (4 diverse environment states × 6 stimulation probes per task).",
    },
    {
        id: "pendulum",
        label: "Pendulum-v1 (1-D)",
        desc: "Dense quadratic torque control averaged over 4 tilt/velocity states; immediate 1-D spatial push-pull sensitivity.",
    },
    {
        id: "mountain_car",
        label: "MountainCar-v0 (1-D)",
        desc: "Underactuated nonlinear hill potential averaged over 4 position/velocity states; state-dependent momentum pumping.",
    },
    {
        id: "reacher",
        label: "Reacher-2D (2-D)",
        desc: "Coupled 2-DOF planar arm averaged over 4 quadrant targets; requires simultaneous x and y spatial Jacobian accuracy.",
    },
];

const DECODERS: { id: DecoderId; label: string; desc: string }[] = [
    {
        id: "linear_spatial",
        label: "Linear Spatial Decoder",
        desc: "Linear spatial push-pull readout (right−left for 1-D; right−left & top−bottom for 2-D).",
    },
    {
        id: "nonlinear_tanh",
        label: "Nonlinear Tanh Decoder",
        desc: "Saturating tanh push-pull readout testing gradient sensitivity under decoder compression.",
    },
];

const CONDITIONS: { id: ConditionId; label: string }[] = [
    { id: "overall", label: "Overall (ID + OOD)" },
    { id: "id", label: "In-Distribution (Sites 0–2)" },
    { id: "ood_site", label: "Unseen Site (Spatial OOD)" },
];

const selectedTask = ref<TaskId>("all");
const selectedDecoder = ref<DecoderId>("linear_spatial");
const selectedCondition = ref<ConditionId>("overall");

const taskKeys = computed<string[]>(() => {
    const list = (rawData as any).tasks as string[] | undefined;
    return list && list.length ? list : ["pendulum", "mountain_car", "reacher"];
});

function readBlock(modelEntry: any, taskId: TaskId): MetricBlock {
    const dec = selectedDecoder.value;
    const cond = selectedCondition.value;
    const taskMap = modelEntry?.tasks;
    if (!taskMap) {
        // Fallback for legacy single-task payloads
        return (
            modelEntry?.decoders?.[dec]?.[cond] ?? {
                grad_cosine: 0,
                sign_agreement: 0.5,
                first_order_transfer: 0,
            }
        );
    }
    const keys = taskId === "all" ? taskKeys.value : [taskId];
    const blocks: MetricBlock[] = keys
        .map((tk) => taskMap?.[tk]?.[dec]?.[cond])
        .filter((b): b is MetricBlock => Boolean(b));
    if (!blocks.length) {
        return { grad_cosine: 0, sign_agreement: 0.5, first_order_transfer: 0 };
    }
    const avg = (fn: (b: MetricBlock) => number) =>
        blocks.reduce((s, b) => s + fn(b), 0) / blocks.length;
    return {
        grad_cosine: avg((b) => Number(b.grad_cosine ?? 0)),
        sign_agreement: avg((b) => Number(b.sign_agreement ?? 0.5)),
        first_order_transfer: avg((b) => Number(b.first_order_transfer ?? 0)),
    };
}

const rows = computed<ModelRow[]>(() => {
    const models = (rawData as any).models as Record<string, any>;
    const orderedIds = [
        ...Object.keys(MODEL_META).filter((k) => k in models),
        ...Object.keys(models).filter((k) => !(k in MODEL_META)),
    ];
    return orderedIds
        .map((id) => {
            const m = models[id];
            const block = readBlock(m, selectedTask.value);
            return {
                id,
                label: MODEL_META[id]?.label ?? id,
                family: MODEL_META[id]?.family ?? "Custom",
                color: MODEL_META[id]?.color ?? "#6366f1",
                forward_nll: Number(m?.forward_nll ?? 0),
                grad_cosine: block.grad_cosine,
                sign_agreement: block.sign_agreement,
                first_order_transfer: block.first_order_transfer,
            };
        })
        .sort((a, b) => b.grad_cosine - a.grad_cosine);
});

const activeTask = computed(
    () => TASKS.find((t) => t.id === selectedTask.value) ?? TASKS[0]
);

const activeDecoder = computed(
    () => DECODERS.find((d) => d.id === selectedDecoder.value) ?? DECODERS[0]
);

const svgW = 420;
const svgH = 250;
const pad = { l: 48, r: 24, t: 22, b: 36 };

const nllBounds = computed(() => {
    const vals = rows.value.map((r) => r.forward_nll).filter((v) => Number.isFinite(v));
    if (!vals.length) return { min: 0, max: 1 };
    const lo = Math.min(...vals);
    const hi = Math.max(...vals);
    const span = Math.max(0.05, hi - lo);
    return { min: Math.max(0, lo - span * 0.12), max: hi + span * 0.15 };
});

function xPos(nll: number): number {
    const { min, max } = nllBounds.value;
    const t = (nll - min) / Math.max(1e-6, max - min);
    return pad.l + t * (svgW - pad.l - pad.r);
}

function yPos(cos: number): number {
    const clamped = Math.max(-1, Math.min(1, cos));
    const t = (clamped + 1) / 2;
    return svgH - pad.b - t * (svgH - pad.t - pad.b);
}

function barPct(val: number): { left: string; width: string } {
    const clamped = Math.max(-1, Math.min(1, val));
    if (clamped >= 0) {
        return { left: "50%", width: `${clamped * 50}%` };
    }
    return { left: `${50 + clamped * 50}%`, width: `${-clamped * 50}%` };
}

function fmtSigned(v: number): string {
    return `${v >= 0 ? "+" : ""}${v.toFixed(3)}`;
}
</script>

<template>
    <div class="wga-shell">
        <div class="wga-header">
            <div>
                <div class="wga-kicker">
                    Differentiable Simulator Probe · {{ (rawData as any).backend }} · 3 RL Tasks × 4 Env States × 6 Probes
                </div>
                <div class="wga-title">Surrogate Gradient Alignment &amp; First-Order Transfer</div>
            </div>
        </div>

        <div class="wga-filter-rows">
            <div class="wga-filter-group">
                <span class="wga-filter-label">Task</span>
                <div class="wga-pills">
                    <button
                        v-for="t in TASKS"
                        :key="t.id"
                        type="button"
                        class="wga-pill"
                        :class="{ active: selectedTask === t.id }"
                        @click="selectedTask = t.id"
                    >
                        {{ t.label }}
                    </button>
                </div>
            </div>
            <div class="wga-filter-group">
                <span class="wga-filter-label">Decoder</span>
                <div class="wga-pills">
                    <button
                        v-for="d in DECODERS"
                        :key="d.id"
                        type="button"
                        class="wga-pill"
                        :class="{ active: selectedDecoder === d.id }"
                        @click="selectedDecoder = d.id"
                    >
                        {{ d.label }}
                    </button>
                </div>
            </div>
            <div class="wga-filter-group">
                <span class="wga-filter-label">Probes</span>
                <div class="wga-pills">
                    <button
                        v-for="c in CONDITIONS"
                        :key="c.id"
                        type="button"
                        class="wga-pill"
                        :class="{ active: selectedCondition === c.id }"
                        @click="selectedCondition = c.id"
                    >
                        {{ c.label }}
                    </button>
                </div>
            </div>
        </div>

        <div class="wga-note">
            <strong>{{ activeTask.label }}:</strong> {{ activeTask.desc }}
            <strong>{{ activeDecoder.label }}:</strong> {{ activeDecoder.desc }}
        </div>

        <div class="wga-grid">
            <!-- Left: Forward NLL vs Gradient Cosine Scatter -->
            <div class="wga-panel">
                <div class="wga-panel-title">Forward NLL (↓) vs. Gradient Cosine Similarity (↑)</div>
                <svg :viewBox="`0 0 ${svgW} ${svgH}`" class="wga-svg">
                    <line
                        v-for="yv in [-1, -0.5, 0, 0.5, 1]"
                        :key="yv"
                        :x1="pad.l"
                        :x2="svgW - pad.r"
                        :y1="yPos(yv)"
                        :y2="yPos(yv)"
                        :stroke="yv === 0 ? 'var(--vp-c-text-3)' : 'var(--vp-c-divider)'"
                        :stroke-dasharray="yv === 0 ? '4 3' : undefined"
                        :stroke-width="yv === 0 ? 1.2 : 0.8"
                    />
                    <text
                        v-for="yv in [-1, 0, 1]"
                        :key="'t' + yv"
                        :x="pad.l - 8"
                        :y="yPos(yv) + 3.5"
                        text-anchor="end"
                        class="wga-axis-txt"
                    >
                        {{ yv > 0 ? "+1.0" : yv.toFixed(1) }}
                    </text>

                    <line :x1="pad.l" :x2="pad.l" :y1="pad.t" :y2="svgH - pad.b" stroke="var(--vp-c-divider)" />
                    <line :x1="pad.l" :x2="svgW - pad.r" :y1="svgH - pad.b" :y2="svgH - pad.b" stroke="var(--vp-c-divider)" />

                    <text :x="pad.l" :y="svgH - 18" text-anchor="start" class="wga-axis-txt">
                        {{ nllBounds.min.toFixed(2) }}
                    </text>
                    <text :x="(pad.l + svgW - pad.r) / 2" :y="svgH - 6" text-anchor="middle" class="wga-axis-title">
                        Forward NLL (↓ better)
                    </text>
                    <text :x="svgW - pad.r" :y="svgH - 18" text-anchor="end" class="wga-axis-txt">
                        {{ nllBounds.max.toFixed(2) }}
                    </text>

                    <g v-for="(r, i) in rows" :key="r.id">
                        <circle
                            :cx="xPos(r.forward_nll)"
                            :cy="yPos(r.grad_cosine)"
                            r="6"
                            :fill="r.color"
                            stroke="var(--vp-c-bg)"
                            stroke-width="1.5"
                        />
                        <text
                            :x="xPos(r.forward_nll) + (xPos(r.forward_nll) > svgW - 110 ? -9 : 9)"
                            :y="yPos(r.grad_cosine) + (i % 2 === 0 ? -6 : 12)"
                            :text-anchor="xPos(r.forward_nll) > svgW - 110 ? 'end' : 'start'"
                            class="wga-dot-label"
                            :fill="r.color"
                        >
                            {{ r.label }}
                        </text>
                    </g>
                </svg>
            </div>

            <!-- Right: Signed First-Order Transfer Bars -->
            <div class="wga-panel">
                <div class="wga-panel-title">First-Order Transfer on True Simulator (↑, +1.0 = Oracle)</div>
                <div class="wga-bars">
                    <div v-for="r in rows" :key="r.id" class="wga-bar-row">
                        <div class="wga-bar-label">
                            <span class="wga-dot" :style="{ backgroundColor: r.color }" />
                            <span>{{ r.label }}</span>
                        </div>
                        <div class="wga-bar-track">
                            <span class="wga-zero-line" />
                            <span
                                class="wga-bar-fill"
                                :style="{
                                    ...barPct(r.first_order_transfer),
                                    backgroundColor: r.first_order_transfer >= 0 ? r.color : '#e11d48',
                                }"
                            />
                        </div>
                        <div class="wga-bar-val">{{ fmtSigned(r.first_order_transfer) }}</div>
                    </div>
                </div>
                <div class="wga-bar-axis">
                    <span>-1.0 (worse)</span>
                    <span>0.0 (null)</span>
                    <span>+1.0 (oracle)</span>
                </div>
            </div>
        </div>

        <div class="wga-table-wrap">
            <table class="wga-table">
                <thead>
                    <tr>
                        <th>Model</th>
                        <th>Family</th>
                        <th class="num">Forward NLL (↓)</th>
                        <th class="num">Grad Cosine (↑)</th>
                        <th class="num">Sign Agreement (↑)</th>
                        <th class="num">1st-Order Transfer (↑)</th>
                    </tr>
                </thead>
                <tbody>
                    <tr v-for="r in rows" :key="r.id">
                        <td>
                            <span class="wga-dot" :style="{ backgroundColor: r.color }" />
                            <strong>{{ r.label }}</strong>
                        </td>
                        <td class="muted">{{ r.family }}</td>
                        <td class="num">{{ r.forward_nll.toFixed(4) }}</td>
                        <td class="num">{{ fmtSigned(r.grad_cosine) }}</td>
                        <td class="num">{{ (r.sign_agreement * 100).toFixed(1) }}%</td>
                        <td class="num">{{ fmtSigned(r.first_order_transfer) }}</td>
                    </tr>
                </tbody>
            </table>
        </div>
    </div>
</template>

<style scoped>
.wga-shell {
    border: 1px solid var(--vp-c-divider);
    border-radius: 12px;
    background: var(--vp-c-bg-soft);
    padding: 14px 16px;
    margin: 18px 0 24px;
    display: flex;
    flex-direction: column;
    gap: 12px;
}

.wga-header {
    display: flex;
    flex-wrap: wrap;
    align-items: flex-end;
    justify-content: space-between;
    gap: 10px;
}

.wga-kicker {
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    color: var(--vp-c-brand-1);
}

.wga-title {
    font-size: 16px;
    font-weight: 700;
    color: var(--vp-c-text-1);
}

.wga-filter-rows {
    display: flex;
    flex-direction: column;
    gap: 7px;
}

.wga-filter-group {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 8px;
}

.wga-filter-label {
    width: 56px;
    font-size: 11px;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: var(--vp-c-text-3);
}

.wga-pills {
    display: flex;
    flex-wrap: wrap;
    gap: 5px;
}

.wga-pill {
    padding: 4px 10px;
    border-radius: 999px;
    border: 1px solid var(--vp-c-divider);
    background: var(--vp-c-bg);
    color: var(--vp-c-text-2);
    font-size: 12px;
    font-weight: 600;
    cursor: pointer;
}

.wga-pill.active {
    background: var(--vp-c-brand-1);
    border-color: var(--vp-c-brand-1);
    color: #fff;
}

.wga-note {
    font-size: 12.5px;
    line-height: 1.5;
    color: var(--vp-c-text-2);
    background: var(--vp-c-bg);
    border: 1px solid var(--vp-c-divider);
    border-radius: 8px;
    padding: 8px 11px;
}

.wga-note strong {
    color: var(--vp-c-text-1);
}

.wga-grid {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 12px;
}

.wga-panel {
    background: var(--vp-c-bg);
    border: 1px solid var(--vp-c-divider);
    border-radius: 10px;
    padding: 12px;
    display: flex;
    flex-direction: column;
    gap: 8px;
}

.wga-panel-title {
    font-size: 13px;
    font-weight: 700;
    color: var(--vp-c-text-1);
}

.wga-svg {
    width: 100%;
    height: auto;
    display: block;
}

.wga-axis-txt {
    font-size: 10px;
    fill: var(--vp-c-text-3);
}

.wga-axis-title {
    font-size: 10.5px;
    font-weight: 600;
    fill: var(--vp-c-text-2);
}

.wga-dot-label {
    font-size: 10px;
    font-weight: 700;
}

.wga-bars {
    display: flex;
    flex-direction: column;
    gap: 9px;
    margin-top: 6px;
}

.wga-bar-row {
    display: grid;
    grid-template-columns: 145px 1fr 56px;
    align-items: center;
    gap: 8px;
    font-size: 12px;
}

.wga-bar-label {
    display: flex;
    align-items: center;
    gap: 6px;
    color: var(--vp-c-text-1);
    font-weight: 600;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
}

.wga-bar-track {
    position: relative;
    height: 12px;
    background: var(--vp-c-bg-soft);
    border: 1px solid var(--vp-c-divider);
    border-radius: 4px;
    overflow: hidden;
}

.wga-zero-line {
    position: absolute;
    left: 50%;
    top: 0;
    bottom: 0;
    width: 1.5px;
    background: var(--vp-c-text-3);
}

.wga-bar-fill {
    position: absolute;
    top: 1px;
    bottom: 1px;
    border-radius: 2px;
}

.wga-bar-val {
    text-align: right;
    font-variant-numeric: tabular-nums;
    font-weight: 700;
    color: var(--vp-c-text-1);
}

.wga-bar-axis {
    display: flex;
    justify-content: space-between;
    font-size: 10.5px;
    color: var(--vp-c-text-3);
    padding: 0 56px 0 153px;
}

.wga-dot {
    display: inline-block;
    width: 8px;
    height: 8px;
    border-radius: 50%;
    flex-shrink: 0;
}

.wga-table-wrap {
    overflow-x: auto;
}

.wga-table {
    width: 100%;
    border-collapse: collapse;
    font-size: 12.5px;
    margin: 0;
}

.wga-table th,
.wga-table td {
    padding: 7px 10px;
    border-bottom: 1px solid var(--vp-c-divider);
    text-align: left;
}

.wga-table th.num,
.wga-table td.num {
    text-align: right;
    font-variant-numeric: tabular-nums;
}

.wga-table td.muted {
    color: var(--vp-c-text-3);
}

@media (max-width: 820px) {
    .wga-grid {
        grid-template-columns: 1fr;
    }
}
</style>
