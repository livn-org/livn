<script setup lang="ts">
import { computed, nextTick, onMounted, onUnmounted, ref, watch } from "vue";
import preview from "../../benchmarks/worlds_preview.json";
import { CIRCUITS, REGIME_META } from "./worldsMeta";

type CircuitId = "E" | "EI" | "E3I" | "CA1";

interface SiteInfo {
    id: number;
    x: number;
    y: number;
    z: number;
    role: string;
}

interface CircuitPreview {
    num_neurons: number;
    populations: string[];
    pop_counts: Record<string, number>;
    bbox: number[][];
    neurons: number[][];
    sites: SiteInfo[];
}

interface RasterPreview {
    world: string;
    mfr: number;
    rate_hz: number[];
    spikes: number[][];
}

const circuitsData = preview.circuits as Record<CircuitId, CircuitPreview>;
const rastersData = preview.rasters as Record<string, RasterPreview>;
const pulses = preview.pulses as { t: number; w: number; site: number }[];
const allRegimes = ["bursty", "regular", "irregular", "theta"];
const siteColors = ["#2563eb", "#0d9488", "#d97706", "#e11d48"];

const selectedCircuit = ref<CircuitId>("E3I");
const selectedRegime = ref<string>("bursty");
const view3D = ref<boolean>(true);
const showGrid = ref<boolean>(true);
const inspected = ref<{
    pop: string;
    x: string;
    y: string;
    z: string;
    site: number;
    siteRole: string;
    dist: string;
} | null>(null);

const spatialCanvas = ref<HTMLCanvasElement | null>(null);
const rasterCanvas = ref<HTMLCanvasElement | null>(null);

// 3D camera angles (radians)
const yaw = ref<number>(-0.55);
const pitch = ref<number>(0.68);
let dragging = false;
let lastX = 0;
let lastY = 0;
let projectedPoints: { sx: number; sy: number; idx: number }[] = [];

const circuitMeta = computed(
    () => CIRCUITS.find((c) => c.id === selectedCircuit.value) ?? CIRCUITS[2]
);

const availableRegimes = computed(() => new Set(circuitMeta.value.regimes));

const regimeMeta = computed(
    () => REGIME_META[selectedRegime.value] ?? REGIME_META.bursty
);

const currentCircuitData = computed(() => circuitsData[selectedCircuit.value]);

const currentRaster = computed(() => {
    const key = `${selectedCircuit.value}:${selectedRegime.value}`;
    return rastersData[key] ?? Object.values(rastersData)[0];
});

const popSummary = computed(() => {
    const counts = currentCircuitData.value.pop_counts;
    const total = currentCircuitData.value.num_neurons || 1;
    return Object.entries(counts)
        .filter(([, n]) => n > 0)
        .map(([pop, n]) => `${pop} ${Math.round((100 * n) / total)}%`)
        .join(" · ");
});

function selectCircuit(id: CircuitId) {
    selectedCircuit.value = id;
    inspected.value = null;
    const meta = CIRCUITS.find((c) => c.id === id);
    if (meta && !meta.regimes.includes(selectedRegime.value)) {
        selectedRegime.value = meta.regimes[0];
    }
}

function selectRegime(reg: string) {
    if (!availableRegimes.value.has(reg)) return;
    selectedRegime.value = reg;
}

function isDarkMode(): boolean {
    if (typeof document === "undefined") return false;
    return document.documentElement.classList.contains("dark");
}

function projectPoint(
    x: number,
    y: number,
    z: number,
    cx: number,
    cy: number,
    cz: number,
    scale: number,
    w: number,
    h: number
): { sx: number; sy: number; depth: number } {
    const nx = (x - cx) * scale;
    const ny = (y - cy) * scale;
    const nz = (z - cz) * scale;

    if (!view3D.value) {
        return {
            sx: w * 0.5 + nx * 0.86,
            sy: h * 0.5 - ny * 0.86,
            depth: nz,
        };
    }

    const cyaw = Math.cos(yaw.value);
    const syaw = Math.sin(yaw.value);
    const cp = Math.cos(pitch.value);
    const sp = Math.sin(pitch.value);

    // Rotate around Z (yaw), then tilt by pitch
    const rx = nx * cyaw - ny * syaw;
    const ry = nx * syaw + ny * cyaw;
    const rz = nz;

    const ty = ry * cp - rz * sp;
    const tz = ry * sp + rz * cp;

    const persp = 1 / (1 + tz * 0.0014);
    return {
        sx: w * 0.5 + rx * persp,
        sy: h * 0.52 - ty * persp,
        depth: tz,
    };
}

function drawSpatial() {
    const canvas = spatialCanvas.value;
    if (!canvas) return;
    const dpr = window.devicePixelRatio || 1;
    const rect = canvas.getBoundingClientRect();
    const w = Math.max(260, Math.round(rect.width));
    const h = 300;
    canvas.width = w * dpr;
    canvas.height = h * dpr;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    const dark = isDarkMode();
    ctx.fillStyle = dark ? "#14161c" : "#f8fafc";
    ctx.fillRect(0, 0, w, h);

    const data = currentCircuitData.value;
    const [bMin, bMax] = data.bbox;
    const cx = (bMin[0] + bMax[0]) * 0.5;
    const cy = (bMin[1] + bMax[1]) * 0.5;
    const cz = (bMin[2] + bMax[2]) * 0.5;
    const spanX = Math.max(1, bMax[0] - bMin[0]);
    const spanY = Math.max(1, bMax[1] - bMin[1]);
    const spanZ = Math.max(1, bMax[2] - bMin[2]);
    const maxSpan = Math.max(spanX, spanY, spanZ);
    // Gently expand very thin transverse axes (e.g. CA1 100 µm × 4000 µm ribbon) so 2×2 sites stay legible
    const sxMul = spanX < maxSpan * 0.25 ? (maxSpan * 0.35) / spanX : 1;
    const szMul = spanZ < maxSpan * 0.1 ? (maxSpan * 0.12) / spanZ : 1;
    const scale = (Math.min(w, h) * 0.72) / maxSpan;

    const proj = (x: number, y: number, z: number) =>
        projectPoint(
            cx + (x - cx) * sxMul,
            y,
            cz + (z - cz) * szMul,
            cx,
            cy,
            cz,
            scale,
            w,
            h
        );

    // Draw 4x4 spatial readout grid on z = cz plane
    if (showGrid.value) {
        ctx.strokeStyle = dark ? "rgba(148, 163, 184, 0.16)" : "rgba(100, 116, 139, 0.22)";
        ctx.lineWidth = 1;
        for (let i = 0; i <= 4; i++) {
            const gx = bMin[0] + (spanX * i) / 4;
            const gy = bMin[1] + (spanY * i) / 4;
            const p0 = proj(gx, bMin[1], cz);
            const p1 = proj(gx, bMax[1], cz);
            ctx.beginPath();
            ctx.moveTo(p0.sx, p0.sy);
            ctx.lineTo(p1.sx, p1.sy);
            ctx.stroke();

            const q0 = proj(bMin[0], gy, cz);
            const q1 = proj(bMax[0], gy, cz);
            ctx.beginPath();
            ctx.moveTo(q0.sx, q0.sy);
            ctx.lineTo(q1.sx, q1.sy);
            ctx.stroke();
        }
    }

    // Project and depth-sort neurons
    const pops = data.populations;
    const colors = circuitMeta.value.popColors;
    const items = data.neurons.map((n, idx) => {
        const p = proj(n[0], n[1], n[2]);
        return { ...p, pop: pops[n[3]] ?? "EXC", idx };
    });
    items.sort((a, b) => b.depth - a.depth);
    projectedPoints = items.map((it) => ({ sx: it.sx, sy: it.sy, idx: it.idx }));

    for (const it of items) {
        ctx.fillStyle = colors[it.pop] ?? "#38bdf8";
        ctx.globalAlpha = 0.82;
        ctx.beginPath();
        ctx.arc(it.sx, it.sy, view3D.value ? 2.6 : 2.9, 0, Math.PI * 2);
        ctx.fill();
    }
    ctx.globalAlpha = 1;

    // Draw 4 stimulation sites (0, 1, 2 train; 3 held-out OOD)
    for (const s of data.sites) {
        const p = proj(s.x, s.y, s.z);
        const col = siteColors[s.id] ?? "#2563eb";
        const isOod = s.role === "ood";

        // Influence halo
        ctx.save();
        ctx.beginPath();
        ctx.arc(p.sx, p.sy, isOod ? 18 : 15, 0, Math.PI * 2);
        ctx.fillStyle = isOod ? "rgba(225, 29, 72, 0.14)" : "rgba(37, 99, 235, 0.10)";
        ctx.fill();
        ctx.strokeStyle = col;
        ctx.lineWidth = 1.6;
        if (isOod) ctx.setLineDash([4, 3]);
        ctx.stroke();
        ctx.restore();

        // Site marker
        ctx.beginPath();
        ctx.arc(p.sx, p.sy, 6.5, 0, Math.PI * 2);
        ctx.fillStyle = col;
        ctx.fill();
        ctx.strokeStyle = dark ? "#0f172a" : "#ffffff";
        ctx.lineWidth = 1.5;
        ctx.stroke();

        ctx.fillStyle = "#ffffff";
        ctx.font = "bold 9px system-ui, sans-serif";
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.fillText(String(s.id), p.sx, p.sy + 0.5);

        if (isOod) {
            ctx.fillStyle = col;
            ctx.font = "700 10px system-ui, sans-serif";
            ctx.textAlign = "left";
            ctx.fillText("OOD site", p.sx + 10, p.sy - 10);
        }
    }
}

function drawRaster() {
    const canvas = rasterCanvas.value;
    if (!canvas) return;
    const dpr = window.devicePixelRatio || 1;
    const rect = canvas.getBoundingClientRect();
    const w = Math.max(260, Math.round(rect.width));
    const h = 300;
    canvas.width = w * dpr;
    canvas.height = h * dpr;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    const dark = isDarkMode();
    ctx.fillStyle = dark ? "#14161c" : "#f8fafc";
    ctx.fillRect(0, 0, w, h);

    const raster = currentRaster.value;
    const padL = 36;
    const padR = 12;
    const padT = 18;
    const rasterH = 182;
    const rateTop = padT + rasterH + 18;
    const rateH = 62;
    const plotW = w - padL - padR;
    const winDur = preview.window_duration;

    // Translucent stimulation pulse bands across both raster and rate panel
    for (const p of pulses) {
        const x = padL + (p.t / winDur) * plotW;
        const pw = Math.max(2.5, (p.w / winDur) * plotW);
        const col = siteColors[p.site] ?? "#2563eb";
        ctx.fillStyle = col + "22";
        ctx.fillRect(x, padT, pw, rasterH + 18 + rateH);
        ctx.fillStyle = col;
        ctx.fillRect(x, padT - 6, pw, 4);
    }

    // Panel borders
    ctx.strokeStyle = dark ? "rgba(148,163,184,0.2)" : "rgba(100,116,139,0.22)";
    ctx.lineWidth = 1;
    ctx.strokeRect(padL, padT, plotW, rasterH);
    ctx.strokeRect(padL, rateTop, plotW, rateH);

    // Spikes
    const nRows = preview.n_raster_rows;
    const regCol = regimeMeta.value.color;
    ctx.fillStyle = dark ? "#e2e8f0" : "#1e293b";
    for (const [row, t] of raster.spikes) {
        const x = padL + (t / winDur) * plotW;
        const y = padT + ((row + 0.5) / nRows) * rasterH;
        ctx.fillRect(x, y - 0.9, 1.8, 1.8);
    }

    // Population rate curve
    const rates = raster.rate_hz;
    const maxRate = Math.max(1.0, ...rates) * 1.12;
    ctx.beginPath();
    for (let i = 0; i < rates.length; i++) {
        const x = padL + (i / Math.max(1, rates.length - 1)) * plotW;
        const y = rateTop + rateH - (rates[i] / maxRate) * (rateH - 4);
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
    }
    ctx.strokeStyle = regCol;
    ctx.lineWidth = 1.8;
    ctx.stroke();

    // Fill under curve
    ctx.lineTo(padL + plotW, rateTop + rateH);
    ctx.lineTo(padL, rateTop + rateH);
    ctx.closePath();
    ctx.fillStyle = regCol + "26";
    ctx.fill();

    // Axis labels
    ctx.fillStyle = dark ? "#94a3b8" : "#64748b";
    ctx.font = "10px system-ui, sans-serif";
    ctx.textAlign = "right";
    ctx.fillText("Cells", padL - 6, padT + rasterH / 2);
    ctx.fillText(`${maxRate.toFixed(0)} Hz`, padL - 6, rateTop + 10);
    ctx.fillText("0", padL - 6, rateTop + rateH);

    ctx.textAlign = "center";
    for (let s = 0; s <= 3; s++) {
        const x = padL + (s / 3) * plotW;
        ctx.fillText(`${s} s`, x, rateTop + rateH + 13);
    }
}

function redrawAll() {
    drawSpatial();
    drawRaster();
}

function onPointerDown(e: PointerEvent) {
    if (!view3D.value) return;
    dragging = true;
    lastX = e.clientX;
    lastY = e.clientY;
    (e.target as HTMLElement)?.setPointerCapture?.(e.pointerId);
}

function onPointerMove(e: PointerEvent) {
    if (!dragging) return;
    const dx = e.clientX - lastX;
    const dy = e.clientY - lastY;
    lastX = e.clientX;
    lastY = e.clientY;
    yaw.value += dx * 0.008;
    pitch.value = Math.max(-1.4, Math.min(1.4, pitch.value + dy * 0.008));
    drawSpatial();
}

function onPointerUp(e: PointerEvent) {
    dragging = false;
    (e.target as HTMLElement)?.releasePointerCapture?.(e.pointerId);
}

function onSpatialClick(e: MouseEvent) {
    const canvas = spatialCanvas.value;
    if (!canvas) return;
    const rect = canvas.getBoundingClientRect();
    const mx = e.clientX - rect.left;
    const my = e.clientY - rect.top;
    let bestIdx = -1;
    let bestD2 = 12 * 12;
    for (const p of projectedPoints) {
        const d2 = (p.sx - mx) ** 2 + (p.sy - my) ** 2;
        if (d2 < bestD2) {
            bestD2 = d2;
            bestIdx = p.idx;
        }
    }
    if (bestIdx < 0) {
        inspected.value = null;
        return;
    }
    const data = currentCircuitData.value;
    const n = data.neurons[bestIdx];
    const pop = data.populations[n[3]] ?? "EXC";
    let nearest = data.sites[0];
    let minD = Infinity;
    for (const s of data.sites) {
        const d = Math.hypot(n[0] - s.x, n[1] - s.y, n[2] - s.z);
        if (d < minD) {
            minD = d;
            nearest = s;
        }
    }
    inspected.value = {
        pop,
        x: n[0].toFixed(0),
        y: n[1].toFixed(0),
        z: n[2].toFixed(0),
        site: nearest.id,
        siteRole: nearest.role === "ood" ? "OOD" : "train",
        dist: minD.toFixed(0),
    };
}

let resizeObserver: ResizeObserver | null = null;
let themeObserver: MutationObserver | null = null;

onMounted(() => {
    nextTick(redrawAll);
    if (typeof ResizeObserver !== "undefined" && spatialCanvas.value) {
        resizeObserver = new ResizeObserver(() => redrawAll());
        resizeObserver.observe(spatialCanvas.value);
    }
    if (typeof MutationObserver !== "undefined") {
        themeObserver = new MutationObserver(() => redrawAll());
        themeObserver.observe(document.documentElement, {
            attributes: true,
            attributeFilter: ["class"],
        });
    }
});

onUnmounted(() => {
    resizeObserver?.disconnect();
    themeObserver?.disconnect();
});

watch([selectedCircuit, selectedRegime, view3D, showGrid], () => {
    nextTick(redrawAll);
});
</script>

<template>
    <div class="we-shell">
        <div class="we-controls">
            <div class="we-control-group">
                <span class="we-label">Circuit</span>
                <div class="we-pills">
                    <button
                        v-for="c in CIRCUITS"
                        :key="c.id"
                        type="button"
                        class="we-pill"
                        :class="{ active: selectedCircuit === c.id }"
                        @click="selectCircuit(c.id)"
                    >
                        <strong>{{ c.label }}</strong>
                        <span class="we-pill-count">{{ c.worlds }}</span>
                    </button>
                </div>
            </div>

            <div class="we-control-group">
                <span class="we-label">Regime</span>
                <div class="we-pills">
                    <button
                        v-for="r in allRegimes"
                        :key="r"
                        type="button"
                        class="we-pill"
                        :class="{
                            active: selectedRegime === r,
                            disabled: !availableRegimes.has(r),
                        }"
                        :disabled="!availableRegimes.has(r)"
                        :title="availableRegimes.has(r) ? REGIME_META[r].label : `No ${r} worlds for ${selectedCircuit}`"
                        @click="selectRegime(r)"
                    >
                        <span
                            class="we-dot"
                            :style="{ backgroundColor: REGIME_META[r].color }"
                        />
                        {{ REGIME_META[r].label }}
                    </button>
                </div>
            </div>
        </div>

        <div class="we-meta-strip">
            <div class="we-chip">
                <span class="we-chip-k">Cells</span>
                <span class="we-chip-v">{{ circuitMeta.cells.toLocaleString() }}</span>
            </div>
            <div class="we-chip">
                <span class="we-chip-k">Populations</span>
                <span class="we-chip-v">{{ popSummary }}</span>
            </div>
            <div class="we-chip">
                <span class="we-chip-k">Mean Rate</span>
                <span class="we-chip-v">{{ currentRaster.mfr }} Hz</span>
            </div>
            <div class="we-chip">
                <span class="we-chip-k">Worlds</span>
                <span class="we-chip-v">{{ circuitMeta.worlds }} / 25</span>
            </div>
            <div class="we-chip we-chip-wide">
                <span class="we-chip-k">Actuation</span>
                <span class="we-chip-v">{{ circuitMeta.actuations.join(" · ") }}</span>
            </div>
        </div>

        <div class="we-grid">
            <!-- Left: Spatial System Viewer -->
            <div class="we-panel">
                <div class="we-panel-head">
                    <div>
                        <div class="we-panel-title">Spatial Layout &amp; Stimulation Sites</div>
                        <div class="we-panel-sub">
                            {{ view3D ? "Drag to orbit 3D · click a neuron to inspect" : "Top-down projection · click a neuron to inspect" }}
                        </div>
                    </div>
                    <div class="we-toggles">
                        <button
                            type="button"
                            class="we-mini-btn"
                            :class="{ active: view3D }"
                            @click="view3D = !view3D"
                        >
                            {{ view3D ? "3D" : "2D" }}
                        </button>
                        <button
                            type="button"
                            class="we-mini-btn"
                            :class="{ active: showGrid }"
                            @click="showGrid = !showGrid"
                        >
                            4×4 Grid
                        </button>
                    </div>
                </div>

                <div class="we-canvas-wrap">
                    <canvas
                        ref="spatialCanvas"
                        class="we-canvas"
                        :class="{ grabbable: view3D }"
                        @pointerdown="onPointerDown"
                        @pointermove="onPointerMove"
                        @pointerup="onPointerUp"
                        @click="onSpatialClick"
                    />
                    <div v-if="inspected" class="we-inspect-pill">
                        <strong>{{ inspected.pop }}</strong>
                        ({{ inspected.x }}, {{ inspected.y }}, {{ inspected.z }} µm) · nearest site
                        <strong>#{{ inspected.site }}</strong> ({{ inspected.siteRole }}, {{ inspected.dist }} µm)
                    </div>
                </div>

                <div class="we-legend">
                    <span
                        v-for="pop in currentCircuitData.populations.filter((p) => (currentCircuitData.pop_counts[p] ?? 0) > 0)"
                        :key="pop"
                        class="we-leg-item"
                    >
                        <span class="we-dot" :style="{ backgroundColor: circuitMeta.popColors[pop] }" />
                        {{ pop }}
                    </span>
                    <span class="we-leg-item">
                        <span class="we-dot" style="background-color: #2563eb" />
                        Train sites (0–2)
                    </span>
                    <span class="we-leg-item">
                        <span class="we-dot" style="background-color: #e11d48" />
                        Held-out site (3)
                    </span>
                    <span v-if="selectedCircuit === 'CA1'" class="we-leg-note">
                        Placed PYR somas shown (transverse axis expanded for clarity); 886 interneurons are active in the raster.
                    </span>
                </div>
            </div>

            <!-- Right: Spike Raster & Population Rate -->
            <div class="we-panel">
                <div class="we-panel-head">
                    <div>
                        <div class="we-panel-title">
                            {{ selectedCircuit }} · {{ regimeMeta.label }} Activity (3 s excerpt)
                        </div>
                        <div class="we-panel-sub">
                            Real spikes from <code>{{ currentRaster.world }}</code> · vertical bars mark probe pulses
                        </div>
                    </div>
                </div>

                <div class="we-canvas-wrap">
                    <canvas ref="rasterCanvas" class="we-canvas" />
                </div>

                <div class="we-regime-note">
                    <strong>{{ circuitMeta.subtitle }}:</strong> {{ circuitMeta.description }}
                    <br />
                    <strong>{{ regimeMeta.label }} regime:</strong> {{ regimeMeta.description }}
                </div>
            </div>
        </div>
    </div>
</template>

<style scoped>
.we-shell {
    border: 1px solid var(--vp-c-divider);
    border-radius: 12px;
    background: var(--vp-c-bg-soft);
    padding: 14px 16px;
    margin: 18px 0 24px;
    display: flex;
    flex-direction: column;
    gap: 12px;
}

.we-controls {
    display: flex;
    flex-wrap: wrap;
    gap: 16px;
    align-items: center;
    justify-content: space-between;
}

.we-control-group {
    display: flex;
    align-items: center;
    gap: 8px;
    flex-wrap: wrap;
}

.we-label {
    font-size: 11px;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: var(--vp-c-text-3);
}

.we-pills {
    display: flex;
    gap: 6px;
    flex-wrap: wrap;
}

.we-pill {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 5px 11px;
    border-radius: 999px;
    border: 1px solid var(--vp-c-divider);
    background: var(--vp-c-bg);
    color: var(--vp-c-text-2);
    font-size: 12.5px;
    font-weight: 600;
    cursor: pointer;
    transition: all 0.15s ease;
}

.we-pill:hover:not(:disabled) {
    border-color: var(--vp-c-brand-1);
    color: var(--vp-c-text-1);
}

.we-pill.active {
    background: var(--vp-c-brand-1);
    border-color: var(--vp-c-brand-1);
    color: #fff;
}

.we-pill.active .we-pill-count {
    background: rgba(255, 255, 255, 0.22);
    color: #fff;
}

.we-pill.disabled,
.we-pill:disabled {
    opacity: 0.38;
    cursor: not-allowed;
}

.we-pill-count {
    font-size: 10.5px;
    padding: 1px 6px;
    border-radius: 999px;
    background: var(--vp-c-bg-soft);
    color: var(--vp-c-text-3);
}

.we-dot {
    width: 8px;
    height: 8px;
    border-radius: 50%;
    display: inline-block;
}

.we-meta-strip {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
}

.we-chip {
    background: var(--vp-c-bg);
    border: 1px solid var(--vp-c-divider);
    border-radius: 8px;
    padding: 5px 10px;
    display: flex;
    align-items: baseline;
    gap: 6px;
    font-size: 12px;
}

.we-chip-k {
    font-size: 11px;
    font-weight: 600;
    color: var(--vp-c-text-3);
}

.we-chip-v {
    font-weight: 700;
    color: var(--vp-c-text-1);
    font-variant-numeric: tabular-nums;
}

.we-grid {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 12px;
}

.we-panel {
    background: var(--vp-c-bg);
    border: 1px solid var(--vp-c-divider);
    border-radius: 10px;
    padding: 12px;
    display: flex;
    flex-direction: column;
    gap: 8px;
}

.we-panel-head {
    display: flex;
    align-items: flex-start;
    justify-content: space-between;
    gap: 8px;
}

.we-panel-title {
    font-size: 13.5px;
    font-weight: 700;
    color: var(--vp-c-text-1);
}

.we-panel-sub {
    font-size: 11.5px;
    color: var(--vp-c-text-3);
}

.we-toggles {
    display: flex;
    gap: 4px;
    flex-shrink: 0;
}

.we-mini-btn {
    padding: 3px 8px;
    border-radius: 6px;
    border: 1px solid var(--vp-c-divider);
    background: var(--vp-c-bg-soft);
    color: var(--vp-c-text-2);
    font-size: 11px;
    font-weight: 600;
    cursor: pointer;
}

.we-mini-btn.active {
    border-color: var(--vp-c-brand-1);
    color: var(--vp-c-brand-1);
    background: var(--vp-c-brand-soft);
}

.we-canvas-wrap {
    position: relative;
    width: 100%;
}

.we-canvas {
    width: 100%;
    height: 300px;
    display: block;
    border-radius: 8px;
    border: 1px solid var(--vp-c-divider);
}

.we-canvas.grabbable {
    cursor: grab;
}

.we-canvas.grabbable:active {
    cursor: grabbing;
}

.we-inspect-pill {
    position: absolute;
    left: 8px;
    bottom: 8px;
    right: 8px;
    background: color-mix(in srgb, var(--vp-c-bg) 92%, transparent);
    border: 1px solid var(--vp-c-brand-1);
    border-radius: 6px;
    padding: 4px 8px;
    font-size: 11.5px;
    color: var(--vp-c-text-1);
    backdrop-filter: blur(4px);
}

.we-legend {
    display: flex;
    flex-wrap: wrap;
    gap: 12px;
    font-size: 11.5px;
    color: var(--vp-c-text-2);
}

.we-leg-item {
    display: inline-flex;
    align-items: center;
    gap: 5px;
}

.we-leg-note {
    color: var(--vp-c-text-3);
    font-size: 11px;
}

.we-regime-note {
    font-size: 12px;
    line-height: 1.48;
    color: var(--vp-c-text-2);
}

.we-regime-note strong {
    color: var(--vp-c-text-1);
}

@media (max-width: 860px) {
    .we-grid {
        grid-template-columns: 1fr;
    }
}
</style>
