export interface ModelMeta {
    id: string;
    label: string;
    family: string;
    color: string;
}

export interface CircuitMeta {
    id: "E" | "EI" | "E3I" | "CA1";
    label: string;
    subtitle: string;
    cells: number;
    worlds: number;
    regimes: string[];
    actuations: string[];
    description: string;
    popColors: Record<string, string>;
}

export interface RegimeMeta {
    id: string;
    label: string;
    color: string;
    description: string;
}

export interface BranchRoleMeta {
    id: "quiet" | "matched" | "ood_site" | "ood_dose";
    label: string;
    shortLabel: string;
    color: string;
    description: string;
}

export const MODEL_META: Record<string, { label: string; family: string; color: string }> = {
    stndt: { label: "Causal STNDT", family: "Spatiotemporal Transformer", color: "#2563eb" },
    s5: { label: "S5", family: "State-Space Model", color: "#0d9488" },
    latent_ode: { label: "Controlled Latent ODE", family: "Neural ODE", color: "#7c3aed" },
    pets_ensemble: { label: "Probabilistic Ensemble", family: "Uncertainty-Aware MLP", color: "#d97706" },
    coupled_glm: { label: "Coupled GLM", family: "Statistical Regression", color: "#e11d48" },
    stimulus_glm: { label: "Stimulus GLM", family: "Statistical Regression", color: "#0284c7" },
    null: { label: "Empirical Null", family: "Marginal Reference", color: "#64748b" },
};

export const DEGRADATION_META = [
    {
        id: "none",
        label: "Clean",
        description: "Unmodified 10 ms binned spike counts across all 16 spatial channels.",
    },
    {
        id: "channel_drop_50",
        label: "50% Channel Dropout",
        description: "Half of the 16 spatial readout channels are masked out consistently across train, validation, test, and branches.",
    },
    {
        id: "spike_thin_50",
        label: "50% Spike Thinning",
        description: "Independent binomial thinning retaining 50% of spikes to model low-SNR detection or sorting loss.",
    },
] as const;

export const CIRCUITS: CircuitMeta[] = [
    {
        id: "E",
        label: "E",
        subtitle: "Excitatory monolayer",
        cells: 2600,
        worlds: 8,
        regimes: ["bursty", "regular", "irregular"],
        actuations: ["optical (ChR2H134R, RhO3c)", "electrical MEA"],
        description: "Purely excitatory 2D monolayer culture (100% EXC) on a 1.6 × 3.2 mm substrate with 128 MEA recording electrodes.",
        popColors: { EXC: "#38bdf8", INH: "#f87171" },
    },
    {
        id: "EI",
        label: "EI",
        subtitle: "Balanced monolayer",
        cells: 2600,
        worlds: 6,
        regimes: ["regular", "irregular"],
        actuations: ["optical (ChR2H134R, RhO3c)", "electrical MEA"],
        description: "Balanced 50% EXC / 50% INH monolayer culture. Inhibition suppresses population-wide bursting, yielding regular and irregular regimes.",
        popColors: { EXC: "#38bdf8", INH: "#f87171" },
    },
    {
        id: "E3I",
        label: "E3I",
        subtitle: "75/25 E/I monolayer",
        cells: 2600,
        worlds: 8,
        regimes: ["bursty", "regular", "irregular"],
        actuations: ["optical (ChR2H134R, RhO3c)", "electrical MEA"],
        description: "Cortical-like 75% EXC / 25% INH monolayer supporting all three spontaneous regimes plus strong recurrent evoked rebounds.",
        popColors: { EXC: "#38bdf8", INH: "#f87171" },
    },
    {
        id: "CA1",
        label: "CA1",
        subtitle: "Hippocampal microcircuit",
        cells: 8711,
        worlds: 3,
        regimes: ["theta"],
        actuations: ["somatic current (4 zones)"],
        description: "3D multi-population hippocampal CA1 microcircuit (PYR + 7 interneuron subtypes) driven by theta-modulated afferent inputs.",
        popColors: { PYR: "#38bdf8", INT: "#f87171" },
    },
];

export const REGIME_META: Record<string, RegimeMeta> = {
    bursty: {
        id: "bursty",
        label: "Bursty",
        color: "#e11d48",
        description: "Episodic network-wide synchronous bursts separated by quiet refractory periods; high contrast between spontaneous and evoked states.",
    },
    regular: {
        id: "regular",
        label: "Regular",
        color: "#0d9488",
        description: "Tonic, low-CV asynchronous-regular firing with steady baseline activity and crisp evoked transients.",
    },
    irregular: {
        id: "irregular",
        label: "Irregular",
        color: "#d97706",
        description: "Poisson-like irregular spiking with fluctuating population rate and near-critical recurrent amplification.",
    },
    theta: {
        id: "theta",
        label: "Theta",
        color: "#7c3aed",
        description: "Theta-rhythmic (~8 Hz) hippocampal population oscillations modulated by structured entorhinal/CA3 synaptic drive.",
    },
};

export const BRANCH_ROLES: BranchRoleMeta[] = [
    {
        id: "quiet",
        label: "Quiet Baseline",
        shortLabel: "Quiet",
        color: "#64748b",
        description: "Zero external stimulation from the exact same saved biophysical state; defines the unstimulated reference for evoked contrast Δ_b.",
    },
    {
        id: "matched",
        label: "Matched Pulse (ID)",
        shortLabel: "Matched (ID)",
        color: "#2563eb",
        description: "Training site 0 with an in-distribution pulse width/amplitude (25 ms optical/somatic or 25 µA biphasic electrical); isolates causal response without distribution shift.",
    },
    {
        id: "ood_site",
        label: "Unseen Site (Spatial OOD)",
        shortLabel: "Unseen Site",
        color: "#e11d48",
        description: "Same 1× pulse applied to spatial site 3, which is never stimulated during the entire 30 s logged session; tests spatial generalisation.",
    },
    {
        id: "ood_dose",
        label: "2× Dose / Duration (Dose OOD)",
        shortLabel: "2× Dose",
        color: "#d97706",
        description: "Doubled pulse width (50 ms optical/somatic) or doubled biphasic amplitude (50 µA electrical) at training site 0; tests nonlinear dose extrapolation.",
    },
];
