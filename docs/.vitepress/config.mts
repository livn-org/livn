import { defineConfig } from "vitepress";

const optimizationSidebar = [
    {
        text: "Optimization",
        items: [
            { text: "Overview", link: "/optimization/" },
            { text: "Metrics", link: "/optimization/metrics" },
            { text: "Losses", link: "/optimization/losses" },
            { text: "Fit", link: "/optimization/fit" },
            { text: "Surrogates", link: "/optimization/surrogates" },
        ],
    },
    {
        text: "Benchmarks",
        items: [
            { text: "Worlds", link: "/benchmarks/" },
            { text: "Forecasting", link: "/benchmarks/dynamics" },
            { text: "Gymnasium example", link: "/benchmarks/gymnasium" },
        ],
    },
];

export default defineConfig({
    title: "livn",
    description: "A testbed for learning to interact with in vitro neural networks",
    base: "/livn/",
    lastUpdated: true,
    cleanUrls: true,
    head: [
        [
            "link",
            {
                rel: "icon",
                href: "data:image/svg+xml,<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 100 100'><text y='.9em' font-size='90'>🧠</text></svg>",
            },
        ],
    ],

    themeConfig: {
        nav: [
            { text: "Installation", link: "/installation/" },
            { text: "Guide", link: "/guide/getting-started" },
            { text: "Models", link: "/models/" },
            { text: "Systems", link: "/systems/" },
            { text: "Optimization", link: "/optimization/" },
            { text: "Examples", link: "/examples/" },
        ],

        sidebar: {
            "/guide/": [
                {
                    text: "Introduction",
                    items: [
                        { text: "Getting Started", link: "/guide/getting-started" },
                        { text: "Backends", link: "/guide/backends" },
                    ]
                },
                {
                    text: "Concepts",
                    items: [
                        { text: "Units", link: "/guide/concepts/units" },
                        { text: "Environment", link: "/guide/concepts/env" },
                        { text: "Systems", link: "/guide/concepts/system" },
                        { text: "Models", link: "/guide/concepts/model" },
                        { text: "IO", link: "/guide/concepts/io" },
                        { text: "Decoding", link: "/guide/concepts/decoding" },
                        { text: "Stimulus", link: "/guide/concepts/stimulus" },
                        { text: "Encoding", link: "/guide/concepts/encoding" },
                    ],
                },
                {
                    text: "Advanced",
                    items: [
                        { text: "Plasticity", link: "/guide/advanced/plasticity" },
                        { text: "Snapshots", link: "/guide/advanced/snapshots" },
                        { text: "Optical Stimulation", link: "/guide/advanced/optical-stimulation" },
                        { text: "Decoding pipelines", link: "/guide/advanced/decoding-pipelines" },
                        { text: "Recording sessions", link: "/guide/advanced/recording-sessions" },
                        { text: "Distributed Environment", link: "/guide/advanced/distributed" },
                        { text: "Custom Backends", link: "/guide/advanced/custom-backends" },
                        { text: "Gymnasium Integration", link: "/guide/advanced/gymnasium" },
                        { text: "Cleo Integration", link: "/guide/advanced/cleo" },
                    ],
                },
            ],
            "/systems/": [
                {
                    text: "Systems",
                    items: [
                        { text: "livn systems", link: "/systems/" },
                        { text: "Datasets", link: "/systems/datasets" },
                        { text: "Generating systems", link: "/systems/generate" },
                        { text: "Tuning systems", link: "/systems/tuning" },
                        { text: "Generating datasets", link: "/systems/sampling" },
                        { text: "Using HSDS", link: "/systems/hsds" },
                    ],
                },
            ],
            "/models/": [
                {
                    text: "Models",
                    items: [
                        { text: "livn models", link: "/models/" },
                        { text: "RCSD (default)", link: "/models/rcsd" },
                        { text: "CA1", link: "/models/ca1" },
                        { text: "GLIF", link: "/models/glif" },
                        { text: "Izhikevich", link: "/models/izhikevich" },
                    ],
                },
                {
                    text: "Plasticity",
                    items: [
                        { text: "STDP", link: "/models/plasticity/stdp" },
                    ],
                },
            ],
            "/optimization/": optimizationSidebar,
            "/benchmarks/": optimizationSidebar,
            "/examples/": [
                {
                    text: "Examples",
                    items: [
                        { text: "Overview", link: "/examples/" },
                        { text: "Using the Dataset", link: "/examples/dataset" },
                        { text: "Running a Simulation", link: "/examples/simulation" },
                        {
                            text: "Differentiable Simulation",
                            link: "/examples/differentiable",
                        },
                        {
                            text: "Fitting Parameters",
                            link: "/examples/fitting",
                        },
                        {
                            text: "STDP Training",
                            link: "/examples/stdp-training",
                        },
                    ],
                },
            ],
            "/installation/": [
                {
                    text: "Installation",
                    items: [
                        { text: "via uv (recommended)", link: "/installation/" },
                        { text: "Building parallel HDF5", link: "/installation/phdf5" },
                        { text: "NVIDIA GPUs (Linux)", link: "/installation/nvidia-gpu" },
                    ],
                },
                {
                    text: "Supercomputers",
                    items: [
                        { text: "TACC Frontera/Vista", link: "/installation/tacc" },
                        { text: "UIUC Campus Cluster", link: "/installation/uiuc-cc" },
                        { text: "NCSA DeltaAI", link: "/installation/ncsa-deltaai" },
                    ],
                },
                {
                    text: "In the browser",
                    items: [
                        { text: "via Pyodide", link: "/installation/pyodide" },
                    ],
                },
            ],
        },

        socialLinks: [
            { icon: "github", link: "https://github.com/livn-org/livn" },
        ],

        editLink: {
            pattern: "https://github.com/livn-org/livn/edit/main/docs/:path",
        },

        search: {
            provider: "local",
        },

        footer: {
            message: "Released under the MIT License.",
        },
    },
});
