# Infra Physics Simulator

A physics-ML simulation pipeline and visualization web app for infrastructure
AEC (Architecture, Engineering, Construction) models.

Infra Physics Simulator (package name: `infrasim`) ingests infrastructure
models (IFC/BIM, LandXML, DXF terrain, FEM results), unifies them in USD,
trains a physics-informed surrogate model (PINN) from FEM data, runs load
scenarios (time-varying loads on targeted elements), and visualizes the
results in a 3-panel web app and in NVIDIA Isaac Sim with RTX rendering.

## What it does, in pictures

Real bridge IFC model converted to USD and rendered in Isaac Sim RTX:

![Bridge IFC rendered in Isaac Sim](docs/images/bridge_ifc_render.png)

A 40-ton truck crossing scenario: the trained surrogate predicts the deck
deflection field, which is baked onto the deformed geometry as a heatmap
(yellow = maximum deflection at midspan, purple = zero at the supports;
deformation exaggerated for visibility):

![Bridge deck deflection heatmap](docs/images/bridge_deflection_heatmap.png)

The same pipeline on a synthetic 20 m box girder benchmark:

![Girder deflection heatmap](docs/images/beam_deflection_heatmap.png)

End-to-end results of the three pipeline stages (train, simulate, visualize)
for the real-IFC bridge demo:

![Bridge demo 3-stage results](docs/images/bridge_3stage_summary.png)

And for the synthetic girder benchmark, where the surrogate reaches
R2 = 0.998 against held-out FEM cases and reproduces the closed-form
midspan deflection within a few percent:

![Beam demo 3-stage results](docs/images/beam_3stage_summary.png)

## Architecture

```
 D. Data foundation (shared):  IFC/BIM, LandXML, DXF(DTM), FEM/JSON -> USD hub
        |                          |                          |
   A. TRAIN                   B. SIMULATE                 C. VISUALIZE
   dataset -> PINN/MLP        scenarios: time,            Isaac RTX renders and
   train/eval -> registry     targeted loads, env vars    3-panel web viewer
```

Three modules, each independently runnable from the CLI, orchestrated by a
single config.json. Every stage writes its outputs plus a manifest.json
(input hashes, parameters, timings) so runs are inspectable and resumable.

## Requirements

- Linux (developed on NVIDIA DGX Spark, aarch64; x86_64 should work as well)
- Python 3.12
- NVIDIA GPU with a recent driver (for training and Isaac rendering)
- Isaac Sim 6.x installed as Python packages (for USD and render stages)
- PyTorch (CUDA build matching your platform)

The reference environment is a conda env that already contains:

- isaacsim 6.0.1 (pip packages, includes pxr/USD)
- torch 2.11 (cu130)
- numpy, scipy, trimesh, matplotlib

## Installation

```bash
# 1. Activate the environment that has Isaac Sim and PyTorch
conda activate venv_sim

# 2. Install from source
git clone https://github.com/mac999/infra_physics_sim.git
cd infra_physics_sim
pip install -e .

# 3. Verify
infrasim --help
```

Dependencies installed automatically: numpy, scipy, flask, ifcopenshell,
ezdxf, trimesh. Heavy platform-specific packages (isaacsim, torch) are
intentionally not pinned in the package metadata; install them for your
platform first (see Requirements).

Note for aarch64: Isaac stages need the OpenMP library preloaded:

```bash
export LD_PRELOAD=/lib/aarch64-linux-gnu/libgomp.so.1
export OMNI_KIT_ACCEPT_EULA=YES
```

## Quick start

Two bundled demos are available.

### Demo 1: simple_beam (synthetic benchmark)

A 20 m simply-supported box girder. FEM labels come from the Euler-Bernoulli
closed-form solution, so the whole pipeline runs without external data.

```bash
# Generate the demo project (mesh, 200 FEM cases, config.json)
python -m infrasim.examples.simple_beam --out examples/simple_beam --cases 200
cd examples/simple_beam

# Stage D: data foundation
infrasim ingest --config config.json      # parse inputs to normalized artifacts
infrasim usd    --config config.json      # assemble scene.usda and viewer mesh

# Stage A: train the surrogate
infrasim train build --config config.json # build dataset (X: coords+load, Y: displacement)
infrasim train fit   --config config.json # train PINN on GPU (about 2-3 min)
infrasim train eval  --config config.json # metrics vs held-out FEM cases

# Stage B: run a scenario
infrasim simulate --config config.json    # moving 40 t load, 51 time steps

# Stage C: visualize
infrasim visualize render --config config.json --scenario truck_pass
infrasim serve --config config.json       # web app at http://localhost:8087

# Report
infrasim report --config config.json      # aggregates everything into report.md
```

Expected results: R2 about 0.998 on held-out cases; max deflection about 5.2 mm
when the load reaches midspan; verdict PASS against the configured limit.

### Demo 2: bridge_demo (real IFC)

Uses the bundled Infra-Bridge.ifc sample (48 elements). The bridge deck slab
is detected automatically, its span axis is extracted with PCA, and analytic
FEM cases are generated along the real deck centerline.

```bash
python -m infrasim.examples.bridge_demo --cases 200
cd examples/bridge_demo
infrasim ingest --config config.json
infrasim usd    --config config.json
infrasim train build --config config.json
infrasim train fit   --config config.json
infrasim train eval  --config config.json
infrasim simulate --config config.json
infrasim visualize render --config config.json --scenario truck_pass
```

Results are written to output/bridge_demo/ (configured via project.output_dir).

This demo exercises three real-data features:

- usd.refine: subdivides the coarse 8-vertex IFC slab so the deflection field
  has interior vertices to live on
- query_mapping "axis_project": beam kinematics along an arbitrary span axis
- target_guids: the response is applied only to the targeted element; piers
  and railings stay untouched

## CLI reference

Every module is independently executable. Flags override config.json keys.
All commands accept --config (default config.json) and --json for
machine-readable output; non-zero exit code on failure.

```
infrasim ingest    [--ifc ... --landxml ... --dxf ...]   parse inputs
infrasim usd                                             assemble USD scene
infrasim train     build|fit|eval [--model mlp|pinn]     surrogate training
infrasim simulate  [--scenario NAME] [--engine surrogate|fem_replay]
infrasim author                                          Isaac GUI scenario authoring
infrasim visualize render|animate [--gui] [--scenario NAME]
infrasim report                                          write report.md
infrasim serve     [--port N]                            run the web app
infrasim run       [--stages ingest usd train simulate]  orchestrate stages
```

## Web app

`infrasim serve` starts a Flask app (default port 8087) with a
visualization-first layout:

- Left panel: pipeline stage buttons, scenario selector, time slider,
  display options (deformation scale, colormap, wireframe), model metrics
- Center panel: Three.js 3D viewer with orbit/zoom, deformation playback,
  deflection colormap, element picking
- Right panel: properties of the picked element (IFC GUID, class, PSets,
  displacement at the picked point)
- Draggable splitters between panels, dark theme by default (light toggle)

## Scenario authoring in Isaac Sim GUI

```bash
infrasim author --config config.json
```

Opens Isaac Sim with the scene loaded and the InfraSim panel docked. Pick an
element in the viewport, set force and position, add a load marker, then Save.
This writes scenarios/NAME.json and scenarios/NAME.usda; the headless
`infrasim simulate` consumes the JSON unchanged.

## Configuration

One config.json drives everything. Structure (abridged):

```json
{
  "project":  {"name": "...", "output_dir": "artifacts"},
  "data":     {"ifc": [], "landxml": [], "dxf_dtm": [], "mesh_json": [],
                "fem_cases": {"dir": "", "loads_json": ""},
                "usd": {"refine": {"guids": [], "max_edge": 0.5}}},
  "train":    {"model": {"type": "pinn", "hidden": [128,128,128]},
                "loss": {"lambda_physics": 0.05},
                "fit": {"epochs": 800, "lr": 1e-3, "batch_size": 8192},
                "registry_name": "my_model"},
  "simulate": {"engine": "surrogate", "model": "my_model:latest",
                "query_mapping": "beam_x | axis_project | direct",
                "axis": {"origin": [], "dir": [], "length": 0},
                "target_guids": [], "deform_scale": 200.0,
                "scenarios": [{"name": "...", "timeline": {},
                                "loads": [{}], "thresholds": {}}]},
  "visualize": {"isaac": {"headless": true, "renders": {}},
                 "webapp": {"host": "0.0.0.0", "port": 8087, "theme": "dark"}}
}
```

## Sample data

data/samples/ ships inputs for testing the parsers:

| File | Type |
|------|------|
| Duplex_A_20110907.ifc | IFC building (buildingSMART community sample) |
| Infra-Bridge.ifc | IFC rail and road bridges |
| Infra-Road.ifc | IFC road model |
| Building-Structural.ifc | IFC structural model |
| road_alignment.xml | LandXML alignment sample |
| terrain_dtm.dxf | DXF DTM (synthetic rolling terrain, 3600 points) |

## Tests

```bash
pytest tests/ -q             # fast tests (parsers, config, round-trips)
pytest tests/ -q -m slow     # adds a short end-to-end train+simulate run
```

## Project layout

```
infra_physics_sim/
  README.md
  pyproject.toml              package metadata, console script
  docs/images/                result images used in this README
  data/samples/               sample input files
  infrasim/
    cli.py                    argparse CLI, stage orchestrator
    config.py                 defaults, loading, path resolution
    manifest.py               per-stage manifest writer
    ingest/                   ifc.py, landxml.py, dxf.py, fem.py, meshjson.py
    usdbuild.py               USD scene assembly, viewer mesh, refinement
    train/                    dataset.py, models.py, runner.py
    simulate/                 scenario.py, engine.py
    visualize/                isaac_render.py (render, author launcher)
    isaac_ext/                Isaac GUI authoring extension and scenario_io
    webapp/                   Flask app and static frontend
    examples/                 demo project generators
  tests/
```

## Design notes

- FEM results and the trained surrogate are the source of truth for
  engineering numbers. Any PhysX deformable usage is visual-only.
- Extrapolation guard: scenario loads outside the trained input range are
  counted and flagged in the scenario manifest, never silently wrong.
- Local-origin offset is applied when assembling USD from projected-CRS
  inputs (LandXML, DXF) to preserve render precision; the offset is stored in
  the stage metadata and added back for model queries.
- Dataset splits are made by FEM case, never by point, to avoid leakage.

## Author
Taewook Kang (laputa99999@gmail.com)

## Reference
- [install_en.md](install_en.md) - Isaac Sim / Isaac Lab setup and robot RL command guide (verified on DGX Spark)
- [Setting Up Isaac Sim and Isaac Lab Robot Simulation Development Environments on NVIDIA DGX Spark](https://daddynkidsmakers.blogspot.com/2026/07/nvidia-dgx-spark-isaac-sim-isaac-lab.html)
