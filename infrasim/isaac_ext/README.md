# InfraSim Isaac Sim authoring extension

An `omni.kit` extension (M5) for interactive scenario authoring inside the Isaac
Sim GUI. It loads the pipeline's `scene.usda`, lets the user place load markers on
picked elements, and round-trips the scenario to `scenario.json` — the exact schema
the headless `infrasim simulate` consumes.

## Launch

```bash
infrasim author --config config.json
```

This boots Isaac Sim (GUI), opens `artifacts/usd/scene.usda`, and docks the
**InfraSim** panel. The panel is defined in `scenario_authoring.py`.

## What it does

- **Load placement**: pick an element in the viewport → its IFC GUID is resolved
  from prim customData → a load-marker prim (arrow) is created under
  `/World/Scenarios/<name>/`.
- **Edit**: marker magnitude / direction / position / time-function in the panel.
- **Save**: writes `scenario.usda` (USD layer, source of truth) **and**
  `scenario.json` into the run artifacts; headless `infrasim simulate` runs it
  unchanged.
- **Load**: imports a config-defined scenario back into the viewport for visual
  verification.

The USD layer and JSON are kept in sync via `scenario_io.py`, which is import-safe
outside Isaac (used by tests).
