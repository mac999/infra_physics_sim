"""Run report: aggregate stage manifests + results into report.md."""

import json
from pathlib import Path

from infrasim.config import output_dir


def run_report(cfg: dict) -> dict:
    out_root = output_dir(cfg)
    lines = [f"# InfraSim Run Report — {cfg['project']['name']}", ""]

    for stage_dir in ("ingest", "usd", "train"):
        mf = out_root / stage_dir / "manifest.json"
        if mf.exists():
            m = json.loads(mf.read_text())
            lines.append(f"## {m['stage']} — {m['status']} ({m['elapsed_s']}s)")
            if m.get("meta"):
                lines.append("```json\n" + json.dumps(m["meta"], indent=1) + "\n```")

    ev = out_root / "train" / "eval_report.json"
    if ev.exists():
        lines.append("## model evaluation")
        lines.append("```json\n" + ev.read_text() + "\n```")

    results = out_root / "results"
    if results.exists():
        for sc in sorted(results.iterdir()):
            smf = sc / "scenario_manifest.json"
            if smf.exists():
                s = json.loads(smf.read_text())
                verdict = "PASS" if s["pass"] else "FAIL"
                lines.append(f"## scenario `{s['scenario']}` — {verdict}")
                lines.append(f"- max |uz| = {s['max_abs_uz_m']:.6f} m "
                             f"(limit {s['threshold_m']}) at step {s['max_at_step']}")
                if s["extrapolation_warnings"]:
                    lines.append(f"- ⚠ extrapolation warnings: {s['extrapolation_warnings']} steps")

    path = out_root / "report.md"
    path.write_text("\n".join(lines) + "\n")
    return {"report": str(path)}
