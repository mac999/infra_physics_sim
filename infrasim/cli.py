"""InfraSim CLI: every pipeline module is independently executable."""

import argparse
import json
import sys


def _add_common(p):
    p.add_argument("--config", default="config.json", help="path to config.json")
    p.add_argument("--json", action="store_true", help="emit machine-readable result")


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="infrasim", description="Infra AEC physics-ML pipeline")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("ingest", help="parse IFC/LandXML/DXF/FEM inputs")
    _add_common(p)
    p.add_argument("--ifc", nargs="*", default=None)
    p.add_argument("--landxml", nargs="*", default=None)
    p.add_argument("--dxf", nargs="*", default=None)

    p = sub.add_parser("usd", help="assemble USD scene + viewer mesh")
    _add_common(p)

    p = sub.add_parser("train", help="physics-model training")
    _add_common(p)
    p.add_argument("action", choices=["build", "fit", "eval"])
    p.add_argument("--model", default=None, help="override train.model.type")

    p = sub.add_parser("simulate", help="run a scenario")
    _add_common(p)
    p.add_argument("--scenario", default=None, help="scenario name (default: first)")
    p.add_argument("--engine", default=None, choices=["surrogate", "fem_replay"])

    p = sub.add_parser("author", help="Isaac Sim GUI scenario authoring")
    _add_common(p)

    p = sub.add_parser("visualize", help="Isaac renders / animation")
    _add_common(p)
    p.add_argument("action", choices=["render", "animate"])
    p.add_argument("--gui", action="store_true")
    p.add_argument("--scenario", default=None)

    p = sub.add_parser("report", help="export run report")
    _add_common(p)

    p = sub.add_parser("serve", help="run the Flask web app")
    _add_common(p)
    p.add_argument("--port", type=int, default=None)

    p = sub.add_parser("run", help="orchestrate stages from config")
    _add_common(p)
    p.add_argument("--stages", nargs="*", default=None)

    return ap


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    from infrasim.config import load_config

    cfg = load_config(args.config)
    try:
        result = dispatch(args, cfg)
    except Exception as e:  # noqa: BLE001
        if getattr(args, "json", False):
            print(json.dumps({"ok": False, "error": str(e)}))
        else:
            print(f"[infrasim] ERROR: {e}", file=sys.stderr)
        return 1
    if getattr(args, "json", False):
        print(json.dumps({"ok": True, "result": result}, default=str))
    return 0


def dispatch(args, cfg: dict):
    cmd = args.cmd
    if cmd == "ingest":
        from infrasim.ingest import run_ingest

        return run_ingest(cfg, ifc=args.ifc, landxml=args.landxml, dxf=args.dxf)
    if cmd == "usd":
        from infrasim.usdbuild import run_usd

        return run_usd(cfg)
    if cmd == "train":
        from infrasim.train.runner import run_train

        if args.model:
            cfg["train"]["model"]["type"] = args.model
        return run_train(cfg, args.action)
    if cmd == "simulate":
        from infrasim.simulate.engine import run_simulate

        if args.engine:
            cfg["simulate"]["engine"] = args.engine
        return run_simulate(cfg, scenario_name=args.scenario)
    if cmd == "author":
        from infrasim.visualize.isaac_render import run_author

        return run_author(cfg)
    if cmd == "visualize":
        from infrasim.visualize.isaac_render import run_visualize

        return run_visualize(cfg, args.action, gui=args.gui, scenario=args.scenario)
    if cmd == "report":
        from infrasim.report import run_report

        return run_report(cfg)
    if cmd == "serve":
        from infrasim.webapp.app import run_serve

        if args.port:
            cfg["visualize"]["webapp"]["port"] = args.port
        return run_serve(cfg)
    if cmd == "run":
        return run_pipeline(cfg, args.stages)
    raise ValueError(f"unknown command: {cmd}")


def run_pipeline(cfg: dict, stages=None):
    """Sequential orchestrator; each stage is the same code the standalone CLI uses."""
    stages = stages or ["ingest", "usd", "train", "simulate"]
    results = {}
    for s in stages:
        if s == "ingest":
            from infrasim.ingest import run_ingest

            results[s] = run_ingest(cfg)
        elif s == "usd":
            from infrasim.usdbuild import run_usd

            results[s] = run_usd(cfg)
        elif s == "train":
            from infrasim.train.runner import run_train

            results["train.build"] = run_train(cfg, "build")
            results["train.fit"] = run_train(cfg, "fit")
            results["train.eval"] = run_train(cfg, "eval")
        elif s == "simulate":
            from infrasim.simulate.engine import run_simulate

            results[s] = run_simulate(cfg)
        else:
            raise ValueError(f"unknown stage: {s}")
        print(f"[infrasim] stage done: {s}")
    return results


if __name__ == "__main__":
    sys.exit(main())
