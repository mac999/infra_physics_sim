"""Per-stage run manifests for reproducibility and resume."""

import hashlib
import json
import time
from pathlib import Path


def file_hash(path: Path, algo: str = "sha256", limit_mb: int = 64) -> str:
    h = hashlib.new(algo)
    with open(path, "rb") as f:
        read = 0
        while chunk := f.read(1 << 20):
            h.update(chunk)
            read += len(chunk)
            if read > limit_mb << 20:  # cap hashing cost for huge files
                break
    return h.hexdigest()[:16]


class StageRun:
    """Context manager: times a stage and writes manifest.json into its dir."""

    def __init__(self, stage_dir: Path, stage: str, params: dict, inputs: list[str] | None = None):
        self.dir = Path(stage_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.stage = stage
        self.params = params
        self.inputs = inputs or []
        self.outputs: list[str] = []
        self.meta: dict = {}

    def __enter__(self):
        self.t0 = time.time()
        return self

    def add_output(self, path: Path):
        self.outputs.append(str(path))

    def __exit__(self, exc_type, exc, tb):
        manifest = {
            "stage": self.stage,
            "status": "failed" if exc else "ok",
            "elapsed_s": round(time.time() - self.t0, 3),
            "params": self.params,
            "inputs": [
                {"path": p, "hash": file_hash(Path(p)) if Path(p).exists() else None}
                for p in self.inputs
            ],
            "outputs": self.outputs,
            "meta": self.meta,
        }
        if exc:
            manifest["error"] = f"{exc_type.__name__}: {exc}"
        (self.dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
        return False  # propagate exceptions
