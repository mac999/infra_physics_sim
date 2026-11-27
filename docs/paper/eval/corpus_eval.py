"""Corpus evaluation: convert each IFC to USD and measure conversion loss.

Metrics per file
  - schema, products, converted, skipped (geometry failures)
  - class coverage
  - vertex round-trip error: max / RMS  (source float64 vs USD read-back + offset)
  - symmetric Hausdorff distance between source and converted surfaces
  - property retention at caps 0(unlimited) / 8 / 16 / 32 / 64 / 128
"""
import json, sys, time, hashlib
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, "/home/tom2/project/infra_sim")
from infrasim.ingest.ifc import parse_ifc

CORPUS = Path(sys.argv[1])
OUT = Path(sys.argv[2]); OUT.mkdir(parents=True, exist_ok=True)
CAPS = [0, 8, 16, 32, 64, 128]


def hausdorff(a, b):
    """Symmetric Hausdorff distance between two point sets (metres)."""
    if len(a) == 0 or len(b) == 0:
        return float("nan")
    d1 = cKDTree(b).query(a)[0].max()
    d2 = cKDTree(a).query(b)[0].max()
    return float(max(d1, d2))


def convert(elements, meshes, offset_mode="auto_center"):
    """Mirror usdbuild: float64 until the offset, float32 only at write."""
    allv = [meshes[f"{e['guid']}_v"] for e in elements if f"{e['guid']}_v" in meshes]
    if not allv:
        return None, None
    cat = np.concatenate(allv)
    off = np.zeros(3) if offset_mode == "none" else cat.mean(axis=0).astype(np.float64)
    off[2] = 0.0
    written = {}
    for e in elements:
        k = f"{e['guid']}_v"
        if k in meshes:
            written[k] = (meshes[k].astype(np.float64) - off).astype(np.float32)
    return off, written


rows = []
for path in sorted(CORPUS.glob("*.ifc")):
    t0 = time.time()
    rec = {"file": path.name, "size_kb": path.stat().st_size // 1024,
           "sha16": hashlib.sha256(path.read_bytes()).hexdigest()[:16]}
    try:
        elements, meshes, rep = parse_ifc(path)
    except Exception as e:
        rec.update(status="parse_error", error=str(e)[:120]); rows.append(rec); print("  ERR", path.name, e); continue

    rec.update(status="ok", schema=rep["schema"], products=rep["n_products"],
               converted=rep["n_parsed"], skipped=rep["n_skipped"],
               classes=len({e["class"] for e in elements}))
    if not elements:
        rec.update(verts=0); rows.append(rec); print(f"  {path.name}: no geometry"); continue

    verts = [meshes[f"{e['guid']}_v"] for e in elements if f"{e['guid']}_v" in meshes]
    cat = np.concatenate(verts)
    rec["verts"] = int(len(cat))
    rec["faces"] = int(sum(len(meshes[f"{e['guid']}_f"]) for e in elements
                           if f"{e['guid']}_f" in meshes))
    rec["coord_max_m"] = float(np.abs(cat).max())
    rec["bbox_span_m"] = (cat.max(0) - cat.min(0)).tolist()

    # --- geometric fidelity: with offset (as shipped) and without (control)
    for mode in ("auto_center", "none"):
        off, written = convert(elements, meshes, mode)
        src = np.concatenate([meshes[f"{e['guid']}_v"] for e in elements
                              if f"{e['guid']}_v" in meshes]).astype(np.float64)
        rt = np.concatenate([written[f"{e['guid']}_v"] for e in elements
                             if f"{e['guid']}_v" in meshes]).astype(np.float64) + off
        err = np.linalg.norm(rt - src, axis=1) * 1000.0            # mm
        tag = "off" if mode == "auto_center" else "nooff"
        rec[f"vmax_mm_{tag}"] = float(err.max())
        # post-offset magnitude and float32 ULP, so the observed/ULP ratio
        # can be recomputed from the result file alone
        post = np.abs(np.concatenate([w for w in written.values()]))
        rec[f"coord_max_post_{tag}_m"] = float(post.max())
        rec[f"ulp_mm_{tag}"] = float(np.spacing(np.float32(post.max())) * 1000.0)
        rec[f"vrms_mm_{tag}"] = float(np.sqrt((err ** 2).mean()))
        # Hausdorff on a capped random subsample to bound cost
        n = len(src)
        idx = np.arange(n) if n <= 20000 else np.random.default_rng(0).choice(n, 20000, replace=False)
        rec[f"hausdorff_mm_{tag}"] = hausdorff(src[idx], rt[idx]) * 1000.0
        if mode == "auto_center":
            rec["offset"] = [round(float(x), 3) for x in off]

    # --- property retention by cap
    counts = [len(e.get("props", {})) for e in elements]
    total = int(sum(counts))
    rec["props_source"] = total
    rec["props_max_per_element"] = int(max(counts)) if counts else 0
    for cap in CAPS:
        kept = total if cap == 0 else int(sum(min(c, cap) for c in counts))
        rec[f"kept_cap{cap}"] = kept
        rec[f"over_cap{cap}"] = 0 if cap == 0 else int(sum(1 for c in counts if c > cap))
    rec["elapsed_s"] = round(time.time() - t0, 2)
    rows.append(rec)
    print(f"  {path.name[:46]:48s} {rec['schema']:8s} prod={rec['products']:5d} "
          f"v={rec['verts']:7d} coord={rec['coord_max_m']:10.1f}m "
          f"vmax={rec['vmax_mm_off']:.4f}/{rec['vmax_mm_nooff']:.4f}mm")

(OUT / "corpus_eval.json").write_text(json.dumps(rows, indent=1))
print(f"\nwrote {OUT/'corpus_eval.json'}  ({len(rows)} files)")
