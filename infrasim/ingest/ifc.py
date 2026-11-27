"""IFC parsing via ifcopenshell: tessellated meshes + element metadata."""

import numpy as np


def parse_ifc(path):
    import ifcopenshell
    import ifcopenshell.geom

    f = ifcopenshell.open(str(path))
    settings = ifcopenshell.geom.settings()
    settings.set(settings.USE_WORLD_COORDS, True)

    elements, meshes = [], {}
    skipped = 0
    products = [p for p in f.by_type("IfcProduct") if p.Representation is not None]
    for prod in products:
        try:
            shape = ifcopenshell.geom.create_shape(settings, prod)
            # float64: projected-CRS coordinates lose mm precision in float32
            verts = np.array(shape.geometry.verts, dtype=np.float64).reshape(-1, 3)
            faces = np.array(shape.geometry.faces, dtype=np.int32).reshape(-1, 3)
        except Exception:  # noqa: BLE001 — malformed geometry: skip, count, continue
            skipped += 1
            continue
        guid = prod.GlobalId
        meshes[f"{guid}_v"] = verts
        meshes[f"{guid}_f"] = faces
        elements.append({
            "guid": guid,
            "class": prod.is_a(),
            "name": prod.Name or "",
            "props": _psets(prod),
        })

    report = {"file": str(path), "type": "ifc", "schema": f.schema,
              "n_products": len(products), "n_parsed": len(elements), "n_skipped": skipped}
    return elements, meshes, report


def _psets(prod) -> dict:
    import ifcopenshell.util.element as uel

    try:
        psets = uel.get_psets(prod)
        # flatten one level: {"Pset_X.Prop": value}
        return {f"{ps}.{k}": v for ps, kv in psets.items() for k, v in kv.items()
                if isinstance(v, (str, int, float, bool))}
    except Exception:  # noqa: BLE001
        return {}
