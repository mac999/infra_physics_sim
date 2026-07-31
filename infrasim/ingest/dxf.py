"""DXF -> DTM: POINT/3DFACE entities to a terrain mesh (Delaunay when needed)."""

import numpy as np


def parse_dxf_dtm(path):
    import ezdxf

    doc = ezdxf.readfile(str(path))
    msp = doc.modelspace()

    faces_v = []
    points = []
    for e in msp:
        t = e.dxftype()
        if t == "3DFACE":
            quad = [e.dxf.vtx0, e.dxf.vtx1, e.dxf.vtx2, e.dxf.vtx3]
            tri = [tuple(v)[:3] for v in quad[:3]]
            faces_v.append(tri)
            if tuple(quad[2]) != tuple(quad[3]):  # quad face -> second triangle
                faces_v.append([tuple(quad[0])[:3], tuple(quad[2])[:3], tuple(quad[3])[:3]])
        elif t == "POINT":
            points.append(tuple(e.dxf.location)[:3])
        elif t == "LWPOLYLINE":
            z = float(e.dxf.elevation or 0.0)
            points += [(p[0], p[1], z) for p in e.get_points()]

    if faces_v:
        verts, faces = _dedupe(faces_v)
    elif len(points) >= 3:
        from scipy.spatial import Delaunay

        pts = np.array(points, dtype=np.float64)
        tri = Delaunay(pts[:, :2])
        verts, faces = pts.astype(np.float32), tri.simplices.astype(np.int32)
    else:
        raise ValueError(f"no DTM entities in {path}")

    report = {"file": str(path), "type": "dxf_dtm",
              "n_verts": int(len(verts)), "n_faces": int(len(faces))}
    return {"verts": verts, "faces": faces}, report


def _dedupe(tris):
    idx, verts, faces = {}, [], []
    for tri in tris:
        face = []
        for v in tri:
            key = tuple(round(c, 4) for c in v)
            if key not in idx:
                idx[key] = len(verts)
                verts.append(v)
            face.append(idx[key])
        faces.append(face)
    return np.array(verts, dtype=np.float32), np.array(faces, dtype=np.int32)
