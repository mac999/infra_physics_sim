"""LandXML parsing (stdlib ElementTree): alignments -> sampled 3D centerlines."""

import math
import xml.etree.ElementTree as ET


def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def parse_landxml(path, sample_ds: float = 5.0):
    tree = ET.parse(str(path))
    root = tree.getroot()
    alignments = []

    for al in root.iter():
        if _local(al.tag) != "Alignment":
            continue
        name = al.get("name", "alignment")
        pts2d = []  # horizontal polyline via sampled geometry
        for geom in al.iter():
            t = _local(geom.tag)
            if t == "Line":
                s = _pt(geom, "Start")
                e = _pt(geom, "End")
                if s and e:
                    pts2d += _sample_line(s, e, sample_ds)
            elif t == "Curve":
                s, c, e = _pt(geom, "Start"), _pt(geom, "Center"), _pt(geom, "End")
                if s and c and e:
                    pts2d += _sample_arc(s, c, e, geom.get("rot", "ccw"), sample_ds)
        # vertical profile: PVI list (linear interpolation between PVIs; parabolas sampled linearly v1)
        pvis = []
        for pvi in al.iter():
            if _local(pvi.tag) in ("PVI",):
                sta, elev = map(float, pvi.text.split()[:2])
                pvis.append((sta, elev))
        pvis.sort()
        pts3d = _apply_profile(pts2d, pvis)
        alignments.append({"name": name, "points": pts3d, "n": len(pts3d)})

    report = {"file": str(path), "type": "landxml", "n_alignments": len(alignments)}
    return alignments, report


def _pt(parent, tag):
    for ch in parent:
        if _local(ch.tag) == tag and ch.text:
            vals = [float(v) for v in ch.text.split()]
            # LandXML uses Northing Easting order
            return (vals[1], vals[0])
    return None


def _sample_line(s, e, ds):
    L = math.dist(s, e)
    n = max(2, int(L / ds) + 1)
    return [(s[0] + (e[0] - s[0]) * i / (n - 1), s[1] + (e[1] - s[1]) * i / (n - 1))
            for i in range(n)]


def _sample_arc(s, c, e, rot, ds):
    r = math.dist(c, s)
    a0 = math.atan2(s[1] - c[1], s[0] - c[0])
    a1 = math.atan2(e[1] - c[1], e[0] - c[0])
    if rot == "ccw" and a1 < a0:
        a1 += 2 * math.pi
    if rot == "cw" and a1 > a0:
        a1 -= 2 * math.pi
    n = max(2, int(abs(a1 - a0) * r / ds) + 1)
    return [(c[0] + r * math.cos(a0 + (a1 - a0) * i / (n - 1)),
             c[1] + r * math.sin(a0 + (a1 - a0) * i / (n - 1))) for i in range(n)]


def _apply_profile(pts2d, pvis):
    if not pts2d:
        return []
    # station = cumulative distance along polyline
    out, sta = [], 0.0
    for i, p in enumerate(pts2d):
        if i > 0:
            sta += math.dist(pts2d[i - 1], p)
        out.append([p[0], p[1], _elev(sta, pvis)])
    return out


def _elev(sta, pvis):
    if not pvis:
        return 0.0
    if sta <= pvis[0][0]:
        return pvis[0][1]
    for (s0, e0), (s1, e1) in zip(pvis, pvis[1:]):
        if s0 <= sta <= s1:
            t = (sta - s0) / max(s1 - s0, 1e-9)
            return e0 + t * (e1 - e0)
    return pvis[-1][1]
