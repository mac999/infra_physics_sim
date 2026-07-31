"""Direct mesh input: JSON with {"elements": [{guid, class, name, props, verts, faces}]}."""

import json

import numpy as np


def parse_mesh_json(path):
    data = json.loads(open(path).read())
    elements, meshes = [], {}
    for el in data["elements"]:
        guid = el["guid"]
        meshes[f"{guid}_v"] = np.array(el["verts"], dtype=np.float32)
        meshes[f"{guid}_f"] = np.array(el["faces"], dtype=np.int32)
        elements.append({"guid": guid, "class": el.get("class", "Mesh"),
                         "name": el.get("name", ""), "props": el.get("props", {})})
    report = {"file": str(path), "type": "mesh_json", "n_elements": len(elements)}
    return elements, meshes, report
