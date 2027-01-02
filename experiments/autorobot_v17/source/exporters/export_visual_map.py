"""Parse original scene.xml into a Three.js visual geometry map (v2)."""
from __future__ import annotations
import hashlib, json, math
from pathlib import Path
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[2]
SCENE = ROOT / "web/assets/model/scene.xml"
OUT = ROOT / "web/assets/config/visual_map.json"

def vec(s, n=3, default=0.0):
    a = [float(x) for x in s.split()] if s else []
    return (a + [default] * n)[:n]

def quat(s):
    return [float(x) for x in s.split()] if s else [1, 0, 0, 0]

def build():
    root = ET.parse(SCENE).getroot()
    asset = root.find("asset")
    mats = {}
    if asset is not None:
        for m in asset.findall("material"):
            mats[m.attrib["name"]] = [float(x) for x in m.attrib.get("rgba", "0.7 0.7 0.7 1").split()]
    bodies, vis = {}, []
    def walk(el):
        for ch in el:
            if ch.tag == "body":
                nm = ch.attrib["name"]
                bodies[nm] = {
                    "parent": el.attrib.get("name") if el.tag == "body" else None,
                    "pos": vec(ch.attrib.get("pos", "0 0 0")),
                    "quat_wxyz": quat(ch.attrib.get("quat")),
                }
                for g in ch.findall("geom"):
                    if g.attrib.get("class") == "visual" and g.attrib.get("mesh"):
                        m = g.attrib.get("material")
                        vis.append({"body": nm, "mesh": g.attrib["mesh"], "material": m,
                                    "rgba": mats.get(m, [0.7, 0.7, 0.7, 1.0]),
                                    "pos": vec(g.attrib.get("pos", "0 0 0")),
                                    "quat_wxyz": quat(g.attrib.get("quat")), "scale": 1.0})
                walk(ch)
    walk(root.find("worldbody"))
    hfov = 2.0 * math.atan(20.955 / (2.0 * 18.0))
    vfov = 2.0 * math.atan(math.tan(hfov / 2.0) * 720 / 1280)
    vm = {"schema": "autorobot_v17.web.visual_map.v2",
          "source_scene_sha256": hashlib.sha256(SCENE.read_bytes()).hexdigest(),
          "bodies": vis, "body_local_transforms": bodies, "materials": mats,
          "floor": {"size": [15, 15], "rgba": [0.65, 0.64, 0.60, 1.0]},
          "fence": {"half_extents": [15.25, 0.125, 0.25],
                    "centers": [[0, 15.125, 0.25], [0, -15.125, 0.25], [15.125, 0, 0.25], [-15.125, 0, 0.25]],
                    "rgba": mats.get("fence", [0.55, 0.55, 0.60, 1.0])},
          "fovy_deg": math.degrees(vfov),
          "focal_pixels_source": {"focal": 18.0, "aperture": 20.955, "width": 1280, "height": 720}}
    OUT.write_text(json.dumps(vm, indent=1) + "\n")
    return vm

if __name__ == "__main__":
    vm = build()
    print("visual map", len(vm["bodies"]), "geoms", len(vm["body_local_transforms"]), "bodies")
