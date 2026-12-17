"""Visualize Unitree Go2 in PyBullet; download and cache its official URDF assets.

Requires: pip install pybullet
On first run, Internet access to raw.githubusercontent.com is required.
Later runs use a local cache without network access.
"""

from pathlib import Path
import os
import time
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET

import pybullet as p
import pybullet_data


# Default to the official master branch. For reproducible experiments, set
# GO2_ASSET_REF to an exact commit SHA; separate refs get separate caches.
GO2_REPO = "unitreerobotics/unitree_ros"
GO2_REF = os.environ.get("GO2_ASSET_REF", "master")
GO2_PACKAGE = "go2_description"
GO2_SOURCE_DIR = f"robots/{GO2_PACKAGE}"
GO2_URDF_NAME = "go2_description.urdf"
GO2_CACHE_DIR = Path(
    os.environ.get("GO2_ASSET_CACHE", str(Path.home() / ".cache" / "unitree_go2"))
).expanduser()


def _download_asset(repository_path: str, destination: Path) -> None:
    """Download to a temporary file before atomically installing it in the cache."""
    url = f"https://raw.githubusercontent.com/{GO2_REPO}/{GO2_REF}/{repository_path}"
    destination.parent.mkdir(parents=True, exist_ok=True)
    temp = destination.with_name(destination.name + ".download")
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "go2-pybullet-model-loader/1.0"})
        with urllib.request.urlopen(req, timeout=60) as response, temp.open("wb") as out:
            import shutil
            shutil.copyfileobj(response, out)
        if temp.stat().st_size == 0:
            raise RuntimeError(f"Empty downloaded file: {url}")
        temp.replace(destination)
    except (OSError, urllib.error.URLError, RuntimeError) as exc:
        temp.unlink(missing_ok=True)
        raise RuntimeError(
            f"Unable to download Go2 asset from {url}. "
            f"Internet access is needed on the first run; cached files work offline."
        ) from exc


def ensure_go2_assets(cache_dir: Path = GO2_CACHE_DIR) -> Path:
    """Fetch only the model URDF and meshes it directly references.

    Return a locally patched URDF path that PyBullet can load without ROS package
    resolution. The original, unmodified upstream URDF is kept in the cache.
    """
    # Keep separate caches for each repository ref (branch/tag/commit).
    # Avoid path injection when the ref comes from an environment variable.
    import hashlib
    ref_key = hashlib.sha256(GO2_REF.encode("utf-8")).hexdigest()[:16]
    package_dir = cache_dir / ref_key / GO2_PACKAGE
    source_urdf = package_dir / "urdf" / GO2_URDF_NAME
    if not source_urdf.is_file() or source_urdf.stat().st_size == 0:
        print("Fetching official Unitree Go2 URDF...")
        _download_asset(f"{GO2_SOURCE_DIR}/urdf/{GO2_URDF_NAME}", source_urdf)

    tree = ET.parse(source_urdf)
    root = tree.getroot()
    prefix = f"package://{GO2_PACKAGE}/"
    mesh_paths = set()
    for mesh in root.iter("mesh"):
        filename = mesh.get("filename")
        if not filename:
            continue
        if filename.startswith(prefix):
            relative = filename[len(prefix):]
        else:
            raise ValueError(f"Unexpected Go2 mesh reference: {filename!r}")
        path = Path(relative)
        if path.is_absolute() or ".." in path.parts or path.suffix.lower() not in {".dae", ".stl", ".obj"}:
            raise ValueError(f"Unsafe or unsupported Go2 mesh path: {filename!r}")
        mesh_paths.add(relative)
        # Mesh paths become relative to the generated URDF under package_dir/urdf.
        mesh.set("filename", f"../{path.as_posix()}")

    for relative in sorted(mesh_paths):
        dst = package_dir / relative
        if not dst.is_file() or dst.stat().st_size == 0:
            print(f"Fetching Go2 mesh: {relative}")
            _download_asset(f"{GO2_SOURCE_DIR}/{relative}", dst)

    patched_urdf = package_dir / "urdf" / "go2_pybullet.urdf"
    tree.write(patched_urdf, encoding="utf-8", xml_declaration=True)
    return patched_urdf


def load_and_visualize_urdf(urdf_relative_path=None, base_zpos=0.45, gui=True):
    """Load Go2 and run the original visualization loop.

    urdf_relative_path is retained for compatibility; if omitted, obtain the
    model automatically. A supplied explicit path is loaded as provided.
    """
    urdf_path = Path(urdf_relative_path) if urdf_relative_path else ensure_go2_assets()
    physics_client = p.connect(p.GUI if gui else p.DIRECT)
    if physics_client < 0:
        raise RuntimeError("PyBullet could not initialize its physics client")

    try:
        # Load the ground by absolute path so mesh lookup paths cannot conflict.
        plane_path = str(Path(pybullet_data.getDataPath()) / "plane.urdf")
        p.loadURDF(plane_path)
        p.setGravity(0, 0, -9.81)

        robot_id = p.loadURDF(str(urdf_path.resolve()), basePosition=[0, 0, base_zpos])
        print(f"Successfully loaded robot with ID: {robot_id}")
        print(f"Go2 model: {urdf_path}")

        num_joints = p.getNumJoints(robot_id)
        print(f"Robot has {num_joints} joints")
        n_revolute = 0
        for i in range(num_joints):
            joint_info = p.getJointInfo(robot_id, i)
            print(f"Joint {i}: {joint_info[1].decode('utf-8')} - Type: {joint_info[2]}")
            if joint_info[2] == p.JOINT_REVOLUTE:
                n_revolute += 1
        print(f"\nNumber of revolving joints: {n_revolute}")

        if gui:
            p.resetDebugVisualizerCamera(
                cameraDistance=1.5,
                cameraYaw=50,
                cameraPitch=-35,
                cameraTargetPosition=[0, 0, 0.5],
            )

        try:
            while True:
                p.stepSimulation()
                time.sleep(1.0 / 240.0)
        except KeyboardInterrupt:
            print("\nSimulation stopped by user")
    finally:
        p.disconnect(physics_client)


if __name__ == "__main__":
    load_and_visualize_urdf(base_zpos=0.45)
