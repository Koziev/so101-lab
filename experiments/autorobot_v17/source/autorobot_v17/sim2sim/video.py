"""Native MuJoCo rendering at 1280x720@30fps with the frozen causal R1.5 camera."""
from __future__ import annotations

import json
import math
import subprocess
from collections import deque
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ..util import sha256_file


def _font(size=15):
    try:
        return ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", size)
    except Exception:
        return ImageFont.load_default()


class NativeCameraTracker:
    """Exact port of v17.camera.CameraTracker (pure numpy, causal 50-tick window)."""

    def __init__(self, cfg: dict):
        self.cfg = dict(cfg)
        self.window = deque(maxlen=int(cfg.get("window_control_steps", 50)))
        self.mins = float(cfg.get("min_forward_projection_norm", 0.20))
        self.minres = float(cfg.get("min_resultant_magnitude", 0.20))
        self.last_yaw = 0.0
        self.last_reliable = False
        self.samples_added = 0
        self.invalid_ticks = 0
        self.snapshot = {}

    def update(self, quat_xyzw, root_pos):
        x, y, z, w = [float(v) for v in quat_xyzw]
        fx = 1.0 - 2.0 * (y * y + z * z)
        fy = 2.0 * (x * y + z * w)
        n = math.hypot(fx, fy)
        if math.isfinite(n) and n >= self.mins:
            self.window.append((fx / n, fy / n))
            self.samples_added += 1
        else:
            self.invalid_ticks += 1
        if len(self.window) > 0:
            ms = sum(c for c, s in self.window) / len(self.window)
            mn = sum(s for c, s in self.window) / len(self.window)
            res = math.hypot(ms, mn)
        else:
            ms, mn, res = 0.0, 0.0, 0.0
        if res >= self.minres and math.isfinite(ms) and math.isfinite(mn):
            yaw = math.atan2(mn, ms)
            self.last_yaw = yaw
            self.last_reliable = True
        else:
            yaw = self.last_yaw
        self.snapshot = {"heading_yaw": float(yaw), "window_len": len(self.window),
                         "resultant": float(res), "used_last_reliable": bool(res < self.minres),
                         "last_reliable": bool(self.last_reliable),
                         "samples_added": int(self.samples_added),
                         "invalid_ticks": int(self.invalid_ticks)}
        return yaw

    def camera_pose(self, root_pos, yaw: float):
        """Causal rear-quarter camera. Horizontal basis is yaw-only; vertical
        offsets are explicitly in WORLD coordinates (+Z up), never the robot's
        local body up axis."""
        c, s = math.cos(float(yaw)), math.sin(float(yaw))
        h = np.array([c, s, 0.0], dtype=np.float64)       # heading, horizontal
        left = np.array([-s, c, 0.0], dtype=np.float64)   # left, horizontal
        world_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        rp = np.asarray(root_pos, dtype=np.float64).reshape(3)
        behind = float(self.cfg.get("behind_m", 2.5))
        side = float(self.cfg.get("side_m", 1.4))
        up = float(self.cfg.get("up_m", 1.2))
        foff = float(self.cfg.get("look_forward_offset_m", 0.10))
        uoff = float(self.cfg.get("look_up_offset_m", 0.15))
        eye = rp - behind * h + side * left + up * world_up
        target = rp + foff * h + uoff * world_up
        return eye, target


def free_camera_params_for_eye_target(eye, target):
    """Convert desired world eye/target to MuJoCo MjvCamera free-camera params.

    MuJoCo convention (verified against mjv_updateScene / Renderer.scene):
      camera_pos = lookat + distance * (-cos(el)cos(az), -cos(el)sin(az), -sin(el))
    Therefore negative elevation places the camera ABOVE the look-at point, and
    azimuth uses the opposite horizontal sign from atan2(v_y, v_x).
    """
    eye = np.asarray(eye, dtype=np.float64).reshape(3)
    target = np.asarray(target, dtype=np.float64).reshape(3)
    v = eye - target
    dist = float(np.linalg.norm(v))
    if not math.isfinite(dist) or dist <= 1e-9:
        raise ValueError("degenerate camera eye/target distance")
    el = -math.degrees(math.asin(max(-1.0, min(1.0, float(v[2] / dist)))))
    az = math.degrees(math.atan2(float(-v[1]), float(-v[0])))
    # actual position produced by MuJoCo for these parameters
    er, ar = math.radians(el), math.radians(az)
    actual = target + dist * np.array([
        -math.cos(er) * math.cos(ar), -math.cos(er) * math.sin(ar), -math.sin(er)
    ], dtype=np.float64)
    return {"lookat": target, "distance": dist, "azimuth_deg": az,
            "elevation_deg": el, "expected_eye": eye, "mujoco_pos": actual,
            "position_error_m": float(np.linalg.norm(actual - eye))}


class NativeVideoCapture:
    """Direct closed-loop frame capture from the one live MuJoCo data buffer."""

    def __init__(self, session, camera_cfg: dict, out_path: Path, metadata: dict):
        self.session = session
        self.cfg = dict(camera_cfg)
        self.W = int(camera_cfg.get("width", 1280))
        self.H = int(camera_cfg.get("height", 720))
        self.FPS = int(camera_cfg.get("fps", 30))
        self.out_path = Path(out_path)
        self.out_path.parent.mkdir(parents=True, exist_ok=True)
        self.metadata = dict(metadata)
        self.tracker = NativeCameraTracker(camera_cfg)
        self.frames_saved = 0
        self.frame_ticks = []
        self.frame_timestamps = []
        self.rendered_states = 0
        self.finished = False
        self.camera_audit_rows = []
        self.camera_min_z = None
        self.camera_max_z = None
        self.camera_all_above_ground = True
        self.camera_max_position_error_m = 0.0
        # set pinhole-equivalent vertical FOV (source focal=18, aperture=20.955, 16:9)
        hfov = 2.0 * math.atan(20.955 / (2.0 * 18.0))
        vfov = 2.0 * math.atan(math.tan(hfov / 2.0) * self.H / self.W)
        session.model.vis.global_.fovy = math.degrees(vfov)
        session.ensure_renderer()
        self.cam = mujoco_camera()
        import mujoco
        self._mujoco = mujoco
        self.ff = subprocess.Popen([
            "ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
            "-s", f"{self.W}x{self.H}", "-r", str(self.FPS), "-i", "-",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "medium", "-crf", "20",
            "-r", str(self.FPS), "-movflags", "+faststart", str(self.out_path)],
            stdin=subprocess.PIPE)

    def _overlay(self, arr, lines):
        img = Image.fromarray(arr).copy()
        dr = ImageDraw.Draw(img)
        f = _font(15)
        y = 6
        for line in lines:
            if not line:
                y += 4
                continue
            bbox = dr.textbbox((8, y), line, font=f)
            dr.rectangle((bbox[0] - 4, bbox[1] - 2, bbox[2] + 4, bbox[3] + 2), fill=(0, 0, 0))
            dr.text((8, y), line, fill=(255, 255, 255), font=f)
            y += 19
        return np.asarray(img)

    def capture_tick(self, session, st, skill, segment, time_s, subphase):
        if st is None or self.finished:
            return
        quat = st["root_quat_w"][0].detach().cpu().numpy()
        pos = st["root_pos_w"][0].detach().cpu().numpy()
        yaw = self.tracker.update(quat, pos)
        eye, target = self.tracker.camera_pose(pos, yaw)
        frame_t = self.frames_saved / float(self.FPS)
        if frame_t <= float(time_s) + 1e-9:
            params = free_camera_params_for_eye_target(eye, target)
            self.cam.type = self._mujoco.mjtCamera.mjCAMERA_FREE
            self.cam.lookat[:] = params["lookat"]
            self.cam.distance = params["distance"]
            self.cam.azimuth = params["azimuth_deg"]
            self.cam.elevation = params["elevation_deg"]
            self.session.renderer.update_scene(self.session.data, camera=self.cam)
            # Actual rendered camera positions from MuJoCo's stereo scene cameras:
            # camera[0]/camera[1] are the two stereo eyes (+/-0.034 m baseline);
            # their midpoint is the nominal free-camera eye.
            pos0 = np.asarray(self.session.renderer.scene.camera[0].pos, dtype=np.float64).reshape(3)
            pos1 = np.asarray(self.session.renderer.scene.camera[1].pos, dtype=np.float64).reshape(3)
            actual_pos = 0.5 * (pos0 + pos1)
            pos_err = float(np.linalg.norm(actual_pos - eye))
            self.camera_max_position_error_m = max(self.camera_max_position_error_m, pos_err)
            min_eye_z = float(min(pos0[2], pos1[2]))
            self.camera_min_z = min_eye_z if self.camera_min_z is None else min(self.camera_min_z, min_eye_z)
            self.camera_max_z = max(float(pos0[2]), float(pos1[2])) if self.camera_max_z is None else max(self.camera_max_z, float(pos0[2]), float(pos1[2]))
            above = bool(pos0[2] > 0.10 and pos1[2] > 0.10)
            self.camera_all_above_ground = bool(self.camera_all_above_ground and above)
            if pos_err > 1e-4:
                raise RuntimeError(f"MuJoCo camera position mismatch: actual_center={actual_pos.tolist()} expected={eye.tolist()} err={pos_err}")
            if not above:
                raise RuntimeError(f"camera below/near ground: stereo={pos0.tolist()},{pos1.tolist()}")
            self.camera_audit_rows.append({
                "frame": int(self.frames_saved), "tick": int(session.tick), "time_s": float(time_s),
                "skill": skill, "segment": segment, "subphase": subphase,
                "eye": eye.tolist(), "target": target.tolist(),
                "actual_camera_pos": actual_pos.tolist(),
                "actual_stereo_pos_0": pos0.tolist(), "actual_stereo_pos_1": pos1.tolist(),
                "actual_camera_z": float(min_eye_z),
                "azimuth_deg": float(params["azimuth_deg"]),
                "elevation_deg": float(params["elevation_deg"]),
                "distance_m": float(params["distance"]),
                "position_error_m": pos_err, "above_ground": above,
            })
            arr = self.session.renderer.render()
            if arr.shape != (self.H, self.W, 3):
                raise RuntimeError(f"frame shape {arr.shape} != {(self.H, self.W, 3)}")
            lines = [
                f"V17-SIM2SIM-C01 (native MuJoCo CPU) | t={frame_t:6.2f}s / sim={float(time_s):6.2f}s | skill={skill} | seg={segment} | {subphase}",
                f"case={self.metadata.get('case_id')} pose={self.metadata.get('pose')} seed={self.metadata.get('seed')} | 50Hz control 4x5ms native CPU physics | 30fps sim-time video",
            ]
            if self.metadata.get("overlay_extra"):
                lines.append(str(self.metadata["overlay_extra"]))
            arr = self._overlay(arr, lines)
            self.ff.stdin.write(np.ascontiguousarray(arr).tobytes())
            self.frame_ticks.append(int(session.tick))
            self.frame_timestamps.append(float(frame_t))
            self.frames_saved += 1
            self.rendered_states += 1

    def finish(self):
        if self.finished:
            return self.verify()
        self.finished = True
        try:
            self.ff.stdin.close()
        except Exception:
            pass
        rc = self.ff.wait()
        if rc != 0:
            raise RuntimeError(f"ffmpeg failed rc={rc}")
        return self.verify()

    def verify(self):
        path = self.out_path
        probe = subprocess.run(
            ["ffprobe", "-v", "error", "-count_frames", "-select_streams", "v:0",
             "-show_entries", "stream=codec_name,width,height,r_frame_rate,nb_read_frames,pix_fmt",
             "-show_entries", "format=duration,size,format_name", "-of", "json", str(path)],
            capture_output=True, text=True)
        dec = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-f", "null", "-"],
                             capture_output=True, text=True)
        info = json.loads(probe.stdout) if probe.returncode == 0 else {}
        st = info.get("streams", [{}])[0] if info.get("streams") else {}
        fmt = info.get("format", {})
        frames_nb = st.get("nb_read_frames", "-1")
        frames = int(frames_nb) if str(frames_nb).isdigit() else -1
        dur = float(fmt.get("duration", 0.0))
        expected_dur = self.frames_saved / float(self.FPS)
        checks = {
            "exists": path.is_file(),
            "codec_h264": st.get("codec_name") == "h264",
            "resolution_expected": (int(st.get("width", 0)), int(st.get("height", 0))) == (self.W, self.H),
            "fps_expected": st.get("r_frame_rate") == f"{self.FPS}/1",
            "frames_match": frames == int(self.frames_saved),
            "duration_match": abs(dur - expected_dur) < 0.10,
            "decode_ok": dec.returncode == 0 and dec.stderr.strip() == "",
            "pix_fmt_yuv420p": st.get("pix_fmt") == "yuv420p",
            "container_mp4": "mp4" in fmt.get("format_name", ""),
        }
        return {
            "ok": bool(all(checks.values())), "checks": checks, "stream": st, "format": fmt,
            "decode_rc": dec.returncode, "decode_err": dec.stderr.strip(),
            "sha256": sha256_file(path) if path.is_file() else None,
            "frames_expected_saved": int(self.frames_saved), "frames_probed": frames,
            "duration_probed_s": dur, "duration_from_frames_s": expected_dur,
            "frame_ticks": self.frame_ticks, "frame_timestamps": self.frame_timestamps,
            "frames_per_control_tick_note": "30 fps frames sampled from actual 50 Hz control stream; no cuts/loops/fast-forward",
        }


def mujoco_camera():
    import mujoco
    return mujoco.MjvCamera()
