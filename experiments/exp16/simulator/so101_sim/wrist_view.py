"""
The wrist camera's image (experiment 16).

Experiment 14 put the wrist camera on the simulated arm as geometry only (wrist_camera.py): its mount and board
are rendered in the stereo images and take part in contacts, but its own picture was never rendered. Here it is,
from the calibrated camera:

  * pose: the hand-eye calibration in the setup's wrist_mount.json (camera -> gripper_link, OpenCV axes:
    x right, y down, z along the view), carried by the PHYSICAL robot's gripper_link;
  * intrinsics: the camera calibration (wrist_calib.json: K, k1, k2 at 1280 x 720), looked up next to
    wrist_mount.json in the setup, then at the path that wrist_mount.json names; otherwise the values of the
    11 Nov 2026 calibration of the HBV-W202012HD (DEFAULT_CALIB). The image is rendered at `size`
    (default 640 x 360, half the native resolution, the same 16:9) with K scaled to it;
  * lens distortion: the pinhole image is rendered on a larger canvas and resampled through k1, k2, so the
    picture bends like the real one;
  * look: the arm and objects get the episode's look of the stereo images (scene_real.sample_look: arm level
    and tint, painted jaw tips, gain, white balance, blur, noise). The scene behind them is the simulator's own
    board, desk and backdrop (their textures are drawn per episode, scene_v7), not the real cell's picture:
    the stereo background photograph is taken from the fixed camera and cannot be reprojected to a camera
    that moves with the arm.

The near plane (NEAR_M) lies beyond the lens barrel's front (wrist_camera.LENS_FRONT_M), so the camera's own
board and frame do not appear; the jaws do.
"""
import json
import math
import os

import cv2
import numpy as np

from . import wrist_camera

DEFAULT_CALIB = {"K": [[1291.0508934000545, 0.0, 621.6992650067685], [0.0, 1291.0508934000545, 360.96798061751343],
                       [0.0, 0.0, 1.0]],
                 "dist": [-0.15064781843819544, 0.29438351389347495, 0.0, 0.0, 0.0], "image_size": [1280, 720]}
NEAR_M, FAR_M = 0.006, 2.0
DEFAULT_SIZE = (640, 360)
WRIST_GAIN = (0.8, 1.2)        # exposure of the wrist camera relative to the stereo look, drawn per episode


def load_calib(setup_dir):
    """(calibration dict, where it came from)."""
    cands = [os.path.join(setup_dir, "wrist_calib.json")]
    mount = os.path.join(setup_dir, "wrist_mount.json")
    if os.path.exists(mount):
        p = json.load(open(mount)).get("wrist_calib")
        if p:
            cands += [p if os.path.isabs(p) else os.path.join(setup_dir, p), os.path.join(setup_dir, os.path.basename(p))]
    for c in cands:
        if os.path.exists(c):
            return json.load(open(c)), c
    return DEFAULT_CALIB, "default (HBV-W202012HD, 11 Nov 2026)"


def look_at(eye, fwd, up):
    """Column-major 4x4 view matrix (as pybullet.computeViewMatrix / gluLookAt) as a flat list."""
    f = np.asarray(fwd, float) / np.linalg.norm(fwd)
    s = np.cross(f, up)
    s /= np.linalg.norm(s)
    u = np.cross(s, f)
    M = np.eye(4)
    M[0, :3], M[1, :3], M[2, :3] = s, u, -f
    M[:3, 3] = -M[:3, :3] @ np.asarray(eye, float)
    return M.T.reshape(-1).tolist()


def frustum(K, w, h, near=NEAR_M, far=FAR_M):
    """Column-major OpenGL projection of a pinhole camera K (OpenCV pixels: centre of pixel 0 at 0, v down) for a
    w x h image; the half-pixel shift puts OpenCV pixel (u, v) at the centre of rendered pixel (u, v)."""
    fx, fy, cx, cy = K[0][0], K[1][1], K[0][2] + 0.5, K[1][2] + 0.5
    l, r = -cx / fx * near, (w - cx) / fx * near
    t, b = cy / fy * near, -(h - cy) / fy * near
    P = np.zeros((4, 4))
    P[0, 0], P[0, 2] = 2 * near / (r - l), (r + l) / (r - l)
    P[1, 1], P[1, 2] = 2 * near / (t - b), (t + b) / (t - b)
    P[2, 2], P[2, 3] = -(far + near) / (far - near), -2 * far * near / (far - near)
    P[3, 2] = -1.0
    return P.T.reshape(-1).tolist()


class WristView:
    def __init__(self, setup_dir, size=DEFAULT_SIZE, distort=True):
        self.T_cam = wrist_camera.load_mount(setup_dir)
        if self.T_cam is None:
            raise SystemExit(f"{setup_dir}: no wrist_mount.json, the wrist camera cannot be rendered")
        calib, self.calib_source = load_calib(setup_dir)
        W0, H0 = calib["image_size"]
        self.w, self.h = int(size[0]), int(size[1])
        sx, sy = self.w / W0, self.h / H0
        K = np.asarray(calib["K"], float)
        self.K = np.array([[K[0, 0] * sx, 0, K[0, 2] * sx], [0, K[1, 1] * sy, K[1, 2] * sy], [0, 0, 1]])
        self.dist = np.asarray(calib.get("dist", [0, 0, 0, 0, 0]), float) if distort else np.zeros(5)
        self.hfov_deg = math.degrees(2 * math.atan(self.w / 2 / self.K[0, 0]))
        self.vfov_deg = math.degrees(2 * math.atan(self.h / 2 / self.K[1, 1]))
        self._maps()

    def _maps(self):
        """Canvas (pinhole, wider) and the resampling maps distorted output pixel -> canvas pixel."""
        if not np.any(self.dist):
            self.mx = self.my = 0
            self.Kc, self.map = self.K, None
            return
        uu, vv = np.meshgrid(np.arange(self.w, dtype=np.float32), np.arange(self.h, dtype=np.float32))
        pts = np.stack([uu.ravel(), vv.ravel()], 1).reshape(-1, 1, 2)
        und = cv2.undistortPoints(pts, self.K, self.dist).reshape(-1, 2)        # normalised pinhole coordinates
        fx, fy, cx, cy = self.K[0, 0], self.K[1, 1], self.K[0, 2], self.K[1, 2]
        px, py = und[:, 0] * fx + cx, und[:, 1] * fy + cy
        self.mx = int(math.ceil(max(0.0, -px.min(), px.max() - (self.w - 1)))) + 2
        self.my = int(math.ceil(max(0.0, -py.min(), py.max() - (self.h - 1)))) + 2
        self.Kc = np.array([[fx, 0, cx + self.mx], [0, fy, cy + self.my], [0, 0, 1]])
        self.map = ((px + self.mx).reshape(self.h, self.w).astype(np.float32),
                    (py + self.my).reshape(self.h, self.w).astype(np.float32))

    def pose(self, env):
        """Optical centre, view direction and image up in the world, from the physical gripper_link."""
        s = env.pb.getLinkState(env.robot, env.g_link, computeForwardKinematics=True)
        p, R = np.array(s[4]), np.array(env.pb.getMatrixFromQuaternion(s[5])).reshape(3, 3)
        Rw = R @ self.T_cam[:3, :3]
        return p + R @ self.T_cam[:3, 3], Rw[:, 2], -Rw[:, 1]

    def matrices(self, env):
        eye, fwd, up = self.pose(env)
        wc, hc = self.w + 2 * self.mx, self.h + 2 * self.my
        return look_at(eye, fwd, up), frustum(self.Kc, wc, hc), (wc, hc)

    def render(self, env):
        import pybullet
        from . import scene_real
        view, proj, (wc, hc) = self.matrices(env)
        c = env.cfg
        renderer = pybullet.ER_TINY_RENDERER if c.renderer == "tiny" and not env.gui else pybullet.ER_BULLET_HARDWARE_OPENGL
        img = env.pb.getCameraImage(wc, hc, view, proj, renderer=renderer, shadow=1,
                                    flags=pybullet.ER_SEGMENTATION_MASK_OBJECT_AND_LINKINDEX, **env.light)
        rgb = np.reshape(np.asarray(img[2], dtype=np.uint8), (hc, wc, 4))[:, :, :3].copy()
        seg = np.reshape(np.asarray(img[4]), (hc, wc)).astype(np.int64)
        body = np.where(seg >= 0, seg & ((1 << 24) - 1), -1)
        link = np.where(seg >= 0, (seg >> 24) - 1, -2)
        depth = np.reshape(np.asarray(img[3], dtype=np.float32), (hc, wc))
        look = getattr(env, "_look", None)
        if look is None:                                  # no real-background stereo pipeline: USB camera model
            out = rgb
            if getattr(env, "cam_pipe", None):
                from . import scene_v7
                out = scene_v7.camera_pipeline(rgb, env.cam_pipe, env.rng)
        else:
            robot = body == env.robot
            fg = robot | np.isin(body, [o["id"] for o in env.objects])
            dark = scene_real.painted_tip_mask(env, robot, link, depth, view, proj)
            if "arm_tint" in look:
                tinted = np.clip(rgb.astype(np.float32) * np.asarray(look["arm_tint"], np.float32), 0, 255)
                rgb = np.where(fg[..., None], tinted, rgb).astype(np.uint8)
            white_parts = robot & ~np.isin(link, getattr(env, "cam_dark_links", ()))
            gain = scene_real.fg_gain(rgb, white_parts, look["white"]) if white_parts.sum() >= 50 \
                else getattr(env, "_wrist_gain", 1.6)
            env._wrist_gain = gain
            if "wrist_gain" not in look:                  # the wrist camera's own exposure and colour, per episode
                look["wrist_gain"] = float(env.rng.uniform(*WRIST_GAIN))
                look["wrist_wb"] = (1 + env.rng.normal(0, 0.03, 3)).tolist()
            look_w = dict(look, gain=look["gain"] * look["wrist_gain"],
                          wb=(np.asarray(look["wb"]) * np.asarray(look["wrist_wb"])).tolist())
            out = scene_real.compose(rgb, fg, rgb, gain, look_w, env.rng, dark)
        if self.map is not None:
            out = cv2.remap(out, self.map[0], self.map[1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        return np.ascontiguousarray(out)

    def describe(self):
        return {"size": [self.w, self.h], "K": self.K.tolist(), "dist": self.dist.tolist(),
                "hfov_deg": self.hfov_deg, "vfov_deg": self.vfov_deg, "calib": self.calib_source,
                "T_cam2gripper": self.T_cam.tolist()}
