"""
Check of the exp16 wrist camera image before recording a dataset with it.

    python tools/check_wrist_v16.py --setup setups/2026-11_12v_stereo28mm_wrist --out outputs/check_wrist_v16
    # with a real wrist frame for comparison (any frame of capture_wrist_stream.py at 1280x720):
    python tools/check_wrist_v16.py --setup ... --real-wrist wrist_frame.png

For --scenes scenes it plays the expert's approach and grasp as the recorder does (same seeds, starts, chains)
and writes into --out:
  sheet_<seed>.png    rows: approach start, approach end, grasp half-way, grasp end;
                      columns: left | right | wrist (the wrist image at the pair's height)
  wrist_<seed>.png    the wrist image at the end of the approach, full size
  real_vs_sim.png     (with --real-wrist) the real frame next to a simulated one, both at the wrist size
and prints:
  * the wrist camera's intrinsics (size, field of view, where the calibration came from) and its pose:
    distance of the optical centre from the grasp point, angle of the view against the gripper axis;
  * per scene, at the end of the approach: where the target's centre projects in the wrist image (pixels, and
    whether it is inside), and the jaws' share of the image;
  * render time per step with and without the wrist camera (the recording gets slower by about that ratio).
What to look for in the sheets: the jaws in the lower part of the wrist image as on the real arm, the object
between them at the end of the approach, the image right side up (the board below, the backdrop above), the
painted black jaw tips. If the image is upside down or mirrored, wrist_mount.json's R_cam2gripper is not in the
OpenCV convention (x right, y down, z forward).
Runs in the simulator environment (PyBullet), no model needed.
"""
import argparse
import math
import os
import sys
import time

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "simulator"))
import approach as ap  # noqa: E402
import commands as cm  # noqa: E402
import common  # noqa: E402


def panel(images, h):
    out = []
    for k in ("left", "right", "wrist"):
        im = images[k]
        out.append(im if im.shape[0] == h else cv2.resize(im, (round(im.shape[1] * h / im.shape[0]), h)))
    return np.hstack(out)


def label(img, text):
    img = img.copy()
    cv2.putText(img, text, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(img, text, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    return img


def project(wv, env, X):
    """Wrist pixel (OpenCV convention, distorted) of a world point, or None behind the camera."""
    eye, fwd, up = wv.pose(env)
    right = np.cross(fwd, up)
    d = np.asarray(X, float) - eye
    Xc = np.array([d @ right, -(d @ up), d @ fwd])
    if Xc[2] <= 1e-4:
        return None
    p, _ = cv2.projectPoints(Xc.reshape(1, 1, 3), np.zeros(3), np.zeros(3), wv.K, wv.dist)
    return p.ravel()


def jaw_share(env, wv):
    import pybullet
    view, proj, (wc, hc) = wv.matrices(env)
    img = env.pb.getCameraImage(wc, hc, view, proj, renderer=pybullet.ER_BULLET_HARDWARE_OPENGL,
                                flags=pybullet.ER_SEGMENTATION_MASK_OBJECT_AND_LINKINDEX)
    seg = np.reshape(np.asarray(img[4]), (hc, wc)).astype(np.int64)
    body = np.where(seg >= 0, seg & ((1 << 24) - 1), -1)
    link = np.where(seg >= 0, (seg >> 24) - 1, -2)
    jaws = (body == env.robot) & np.isin(link, [env.g_link, env.jaw_link])
    obj = np.isin(body, [o["id"] for o in env.objects])
    return float(jaws.mean()), float(obj.mean())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--setup", required=True)
    p.add_argument("--out", default="outputs/check_wrist_v16")
    p.add_argument("--scenes", type=int, default=4)
    p.add_argument("--seed", type=int, default=1600)
    p.add_argument("--wrist-size", default="640x360")
    p.add_argument("--real-wrist", default="", help="a real wrist camera frame (any size, 16:9)")
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)
    from dataset.record_commands import play
    cell = common.cell_config(args.setup)
    size = [int(v) for v in args.wrist_size.split("x")]
    env = common.make_env(1.0, cell=cell, task_kwargs=ap.task_kwargs("1,1", 1 / 6, "full=0.5,colour=0.25,shape=0.25", ""),
                          sim="v14", wrist_view=True, wrist_size=size)
    wv = env.wrist_view
    d = wv.describe()
    print(f"wrist camera: {d['size'][0]}x{d['size'][1]}, hfov {d['hfov_deg']:.1f} deg, vfov {d['vfov_deg']:.1f} deg, "
          f"k1 {d['dist'][0]:+.3f} k2 {d['dist'][1]:+.3f}; calibration: {d['calib']}")
    gl = np.asarray(common.grasp_local(env), float)
    T = wv.T_cam
    ang = math.degrees(math.acos(np.clip(T[:3, 2] @ env.kin.approach_local / np.linalg.norm(env.kin.approach_local), -1, 1)))
    print(f"optical centre {100 * np.linalg.norm(T[:3, 3] - gl):.1f} cm from the grasp point; view {ang:.1f} deg "
          f"from the gripper axis")
    rest = ap.rest_pose(args.setup)
    ws, ws_off = ap.load_workspace(args.setup)
    expert = cm.ChainExpert(env, None, ap.ready_pose(env), long_hold_p=0.0, align_roll=True)
    done, seed = 0, args.seed
    while done < args.scenes and seed < args.seed + 50 * args.scenes:
        s, seed = seed, seed + 1
        try:
            env.reset(seed=s, render=False)
        except RuntimeError:
            continue
        rng = np.random.default_rng([s, 14])
        expert.rng = rng
        obs = ap.start_episode(env, ap.start_kind(s, 0.5, 0.0), rest, ws, ws_off, rng)
        if obs is None:
            continue
        expert.start(obs["state"][:5])
        target = env.objects[0]
        rows, ok = [], True
        tmp = os.path.join(args.out, f".tmp_{s}")
        for cmd in ("approach", "grasp"):
            if not expert.plan(cmd, target, prefix=(cmd == "approach")):
                ok = False
                break
            for cam in ("left", "right", "wrist"):
                os.makedirs(os.path.join(tmp, cmd, cam), exist_ok=True)
            rec, _ = play(env, expert, cmd, os.path.join(tmp, cmd), [cv2.IMWRITE_JPEG_QUALITY, 95])
            n = len(rec["state"])
            picks = (0, n - 1) if cmd == "approach" else (n // 2, n - 1)
            for t, name in zip(picks, ((f"{cmd} start", f"{cmd} end") if cmd == "approach"
                                       else (f"{cmd} half-way", f"{cmd} end"))):
                ims = {c: cv2.imread(os.path.join(tmp, cmd, c, f"{t:06d}.jpg")) for c in ("left", "right", "wrist")}
                rows.append(label(panel(ims, ims["left"].shape[0]), name))
            if cmd == "approach":
                c = project(wv, env, env.object_pose(target["id"])[0])
                inside = c is not None and 0 <= c[0] < wv.w and 0 <= c[1] < wv.h
                jaws, objs = jaw_share(env, wv)
                print(f"seed {s} ({target['descr']}): target centre at "
                      f"{'behind the camera' if c is None else f'({c[0]:.0f}, {c[1]:.0f}) px'}"
                      f"{'' if inside else ' - OUTSIDE the wrist image'}; jaws {100 * jaws:.0f} %, object "
                      f"{100 * objs:.0f} % of the image")
                cv2.imwrite(os.path.join(args.out, f"wrist_{s}.png"),
                            cv2.imread(os.path.join(tmp, cmd, "wrist", f"{n - 1:06d}.jpg")))
        import shutil
        shutil.rmtree(tmp, ignore_errors=True)
        if not ok or len(rows) < 4:
            continue
        cv2.imwrite(os.path.join(args.out, f"sheet_{s}.png"), np.vstack(rows))
        done += 1
    # render cost
    for flag in (False, True):
        wv_saved = env.wrist_view
        env.wrist_view = wv if flag else None
        t0 = time.time()
        for _ in range(10):
            env.observe(render=True)
        print(f"render per step {'with' if flag else 'without'} the wrist camera: {100 * (time.time() - t0):.0f} ms")
        env.wrist_view = wv_saved
    if args.real_wrist:
        real = cv2.resize(cv2.imread(args.real_wrist), (wv.w, wv.h))
        sim = cv2.cvtColor(env.observe(render=True)["images"]["wrist"], cv2.COLOR_RGB2BGR)
        cv2.imwrite(os.path.join(args.out, "real_vs_sim.png"), np.hstack([real, sim]))
    print(f"wrote {done} sheets to {args.out}")
    env.close()


if __name__ == "__main__":
    main()
