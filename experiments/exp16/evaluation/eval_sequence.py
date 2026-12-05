"""
exp15: closed-loop evaluation of a SEQUENCE of commands issued one after another to the policy, each from wherever
the previous one left the arm and the object (no expert in between, no reset).

    # 1) the same scene several times with different sampling noise: is the approach error noise or scene-bound?
    python evaluation/eval_sequence.py --setup setups/<name> --policy <ckpt> --sequence approach --repeats 5 \
        --splits T1 --scenes 60 --results outputs/seq_v15a_approach_x5/results.json
    # 2) approach twice: does a second approach from where the first stopped correct the first one?
    python evaluation/eval_sequence.py ... --sequence approach,approach
    # 3) approach -> grasp -> lift: how the approach error carries over into the grasp
    python evaluation/eval_sequence.py ... --sequence approach,grasp,lift --held-out $DATA/<dataset>/eval_seeds.json

A scene is prepared as the approach episodes of eval_commands.py (same seeds, start poses, prompts), so repeat 0
of `--sequence approach` reproduces the approach evaluation of eval_commands.py (up to GPU non-determinism).
Every command runs for its --max-steps and is judged by commands.evaluate, as in eval_commands.py; a failed command
does not stop the sequence (the next one is still issued: that is what is measured). The prompt of the first
approach is the scene's; a later approach repeats it; grasp / lift / ... get commands.instruction, from their own
random stream (the same for every repeat).

Repeat k, command j of a scene uses the policy noise seed  seed + 100003 k + 1009 j  (k = j = 0: the scene seed,
as in eval_commands.py). --policy expert plans every later command from the expert's nominal state (a baseline
for the chain itself).

The report (tools/sequence_report.py) is printed at the end and can be re-run on the results file.
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))
import approach as ap  # noqa: E402
import commands as cm  # noqa: E402
import common  # noqa: E402
from evaluation.eval_commands import (MAX_STEPS, NEW_SEED_BASE, ExpertCommand, prepare,  # noqa: E402
                                      run)

NOISE_REPEAT, NOISE_STEP = 100_003, 1_009


def object_pose(env, obj):
    pos, _ = env.pb.getBasePositionAndOrientation(obj["id"])
    return np.asarray(pos, float)


def run_sequence(env, policy, expert, seed, k, sequence, max_steps, rest, ws, args, frames):
    """One scene, repeat k: the commands of `sequence` one after another. None if the scene has no valid start."""
    prep = prepare(env, expert, "approach", seed, rest, ws, args)
    if prep is None:
        return None
    if isinstance(policy, ExpertCommand):
        policy.expert = expert
    target = env.objects[0]
    steps = []
    for j, command in enumerate(sequence):
        if j == 0:
            p = prep
        else:
            if isinstance(policy, ExpertCommand) and not expert.plan(command, target, prefix=False):
                steps.append({"command": command, "step": j, "success": False, "planned": False})
                break
            held = cm.holding(env, target)
            if command == "approach":
                task = prep["task"]
            else:
                task = cm.instruction(env, command, held, np.random.default_rng([seed, 14, 3, j]))
            p = {"variant": "sequence", "start": prep["start"], "first": False, "task": task,
                 "start_info": {"tip": ap.tip_world(env).tolist(), "holding": held}}
        obj0 = object_pose(env, target)
        r = run(env, policy, expert, command, seed, p, max_steps[command], frames,
                noise_seed=seed + NOISE_REPEAT * k + NOISE_STEP * j)
        if r is None:
            return None
        obj1 = object_pose(env, target)
        r.update({"step": j, "planned": True, "holding_start": bool(p["start_info"]["holding"]),
                  "object_moved_cm": float(100 * np.linalg.norm(obj1[:2] - obj0[:2])),
                  "object_tilt_end_deg": float(cm.object_tilt_deg(env, target))})
        r.pop("contacts", None)          # the per-link log is in eval_commands.py's results; keep this file small
        steps.append(r)
    return {"seed": seed, "repeat": k, "start": prep["start"], "task": prep["task"],
            "target": target["descr"], "sequence": list(sequence), "steps": steps,
            "all_ok": bool(len(steps) == len(sequence) and all(s["success"] for s in steps))}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--setup", required=True)
    p.add_argument("--policy", required=True, help='"expert" or a LeRobot checkpoint (pretrained_model folder)')
    p.add_argument("--sequence", default="approach,grasp,lift", help="commands issued one after another")
    p.add_argument("--repeats", type=int, default=1, help="runs of every scene, each with its own policy noise")
    p.add_argument("--scenes", type=int, default=30, help="new scenes per split")
    p.add_argument("--splits", default="T0,T1")
    p.add_argument("--held-out", default="", help="eval_seeds.json of the exported dataset: its approach seeds (T1)")
    p.add_argument("--max-steps", default=MAX_STEPS)
    p.add_argument("--n-action-steps", type=int, default=50)
    p.add_argument("--camera-map", default="left:observation.images.camera1,right:observation.images.camera2")
    p.add_argument("--wrist-camera", action="store_true",
                   help="exp16: render the wrist camera and give it to the policy (as observation.images.camera3 "
                        "unless --camera-map maps wrist); for policies trained with the wrist camera only")
    p.add_argument("--wrist-size", default="640x360")
    p.add_argument("--random-start", type=float, default=0.5)
    p.add_argument("--near-start", type=float, default=0.12)
    p.add_argument("--objects", default="1,1")
    p.add_argument("--white-weight", type=float, default=1 / 6)
    p.add_argument("--weights", default="full=0.5,colour=0.25,shape=0.25")
    p.add_argument("--shapes", default="")
    p.add_argument("--rest", default="")
    p.add_argument("--tip-paint-mm", type=float, default=20.0)
    p.add_argument("--sim", default="v14", choices=["v11", "v14"])
    p.add_argument("--no-roll-align", action="store_true")
    p.add_argument("--rough-preset", default="v15b", choices=["v15a", "v15b"],
                   help="ranges of the rough approach before a grasp (approach.ROUGH_PRESETS)")
    p.add_argument("--device", default="cuda")
    p.add_argument("--results", required=True)
    p.add_argument("--videos", default="")
    p.add_argument("--n-videos", type=int, default=3, help="per split: this many full successes and failures")
    p.add_argument("--compare", default="", help="results.json of eval_commands.py: repeat 0 against it")
    args = p.parse_args()
    ap.set_rough_preset(args.rough_preset)

    sequence = [c for c in args.sequence.split(",") if c]
    if not sequence or sequence[0] != "approach":
        raise SystemExit("--sequence must start with approach (the scene is prepared as an approach episode)")
    bad = [c for c in sequence if c not in cm.COMMANDS]
    if bad:
        raise SystemExit(f"unknown commands {bad}")
    max_steps = {c: int(v) for c, v in (kv.split("=") for kv in args.max_steps.split(","))}
    cell = common.cell_config(args.setup)
    rest = ap.rest_pose(args.setup, [float(v) for v in args.rest.split(",")] if args.rest else None)
    tk = ap.task_kwargs(args.objects, args.white_weight, args.weights, args.shapes)
    ws = ap.load_workspace(args.setup) if args.random_start > 0 else (None, None)
    runs = [(s, float(s[1:]), [NEW_SEED_BASE + i for i in range(args.scenes)]) for s in args.splits.split(",") if s]
    if args.held_out:
        eps = json.load(open(args.held_out)).get("episodes") or []
        runs.append(("held_out", 1.0, [e["seed"] for e in eps if e.get("command") == "approach"]))
    if args.videos:
        os.makedirs(args.videos, exist_ok=True)
    policy, records = None, []
    for split, scale, seeds in runs:
        env = common.make_env(scale, cell=cell, task_kwargs=tk, tip_paint_mm=args.tip_paint_mm, sim=args.sim,
                              wrist_view=args.wrist_camera, wrist_size=[int(v) for v in args.wrist_size.split("x")])
        expert = cm.ChainExpert(env, None, ap.ready_pose(env), long_hold_p=0.0, align_roll=not args.no_roll_align)
        if args.policy == "expert":
            policy = ExpertCommand(expert)
        elif policy is None:
            from evaluation.eval_approach import LeRobotPolicy
            cmap = dict(item.split(":", 1) for item in args.camera_map.split(",") if item)
            if args.wrist_camera:                     # exp16: the wrist image goes to the third camera input
                cmap.setdefault("wrist", "observation.images.camera3")
            policy = LeRobotPolicy(args.policy, cmap, args.device, args.n_action_steps or None)
        n_vid = {True: 0, False: 0}
        n = len(seeds) * args.repeats
        for i, seed in enumerate(seeds):
            for k in range(args.repeats):
                want = args.videos and min(n_vid.values()) < args.n_videos
                frames = [] if want else None
                rec = run_sequence(env, policy, expert, seed, k, sequence, max_steps, rest, ws, args, frames)
                idx = i * args.repeats + k + 1
                if rec is None:
                    print(f"[{split} {idx}/{n}] seed {seed}: no valid start, skipped")
                    break
                rec["split"] = split
                records.append(rec)
                marks = " ".join(f"{s['command']}:{'ok' if s['success'] else 'FAIL'}" for s in rec["steps"])
                a0 = rec["steps"][0]
                print(f"[{split} {idx}/{n}] seed {seed} r{k}: {marks} | approach across {a0.get('across_cm', float('nan')):.2f}"
                      f" cm | '{rec['task']}'", flush=True)
                if frames and n_vid[rec["all_ok"]] < args.n_videos:
                    n_vid[rec["all_ok"]] += 1
                    tag = "-".join("ok" if s["success"] else "fail" for s in rec["steps"])
                    out = os.path.join(args.videos, f"{split}_{'-'.join(sequence)}_{seed}_r{k}_{tag}.mp4")
                    hh, ww = frames[0].shape[:2]
                    vw = cv2.VideoWriter(out, cv2.VideoWriter_fourcc(*"mp4v"), env.cfg.control_hz, (ww, hh))
                    for f in frames:
                        vw.write(cv2.cvtColor(f, cv2.COLOR_RGB2BGR))
                    vw.release()
        env.close()
    os.makedirs(os.path.dirname(os.path.abspath(args.results)), exist_ok=True)
    meta = {"policy": args.policy, "sequence": sequence, "repeats": args.repeats,
            "n_action_steps": args.n_action_steps, "max_steps": max_steps}
    json.dump({"meta": meta, "sequences": records}, open(args.results, "w"), indent=1, default=float)
    print("wrote", args.results)
    import sequence_report
    sequence_report.report({"meta": meta, "sequences": records}, args.compare or None)


if __name__ == "__main__":
    main()
