#!/usr/bin/env python
"""exp15: report of evaluation/eval_sequence.py's results.json.

  python tools/sequence_report.py outputs/seq_v15a_approach-grasp-lift/results.json \
      [--compare outputs/eval_v15a_approach_dir/results.json]

Sections, as far as the run has the data for them:
  per step      success of every command of the sequence, and given that the previous one succeeded
  repeats       (--repeats > 1) is the approach error noise or bound to the scene: how scenes split by their
                number of successes; the across error (radial, tangential) split into the scatter between repeats
                of a scene and the spread of the scene means; the share of scenes whose MEAN tip lies within 1 cm
  approach x2   (approach followed by approach) transitions ok/fail, across error before and after, second
                result by the first one's across error, how far the second approach moved
  approach->grasp  grasp success by the approach's across error, gap and success; grasp failures by type
                (empty close, object knocked over, board); objects pushed by the approach; lift after the grasp
  --compare     repeat 0 of the approach against the same seeds of an eval_commands.py run (reproducibility)"""
import argparse
import json
import math
from collections import Counter, defaultdict

import numpy as np

ACROSS_BINS = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 1e9]
TILT_KNOCKED = 25.0     # deg, commands.TILT_MAX_DEG
TOL_ACROSS = 1.0        # cm, approach.TOL_XY
TOL_ACROSS_CHAIN = 1.5  # cm, exp15: the across error up to which the v15a policy's grasp did not degrade
ROLL_BINS = [0.0, 10.0, 20.0, 30.0, 45.01]
OPEN_CLEARANCE_CM = 0.8 # commands.OPEN_CLEARANCE: free gap the open jaws need beyond the object


def approach_ok(a, tol=TOL_ACROSS):
    """approach.success with another across tolerance (gap, angle, contacts, closed gripper as before)."""
    return bool(a.get("across_cm", 1e9) <= tol and 0.5 <= a.get("gap_cm", -1) <= 2.5 and a.get("angle_deg", 1e9) <= 15.0
                and not a.get("contact_object") and not a.get("contact_board") and a.get("gripper_pct", 0) <= 15.0)


def shape_of(s):
    t = s["target"]
    return "cube" if t.endswith(("cube", "box", "block")) and "prism" not in t else (
        "hex prism" if "prism" in t else "cylinder" if "cylinder" in t else t.split()[-1])


def pct(a, b):
    return f"{a}/{b} ({100 * a / b:.0f} %)" if b else f"{a}/0"


def bin_label(lo, hi):
    return f"{lo:.1f}-{hi:.1f} cm" if hi < 1e8 else f"> {lo:.1f} cm"


def bins(v):
    for lo, hi in zip(ACROSS_BINS[:-1], ACROSS_BINS[1:]):
        if lo <= v < hi:
            return lo, hi
    return ACROSS_BINS[-2], ACROSS_BINS[-1]


def per_step(seqs, seq):
    print("\n== per step")
    print(f"  {'#':>2s} {'command':9s} {'success':>16s}   {'given previous ok':>18s}")
    for j, c in enumerate(seq):
        x = [s["steps"][j] for s in seqs if len(s["steps"]) > j]
        ok = sum(r["success"] for r in x)
        cond = ""
        if j:
            y = [s["steps"][j] for s in seqs if len(s["steps"]) > j and s["steps"][j - 1]["success"]]
            cond = pct(sum(r["success"] for r in y), len(y))
        print(f"  {j:2d} {c:9s} {pct(ok, len(x)):>16s}   {cond:>18s}")
    print(f"  whole sequence: {pct(sum(s['all_ok'] for s in seqs), len(seqs))}")
    if seq[0] == "approach":
        ok15 = [s for s in seqs if approach_ok(s["steps"][0], TOL_ACROSS_CHAIN)]
        line = f"  approach within {TOL_ACROSS_CHAIN:.1f} cm across (other tests unchanged): {pct(len(ok15), len(seqs))}"
        if len(seq) > 1:
            nxt = [s["steps"][1] for s in ok15 if len(s["steps"]) > 1]
            line += f"; then {seq[1]} {pct(sum(r['success'] for r in nxt), len(nxt))}"
        print(line)


def repeats(seqs):
    by = defaultdict(list)
    for s in seqs:
        a = s["steps"][0]
        if "radial_cm" in a:
            by[(s["split"], s["seed"])].append(a)
    by = {k: v for k, v in by.items() if len(v) > 1}
    if not by:
        return
    n_rep = Counter(len(v) for v in by.values()).most_common(1)[0][0]
    print(f"\n== repeats of the first approach: {len(by)} scenes, {n_rep} runs each (other counts kept)")
    hist = Counter()
    for v in by.values():
        hist[(sum(a["success"] for a in v), len(v))] += 1
    print("  scenes by number of successes:")
    for (k, n), c in sorted(hist.items(), key=lambda t: (t[0][1], t[0][0])):
        print(f"    {k}/{n}: {c:3d} scenes")
    # binomial reference: the same overall rate, independent runs
    p = np.mean([a["success"] for v in by.values() for a in v])
    if n_rep > 1:
        ref = [math.comb(n_rep, k) * p ** k * (1 - p) ** (n_rep - k) * sum(len(v) == n_rep for v in by.values())
               for k in range(n_rep + 1)]
        print(f"  if every scene had the same rate ({100 * p:.0f} %): " + ", ".join(
            f"{k}/{n_rep}: {r:.0f}" for k, r in enumerate(ref)))
    within, means = [], []
    for v in by.values():
        X = np.array([[a["radial_cm"], a["tangential_cm"]] for a in v], float)
        m = X.mean(0)
        means.append(m)
        within.append(((X - m) ** 2).sum(1).sum() / (len(X) - 1))
    means = np.array(means)
    w = float(np.mean(within))                        # within-scene variance (2D, cm^2), unbiased per scene
    b_raw = float((means ** 2).sum(1).mean())         # mean squared distance of scene means from the goal
    b = max(b_raw - w / n_rep, 0.0)                   # minus the part that the finite repeats add
    print("  across error (radial, tangential), cm:")
    print(f"    scatter between repeats of a scene   RMS {math.sqrt(w):.2f}")
    print(f"    scene mean away from the goal        RMS {math.sqrt(b):.2f}  (noise of the mean removed)")
    print(f"    share of the error variance bound to the scene: {100 * b / (b + w):.0f} %")
    d = np.linalg.norm(means, axis=1)
    print(f"    scenes whose mean tip is within {TOL_ACROSS:.0f} cm across: {pct(int((d <= TOL_ACROSS).sum()), len(d))}"
          f"; median distance of the mean {np.median(d):.2f} cm")
    a_sd = [np.std([a["along_cm"] for a in v], ddof=1) for v in by.values()]
    print(f"    along: scatter between repeats RMS {math.sqrt(np.mean(np.square(a_sd))):.2f} cm")
    succ = defaultdict(list)
    for (split, _), v in by.items():
        succ[split].append(np.mean([a["success"] for a in v]))
    print("  per split: " + ", ".join(f"{k} {100 * np.mean(x):.0f} % over {len(x)} scenes" for k, x in succ.items()))


def approach_twice(seqs, j):
    x = [s for s in seqs if len(s["steps"]) > j]
    a1 = [s["steps"][j - 1] for s in x]
    a2 = [s["steps"][j] for s in x]
    print(f"\n== approach (step {j - 1}) followed by approach (step {j}): {len(x)} sequences")
    t = Counter((r1["success"], r2["success"]) for r1, r2 in zip(a1, a2))
    for k1 in (True, False):
        for k2 in (True, False):
            print(f"  first {'ok  ' if k1 else 'fail'} -> second {'ok  ' if k2 else 'fail'}: {t[(k1, k2)]:4d}")
    print(f"  success: first {pct(sum(r['success'] for r in a1), len(a1))}, second "
          f"{pct(sum(r['success'] for r in a2), len(a2))}")
    for name, key in (("across", "across_cm"), ("gap", "gap_cm"), ("angle", "angle_deg")):
        v1 = [r[key] for r in a1 if key in r]
        v2 = [r[key] for r in a2 if key in r]
        if v1 and v2:
            print(f"  {name:6s} median first {np.median(v1):5.2f}, second {np.median(v2):5.2f}")
    print("  second result by the first one's across error:")
    g = defaultdict(list)
    for r1, r2 in zip(a1, a2):
        if "across_cm" in r1:
            g[bins(r1["across_cm"])].append((r1, r2))
    for (lo, hi), v in sorted(g.items()):
        print(f"    first {bin_label(lo, hi):12s} n {len(v):3d}: second ok {pct(sum(r2['success'] for _, r2 in v), len(v)):>14s},"
              f" median across {np.median([r2['across_cm'] for _, r2 in v]):.2f} cm,"
              f" moved {np.median([math.hypot(r2['lateral_cm'], r2['dz_cm']) for _, r2 in v]):.1f} cm,"
              f" behaviour {Counter(r2['behaviour'] for _, r2 in v).most_common(2)}")
    improved = sum(r2["across_cm"] < r1["across_cm"] for r1, r2 in zip(a1, a2) if "across_cm" in r1)
    print(f"  second closer across than the first: {pct(improved, len(a1))}")
    pushed = sum(r2.get("contact_object", False) for r2 in a2)
    print(f"  second approach touched the object: {pct(pushed, len(a2))}")


def grasp_type(g):
    if g["success"]:
        return "ok"
    if g.get("object_tilt_end_deg", 0) > TILT_KNOCKED or g.get("object_tilt_deg", 0) > TILT_KNOCKED:
        return "knocked over"
    if g.get("contact_board") or g.get("board_contact"):
        return "board contact"
    if g.get("holding"):
        return "held, other"         # e.g. gripper fully closed reading, tilt within limits
    return "empty close" if g.get("behaviour") == "close" else f"no close ({g.get('behaviour')})"


def approach_grasp(seqs, j):
    x = [s for s in seqs if len(s["steps"]) > j]
    a = [s["steps"][j - 1] for s in x]
    g = [s["steps"][j] for s in x]
    print(f"\n== approach (step {j - 1}) -> grasp (step {j}): {len(x)} sequences")
    for ok in (True, False):
        y = [gg for aa, gg in zip(a, g) if aa["success"] == ok]
        print(f"  approach {'ok  ' if ok else 'fail'}: grasp {pct(sum(r['success'] for r in y), len(y))}")
    for tol in (TOL_ACROSS, TOL_ACROSS_CHAIN):
        y = [(aa, gg) for aa, gg in zip(a, g) if approach_ok(aa, tol)]
        z = [(aa, gg) for aa, gg in zip(a, g) if not approach_ok(aa, tol)]
        print(f"  approach tolerance {tol:.1f} cm: ok {len(y)} -> grasp {pct(sum(gg['success'] for _, gg in y), len(y))};"
              f" not ok {len(z)} -> grasp {pct(sum(gg['success'] for _, gg in z), len(z))}")
    print("  grasp by the approach's across error:")
    by = defaultdict(list)
    for aa, gg in zip(a, g):
        if "across_cm" in aa:
            by[bins(aa["across_cm"])].append((aa, gg))
    for (lo, hi), v in sorted(by.items()):
        types = Counter(grasp_type(gg) for _, gg in v if not gg["success"])
        print(f"    {bin_label(lo, hi):12s} n {len(v):3d}: grasp {pct(sum(gg['success'] for _, gg in v), len(v)):>14s}"
              f"  failures {dict(types)}")
    print("  grasp by the approach's gap (tip to surface along the pointing direction):")
    gb = defaultdict(list)
    for aa, gg in zip(a, g):
        if "gap_cm" in aa:
            gb[min(int(aa["gap_cm"] / 0.5), 6)].append(gg)
    for k, v in sorted(gb.items()):
        lab = f"{0.5 * k:.1f}-{0.5 * k + 0.5:.1f} cm" if k < 6 else "> 3.0 cm"
        print(f"    {lab:12s} n {len(v):3d}: grasp {pct(sum(r['success'] for r in v), len(v))}")
    print("  grasp failures by type: " + str(dict(Counter(grasp_type(r) for r in g if not r["success"]))))
    pushed = [aa for aa in a if aa.get("object_moved_cm", 0) > 0.3]
    print(f"  approach moved the object > 3 mm: {pct(len(pushed), len(a))}"
          f" (grasp after it {pct(sum(gg['success'] for aa, gg in zip(a, g) if aa.get('object_moved_cm', 0) > 0.3), len(pushed))})")
    for side in ("radial_cm", "tangential_cm", "along_cm"):
        ok = [aa[side] for aa, gg in zip(a, g) if side in aa and gg["success"]]
        bad = [aa[side] for aa, gg in zip(a, g) if side in aa and not gg["success"]]
        if ok and bad:
            print(f"  approach {side:14s} median |.| when grasp ok {np.median(np.abs(ok)):.2f}, failed "
                  f"{np.median(np.abs(bad)):.2f};  mean ok {np.mean(ok):+.2f}, failed {np.mean(bad):+.2f}")
    if len(x[0]["steps"]) > j + 1:
        nxt = [s["steps"][j + 1] for s in x if len(s["steps"]) > j + 1]
        c = nxt[0]["command"] if nxt else "-"
        y = [s["steps"][j + 1] for s in x if len(s["steps"]) > j + 1 and s["steps"][j]["success"]]
        z = [s["steps"][j + 1] for s in x if len(s["steps"]) > j + 1 and not s["steps"][j]["success"]]
        print(f"  {c} after a successful grasp: {pct(sum(r['success'] for r in y), len(y))};"
              f" after a failed grasp: {pct(sum(r['success'] for r in z), len(z))}")


def roll_section(seqs, j):
    """exp15: the wrist roll at the start of the grasp (= end of the approach) against the object's faces."""
    x = [s for s in seqs if len(s["steps"]) > j and s["steps"][j].get("roll_start")]
    if not x:
        print("\n== wrist roll: no roll_start in the records (re-run with the exp15 roll log)")
        return
    print(f"\n== wrist roll at the start of the grasp (step {j}), jaws' closing axis against the nearest face normal")
    by = defaultdict(list)
    for s in x:
        by[shape_of(s)].append(s)
    for sh, v in sorted(by.items()):
        r = [s["steps"][j]["roll_start"] for s in v]
        e = [abs(q["roll_err_deg"]) for q in r if q.get("roll_err_deg") is not None]
        span = [q["span_cm"] for q in r]
        face = [q["face_span_cm"] for q in r]
        jaw = [q["jaw_max_cm"] for q in r if "jaw_max_cm" in q]
        tight = sum(q["span_cm"] + OPEN_CLEARANCE_CM > q.get("jaw_max_cm", 1e9) for q in r)
        msg = (f"  {sh:10s} n {len(v):3d}: span along the jaws median {np.median(span):.2f} cm (between faces "
               f"{np.median(face):.2f}, max {np.max(span):.2f}); jaw gap max {np.max(jaw) if jaw else float('nan'):.2f} cm;"
               f" span + {OPEN_CLEARANCE_CM} cm over the widest gap: {tight}")
        if e:
            msg += (f"\n  {'':10s}        |roll error| median {np.median(e):.1f} deg, > 15 deg {sum(v_ > 15 for v_ in e)},"
                    f" > 30 deg {sum(v_ > 30 for v_ in e)}")
        print(msg)
    print(f"  grasp by |roll error| (approaches within {TOL_ACROSS_CHAIN:.1f} cm across):")
    for sh, v in sorted(by.items()):
        rows = [s for s in v if s["steps"][j]["roll_start"].get("roll_err_deg") is not None
                and s["steps"][j - 1].get("across_cm", 1e9) <= TOL_ACROSS_CHAIN]
        if not rows:
            continue
        cells = []
        for lo, hi in zip(ROLL_BINS[:-1], ROLL_BINS[1:]):
            y = [s for s in rows if lo <= abs(s["steps"][j]["roll_start"]["roll_err_deg"]) < hi]
            if y:
                turn = np.median([abs(s["steps"][j]["state_end"][4] - s["steps"][j]["state_start"][4]) for s in y
                                  if "state_end" in s["steps"][j]])
                cells.append(f"{lo:.0f}-{min(hi, 45):.0f} deg {sum(s['steps'][j]['success'] for s in y)}/{len(y)}"
                             f" (wrist turn {turn:.0f})")
        print(f"    {sh:10s} " + ";  ".join(cells))
    print("  grasp failures by the span along the jaws at the start (all shapes):")
    for lab, f in (("span within 0.3 cm of the face span", lambda q: q["span_cm"] - q["face_span_cm"] <= 0.3),
                   ("span wider by > 0.3 cm", lambda q: q["span_cm"] - q["face_span_cm"] > 0.3)):
        y = [s for s in x if f(s["steps"][j]["roll_start"])]
        print(f"    {lab:38s} grasp {pct(sum(s['steps'][j]['success'] for s in y), len(y))}")
    gm = defaultdict(lambda: ([], []))
    for s in x:
        g = s["steps"][j]
        if "gripper_max" in g:
            gm[shape_of(s)][0 if g["success"] else 1].append(g["gripper_max"])
    if gm:
        print("  widest gripper opening during the grasp (%), median ok / failed: " + ", ".join(
            f"{sh} {np.median(o) if o else float('nan'):.0f} / {np.median(f) if f else float('nan'):.0f}"
            for sh, (o, f) in sorted(gm.items())))


def approach_roll(seqs):
    """Roll error at the end of the first approach, per shape (also for approach-only runs)."""
    by = defaultdict(list)
    for s in seqs:
        a = s["steps"][0]
        if a.get("roll_err_deg") is not None:
            by[shape_of(s)].append(a)
    if not by:
        return
    print("\n== wrist roll at the end of the first approach (|roll error|, deg)")
    for sh, v in sorted(by.items()):
        e = np.abs([a["roll_err_deg"] for a in v])
        ok = np.abs([a["roll_err_deg"] for a in v if a["success"]])
        print(f"  {sh:10s} n {len(v):3d}: median {np.median(e):.1f}, 90 % below {np.percentile(e, 90):.1f},"
              f" > 15: {int((e > 15).sum())}, > 30: {int((e > 30).sum())}; successful approaches median "
              f"{np.median(ok) if len(ok) else float('nan'):.1f}")


def compare(seqs, path):
    ref = {(e.get("split"), e["seed"]): e for e in json.load(open(path))["episodes"] if e["command"] == "approach"}
    pairs = [(s["steps"][0], ref[(s["split"], s["seed"])]) for s in seqs
             if s["repeat"] == 0 and (s["split"], s["seed"]) in ref]
    if not pairs:
        print(f"\n== compare: no common seeds with {path}")
        return
    d = [abs(a["across_cm"] - b["across_cm"]) for a, b in pairs if "across_cm" in a and "across_cm" in b]
    same = sum(a["success"] == b["success"] for a, b in pairs)
    print(f"\n== repeat 0 against {path}: {len(pairs)} common scenes; same outcome {pct(same, len(pairs))};"
          f" |across difference| median {np.median(d):.3f}, max {np.max(d):.3f} cm")


def report(data, compare_path=None):
    seqs = data["sequences"]
    seq = data["meta"]["sequence"]
    print(f"\n### {data['meta']['policy']}: {' -> '.join(seq)}, {len(seqs)} sequences, "
          f"{data['meta']['repeats']} run(s) per scene")
    for split in sorted({s["split"] for s in seqs}):
        x = [s for s in seqs if s["split"] == split]
        print(f"\n--- split {split}")
        per_step(x, seq)
    print("\n--- all splits")
    per_step(seqs, seq)
    if seq[0] == "approach":
        approach_roll(seqs)
    if data["meta"]["repeats"] > 1:
        repeats(seqs)
    for j in range(1, len(seq)):
        if seq[j - 1] == "approach" and seq[j] == "approach":
            approach_twice(seqs, j)
        if seq[j - 1] == "approach" and seq[j] == "grasp":
            approach_grasp(seqs, j)
            roll_section(seqs, j)
    if compare_path:
        compare(seqs, compare_path)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("results")
    p.add_argument("--compare", default="")
    a = p.parse_args()
    report(json.load(open(a.results)), a.compare or None)


if __name__ == "__main__":
    main()
