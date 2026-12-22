# AutoRobot v6 — F3 Continuous Sokoban (Procedural Baseline)

F3 adds a separate continuous Sokoban simulated environment and hierarchical procedural baseline in new `f3_*` modules/configs/scripts/tests. Frozen F1/F1.1/F2/F2-R sources, protocols and outputs were preserved read-only. See `output/F3/REPORT.md` for full results, interpretation and resource accounting.

## Environment / preflight

```bash
cd ~/polygon/autorobot_v6
source scripts/env.sh
source /home/inkoziev/anaconda3/etc/profile.d/conda.sh
conda activate env_isaaclab
python scripts/f3_campaign.py status
```

`status` verifies frozen hashes/configs, prints F2/F2-R prior GPU usage, F3 budget/usage, completed episodes and pending predeclared scenes. GPU is selected by physical UUID (RTX 5080); RTX 3090 is never used.

## CPU tests / reproducible planner-only tests

```bash
python scripts/f3_run_tests.py                    # frozen F2/F2-R + new F3 CPU tests -> output/F3/tests/
python scripts/f3_campaign.py planner-test        # F3 tests only (includes idealized planner-only CPU transitions; not physical)
```

The idealized planner-only transitions in `tests/test_f3_baseline.py` are nonphysical hypothetical CPU tests and must never be reported as solved physical episodes. Results: 51/51 total CPU tests (15 new F3), planner-only 15/15.

## Predeclare scenes and run physical episodes

```bash
python scripts/f3_campaign.py predeclare          # generate screened scene registry (seeds 600/610/611/612/700/701)
python scripts/f3_campaign.py smoke               # bounded 8 s engine/contact/telemetry smoke (no video)
python scripts/f3_campaign.py resume              # resumable predeclared stage/full plan, one worker at a time, budget guarded
```

Run a specific predeclared or custom seeded scene:

```bash
python scripts/f3_campaign.py run-scene --scene full_demo --video fixed --max-duration-s 600
python scripts/f3_campaign.py run-scene --scene full_random_1 --video fixed --max-duration-s 600
python scripts/f3_campaign.py run-scene --scene stage1_single_crate_straight --video fixed --max-duration-s 90
# new independently generated randomized full layout with a specific seed:
python scripts/f3_campaign.py run-scene --scene random --seed 702 --video fixed --max-duration-s 600
```

Completed episode directories are skipped by the worker; interrupted physics episodes can be rerun as a separate attempt with a new `--episode-id/--out-rel` (never continued from invented state). Every attempt is preserved and classified.

## Summaries, plots, videos

```bash
python scripts/f3_summarize.py                    # results.csv/json, plots/, best/best_record.json
python scripts/f3_verify_videos.py                # copy episode videos + manifest/verification
```

## Available results (see REPORT.md)

- Stage 1 one-crate straight 2.5 m: solved 1/1 (`output/F3/videos/f3_stage1_seed610_attempt2_fixed.mp4`).
- Stage 2 L-route: not solved (best 1/2 segments completed; near-crate direction-change restaging limitation).
- Stage 3 two crates: screened/CPU-tested, not physically executed (budget prioritized to full scenes).
- Full fixed demo seed 600: 7 attempts preserved; best complete terminal 1/5 independently verified parked, 0 safety (`output/F3/videos/f3_full_demo_seed600_attempt5_fixed.mp4`, also `attempt2`), `DEAD_END_SUSPECTED` at next-crate navigation blockage. No 5-crate solution.
- Full randomized seed 700: one recorded attempt, 0/5, safety failure during restaging (`output/F3/videos/f3_full_random1_seed700_fixed.mp4`). Full 5-crate solved: 0.
- 16/16 videos verified `all_ok=true`; F3 GPU used 0.232312 h of 0.416106 h (0.183794 h unused); cumulative F2+F2R+F3 1.816206/2.0 h. No training/SFT/paid API from simulator.
