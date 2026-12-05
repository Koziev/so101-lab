#!/usr/bin/env bash
# Experiment 16: the five commands of exp14/15 with the WRIST CAMERA as the policy's third image, a new dataset
# recorded from scratch. Run from the repository root.
#   SETUP=setups/2026-11_12v_stereo28mm_wrist ./run_v16.sh check   # wrist camera image: sheets + numbers
#   SETUP=... ./run_v16.sh smoke      # minutes: 2 episodes per command with the wrist camera, preview, export
#   SETUP=... ./run_v16.sh expert     # the expert alone, SCENES per command at T0, with the contact log
#   SETUP=... ./run_v16.sh record     # NUM_PER_COMMAND (approach=500,grasp=500,lift=150,lower=150,release=150),
#                                     # WORKERS (8) shards; left, right and wrist images
#   SETUP=... ./run_v16.sh preview    # videos (left | right | wrist) of 3 recorded episodes per command
#   SETUP=... ./run_v16.sh export     # LeRobot dataset with the three cameras (+ _eval with the held-out seeds)
#   SETUP=... ./run_v16.sh export_nowrist   # control: the same episodes without the wrist camera
#   SETUP=... ./run_v16.sh train      # SmolVLA with three cameras, EPOCHS (5); NOWRIST=1: the control
#   SETUP=... ./run_v16.sh eval       # expert (once) and the checkpoint: SCENES (30) per command at T0, T1 + held-out
#   SETUP=... ./run_v16.sh sequence   # SEQUENCE (approach,grasp,lift) one after another (exp15), REPEATS (1)
# check, smoke, record and preview run in the simulator environment (PyBullet); export, train and eval in the
# LeRobot 0.6 environment (eval also needs PyBullet). Recording resumes: re-run the same command after an interruption.
set -euo pipefail
STAGE=${1:?usage: run_v16.sh check|smoke|expert|record|preview|export|export_nowrist|train|eval|sequence [extra args for the stage script]}
shift
EXTRA=("$@")                 # e.g. ./run_v16.sh eval --n-action-steps 10 (passed on to eval_commands.py)
SETUP=${SETUP:?set SETUP=setups/<name>}
DATA=${DATA:-/media/inkoziev/corpora/tmp/lerobot_datasets}
TAG=${TAG:-v16a}
RAW=${RAW:-$DATA/data_$TAG/raw}
DATASET=${DATASET:-so101_commands_$TAG}
NUM_PER_COMMAND=${NUM_PER_COMMAND:-approach=500,grasp=500,lift=150,lower=150,release=150}
WORKERS=${WORKERS:-8}
SEED=${SEED:-0}             # base seed; shard k starts at SEED + k * SEED_STRIDE
COMMANDS=${COMMANDS:-approach,grasp,lift,lower,release}
EPOCHS=${EPOCHS:-5}
SCENES=${SCENES:-30}
BATCH_SIZE=${BATCH_SIZE:-}  # optional training batch size; empty preserves train_approach.sh default
NOWRIST=${NOWRIST:-0}       # 1: the control without the wrist camera (dataset ${DATASET}_nowrist, model ..._nowrist)
RUN=$TAG; [ "$NOWRIST" = 1 ] && RUN=${TAG}_nowrist
CKPT=${CKPT:-outputs/train/smolvla_commands_$RUN/checkpoints/last/pretrained_model}
WRIST_EVAL=(--wrist-camera); [ "$NOWRIST" = 1 ] && WRIST_EVAL=()
case $TAG in
  v16*) ;;
  *) echo "TAG=$TAG does not look like an exp16 run (left over from an earlier experiment?)."
     echo "Run 'unset TAG RAW DATASET' or set TAG=v16..., or FORCE_TAG=1 to proceed."; [ "${FORCE_TAG:-0}" = 1 ] || exit 1 ;;
esac
echo "run_v16.sh $STAGE: TAG=$TAG RAW=$RAW DATASET=$DATASET NUM_PER_COMMAND=$NUM_PER_COMMAND SEED=$SEED"
ROUGH=${ROUGH_PRESET:-v15b}  # exp15: ranges of the rough approach before a grasp (v15a: across <= 2 cm, roll +-15 deg)
# scenes: one object of the v14 set, equal colour shares; starts and holds as in v12e/v13a
REC_ARGS="--sim v14 --commands $COMMANDS --objects 1,1 --weights full=0.5,colour=0.25,shape=0.25 \
  --white-weight 0.1667 --random-start ${RANDOM_START:-0.5} --near-start ${NEAR_START:-0.12} \
  --long-hold ${LONG_HOLD:-0.4} --rough-preset $ROUGH --wrist-camera --wrist-size ${WRIST_SIZE:-640x360}"

case $STAGE in
  check)
    python tools/check_wrist_v16.py --setup $SETUP --out outputs/check_wrist_v16 ${EXTRA[@]+"${EXTRA[@]}"} ;;
  smoke)
    rm -rf $DATA/smoke_v16
    python dataset/record_commands.py --setup $SETUP --out $DATA/smoke_v16/raw --num-per-command 2 --workers 1 \
        $REC_ARGS
    python dataset/preview_raw.py --raw $DATA/smoke_v16/raw --per-command 2 --out outputs/smoke_v16/preview ;;
  record)
    python dataset/record_commands.py --setup "$SETUP" --out "$RAW" --num-per-command "$NUM_PER_COMMAND" \
        ${ONLY_VARIANT:+--only-variant "$ONLY_VARIANT"} \
        --workers "$WORKERS" --seed "$SEED" $REC_ARGS ;;
  preview)
    python dataset/preview_raw.py --raw $RAW --per-command 3 --out outputs/preview_$TAG ;;
  export)
    # v16b defaults to combining its new raw batch with v16a.
    # For other tags, export only RAW unless RAW_SOURCES is explicitly set.
    # RAW_SOURCES is a comma-separated list of raw directories.
    if [ -z "${RAW_SOURCES+x}" ]; then
      if [ "$TAG" = "v16b" ]; then
        RAW_SOURCES="$DATA/data_v16a/raw,$RAW"
      else
        RAW_SOURCES="$RAW"
      fi
    fi
    COMBINED_RAW=${COMBINED_RAW:-"$DATA/data_${TAG}_combined/raw"}
    python - "$COMBINED_RAW" "$RAW_SOURCES" <<'PY'
import glob
import json
import os
import shutil
import sys

combined, sources_spec = sys.argv[1:3]
sources = [os.path.abspath(p) for p in sources_spec.split(",") if p]
if not sources:
    raise SystemExit("export: RAW_SOURCES contains no raw directories")

if os.path.exists(combined):
    shutil.rmtree(combined)
os.makedirs(combined, exist_ok=True)

seen_seeds = set()
shard_index = 0
total = 0
for source in sources:
    if not os.path.isdir(source):
        raise SystemExit(f"export: raw source does not exist: {source}")
    source_shards = sorted(glob.glob(os.path.join(source, "shard_*")))
    if not source_shards:
        raise SystemExit(f"export: no shard_* directories under {source}")
    for source_shard in source_shards:
        episodes = sorted(glob.glob(os.path.join(source_shard, "episode_*")))
        if not episodes:
            continue
        dest_shard = os.path.join(combined, f"shard_{shard_index:04d}")
        os.makedirs(dest_shard)
        for episode in episodes:
            meta_path = os.path.join(episode, "meta.json")
            if not os.path.isfile(meta_path):
                raise SystemExit(f"export: missing metadata: {meta_path}")
            with open(meta_path) as f:
                meta = json.load(f)
            seed = meta.get("seed")
            if seed is None:
                raise SystemExit(f"export: missing seed in {meta_path}")
            if seed in seen_seeds:
                raise SystemExit(f"export: duplicate episode seed {seed}; refusing to combine")
            seen_seeds.add(seed)
            os.symlink(os.path.abspath(episode),
                       os.path.join(dest_shard, os.path.basename(episode)),
                       target_is_directory=True)
            total += 1
        shard_index += 1

if not total:
    raise SystemExit("export: no episode directories found in the raw sources")
print(f"Combined {total} raw episodes from {len(sources)} sources into {combined}")
PY
    python dataset/export_lerobot.py --raw "$COMBINED_RAW" --root "$DATA/$DATASET" --repo-id "local/$DATASET" ;;
  export_nowrist)
    python dataset/export_lerobot.py --raw $RAW --root $DATA/${DATASET}_nowrist --repo-id local/${DATASET}_nowrist \
        --cameras left,right ;;
  train)
    # Accept key=value options for this stage, e.g. batch_size=20.
    # BATCH_SIZE is forwarded as an environment variable to train_approach.sh.
    for arg in "${EXTRA[@]}"; do
      case "$arg" in
        batch_size=*) BATCH_SIZE=${arg#batch_size=} ;;
        *)
          echo "train: unknown argument '$arg' (supported: batch_size=<positive integer>)" >&2
          exit 2
          ;;
      esac
    done
    if [ -n "$BATCH_SIZE" ]; then
      if ! [[ "$BATCH_SIZE" =~ ^[1-9][0-9]*$ ]]; then
        echo "train: batch_size must be a positive integer; got '$BATCH_SIZE'" >&2
        exit 2
      fi
      export BATCH_SIZE
    fi
    echo "train: batch_size=${BATCH_SIZE:-<train_approach.sh default>}"
    if [ "$NOWRIST" = 1 ]; then
      DATASET=${DATASET}_nowrist WRIST=0 EPOCHS=$EPOCHS OUT=outputs/train/smolvla_commands_$RUN training/train_approach.sh $RUN
    else
      DATASET=$DATASET WRIST=1 EPOCHS=$EPOCHS OUT=outputs/train/smolvla_commands_$RUN training/train_approach.sh $RUN
    fi ;;
  expert)
    python evaluation/eval_commands.py --setup $SETUP --policy expert --commands $COMMANDS --scenes $SCENES \
        --splits T0 --rough-preset $ROUGH --results outputs/contacts_expert_$TAG/results.json ;;
  eval)
    [ -f outputs/eval_expert_$TAG/results.json ] || \
      python evaluation/eval_commands.py --setup $SETUP --policy expert --commands $COMMANDS --scenes $SCENES \
          --rough-preset $ROUGH --results outputs/eval_expert_$TAG/results.json
    NAS=${N_EXEC:-50}
    for ((i=0; i<${#EXTRA[@]}; i++)); do      # --n-action-steps given on the command line names the output too
      [ "${EXTRA[$i]}" = "--n-action-steps" ] && NAS=${EXTRA[$((i+1))]}
    done
    OUT=outputs/eval_$RUN; [ "$NAS" = "50" ] || OUT=${OUT}_nas$NAS
    OUT=${OUT}${EVAL_SUFFIX:-}                  # e.g. EVAL_SUFFIX=_approach_dir
    echo "eval: n_action_steps=$NAS -> $OUT"
    python evaluation/eval_commands.py --setup $SETUP --policy $CKPT --commands $COMMANDS --scenes $SCENES \
        --n-action-steps $NAS --held-out $DATA/$DATASET/eval_seeds.json --rough-preset $ROUGH \
        ${WRIST_EVAL[@]+"${WRIST_EVAL[@]}"} --results $OUT/results.json --videos $OUT/videos --n-videos 3 \
        ${EXTRA[@]+"${EXTRA[@]}"} ;;
  sequence)
    SEQ=${SEQUENCE:-approach,grasp,lift}; REPEATS=${REPEATS:-1}
    NAME=${SEQ//,/-}; [ "$REPEATS" = 1 ] || NAME=${NAME}_x$REPEATS
    POL=$CKPT; [ "${POLICY:-}" = expert ] && { POL=expert; NAME=expert_$NAME; }
    OUT=outputs/seq_${RUN}_$NAME${EVAL_SUFFIX:-}
    HELD=(); [ "${HELD_OUT:-1}" = 1 ] && HELD=(--held-out $DATA/$DATASET/eval_seeds.json)
    mkdir -p $OUT; echo "sequence: $SEQ x$REPEATS, policy $POL -> $OUT"
    python evaluation/eval_sequence.py --setup $SETUP --policy $POL --sequence $SEQ --repeats $REPEATS \
        --scenes $SCENES ${HELD[@]+"${HELD[@]}"} ${WRIST_EVAL[@]+"${WRIST_EVAL[@]}"} \
        --results $OUT/results.json --videos $OUT/videos --n-videos 3 \
        ${EXTRA[@]+"${EXTRA[@]}"} | tee $OUT/run.log
    python tools/sequence_report.py $OUT/results.json > $OUT/report.txt; echo "report: $OUT/report.txt" ;;
  *) echo "unknown stage $STAGE"; exit 1 ;;
esac
