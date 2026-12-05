#!/usr/bin/env bash
# Train a fresh 2-epoch SmolVLA checkpoint on the existing v16a dataset.
# Run from the exp16 repository root, in the same LeRobot environment used for v16a.

set -euo pipefail

export SETUP="${SETUP:-setups/2026-11_12v_stereo28mm_wrist}"
export DATA="${DATA:-/media/inkoziev/corpora/tmp/lerobot_datasets}"

# Use a new run name, but explicitly reuse the original v16a dataset.
export TAG="v16a_2ep"
export DATASET="${DATASET:-so101_commands_v16a}"
export EPOCHS=2
export BATCH="${BATCH:-32}"
export WORKERS="${WORKERS:-8}"
export VIDEO_BACKEND="${VIDEO_BACKEND:-pyav}"

OUT="outputs/train/smolvla_commands_${TAG}"
INFO="${DATA}/${DATASET}/meta/info.json"

if [[ ! -f "${INFO}" ]]; then
    echo "ERROR: dataset metadata not found: ${INFO}" >&2
    exit 1
fi

if [[ -e "${OUT}" ]]; then
    echo "ERROR: output directory already exists: ${OUT}" >&2
    echo "Choose a new TAG/output directory or move the existing run first." >&2
    exit 1
fi

FRAMES="$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["total_frames"])' "${INFO}")"
STEPS="$(python -c 'import math,sys; print(math.ceil(2 * int(sys.argv[1]) / int(sys.argv[2])))' "${FRAMES}" "${BATCH}")"

echo "Experiment: v16a, 2-epoch run"
echo "Setup:      ${SETUP}"
echo "Dataset:    ${DATASET}"
echo "Frames:     ${FRAMES}"
echo "Batch:      ${BATCH}"
echo "Steps:      ${STEPS}"
echo "Output:     ${OUT}"
echo
echo "Starting the existing exp16 training pipeline (three cameras / wrist enabled)..."

./run_v16.sh train
