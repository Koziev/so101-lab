#!/usr/bin/env bash
# Reproduce the published CLIP XYZ probing experiments.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

usage() {
    echo "Usage: $0 [v1|v2|v3|all]"
    echo 'Optional environment variables: PYTHON, CUDA_VISIBLE_DEVICES'
}
case "${1:-all}" in
    -h|--help) usage; exit 0 ;;
    v1|v2|v3|all) target="${1:-all}" ;;
    *) usage >&2; exit 2 ;;
esac
if (( $# > 1 )); then usage >&2; exit 2; fi
PYTHON="${PYTHON:-python}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
mkdir -p outputs
common=(
    --model openai/clip-vit-base-patch16
    --template 'Move to x={x:.3f}, y={y:.3f}, z={z:.3f}.'
    --bounds 0.10 0.35 -0.20 0.20 0.02 0.30
    --pool projected
    --epochs 100 --embed-batch 128 --batch 256 --seed 42
)
run() {
    local version="$1" script="$2"
    shift 2
    local out="outputs/clip_xyz_${version}"
    local log="clip_xyz_${version}.log"
    if [[ -e "$out" || -e "$log" ]]; then
        echo "Refusing to overwrite $out or $log; move existing artifacts first." >&2
        return 1
    fi
    "$PYTHON" -u "$script" "${common[@]}" "$@" --out "$out" 2>&1 | tee "$log"
}
if [[ "$target" == v1 || "$target" == all ]]; then
    run v1 clip_xyz_probe.py --samples 30000
fi
if [[ "$target" == v2 || "$target" == all ]]; then
    run v2 clip_xyz_probe_v2.py --samples 120000 \
        --train-sizes 20385 40770 81471 --decoders wide large xl
fi
if [[ "$target" == v3 || "$target" == all ]]; then
    # Omit --train-sizes to use the full training split.
    run v3 clip_xyz_probe_v2.py --samples 300000 --decoders wide
fi
