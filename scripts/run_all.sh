#!/bin/sh
set -eu

ROOT=$(CDPATH= cd -- "$(dirname "$0")/.." && pwd)
cd "$ROOT"
export PYTHONPATH="$ROOT"

stage=${1:-smoke}

smoke() {
    python -m pytest tests -q
}

pilot() {
    python src/train.py --config configs/clean.yaml --timesteps 10000 --n-steps 256
    python src/train.py --config configs/gaussian_aug.yaml --timesteps 10000 --n-steps 256
    python src/train.py --config configs/obs_dropout_aug.yaml --timesteps 10000 --n-steps 256
    python src/train.py --config configs/rolldrop.yaml --timesteps 10000 --n-steps 256
    python src/evaluate.py --eval-config configs/eval.yaml --results-dir results
    python scripts/plot_curves.py --results-dir results
}

full() {
    python src/train.py --config configs/clean.yaml
    python src/train.py --config configs/gaussian_aug.yaml
    python src/train.py --config configs/obs_dropout_aug.yaml
    python src/train.py --config configs/rolldrop.yaml
    python scripts/sweep_rolldrop.py --config configs/rolldrop.yaml
    python src/evaluate.py --eval-config configs/eval.yaml --results-dir results
    python scripts/plot_curves.py --results-dir results
}

# Final multi-seed experiment: C0-C3 at 1M steps on training seeds 0-4, evaluated
# on fresh test seeds with gaussian/uniform matched by std (configs/eval_final.yaml).
# Finished runs are skipped, so rerunning after a stop only trains what is missing.
final() {
    python scripts/train_seeds.py \
        --configs configs/clean.yaml configs/gaussian_aug.yaml \
                  configs/obs_dropout_aug.yaml configs/rolldrop.yaml \
        --seeds 0 1 2 3 4 --timesteps 1000000 \
        --results-dir results/final_1m --workers "${WORKERS:-12}"
    # Keep the eval protocol (test seeds included) and code version next to the results.
    cp configs/eval_final.yaml results/final_1m/eval_config_used.yaml
    git rev-parse HEAD > results/final_1m/eval_git_commit.txt 2>/dev/null || echo unknown > results/final_1m/eval_git_commit.txt
    python src/evaluate.py --eval-config configs/eval_final.yaml --results-dir results/final_1m
    python scripts/plot_curves.py --results-dir results/final_1m
}

case "$stage" in
    smoke) smoke ;;
    pilot) pilot ;;
    full) full ;;
    final) final ;;
    *)
        echo "usage: $0 {smoke|pilot|full|final}" >&2
        exit 2
        ;;
esac
