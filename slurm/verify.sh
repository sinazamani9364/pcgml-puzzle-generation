#!/bin/bash
#SBATCH --account=p74787              # change to your allocation
#SBATCH -p gpu-h200
#SBATCH --qos=normal
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=10:00:00              # full train split (432 walls) ~6h at ~48 s/wall (job 177789); resubmit to resume
#SBATCH --output=logs/verify_%j.log
#SBATCH --job-name=conngen-verify

# Uniqueness verifier on one H200: three judges (FP8, ~42 GB each) share the GPU;
# the proposer is one of them (configs/models.toml [roles]).
#
# Smoke test first (5 walls, ~10 min incl. model load):
#   sbatch --export=ALL,LIMIT=5,NAME=smoke slurm/verify.sh
# Full OCW train split:
#   sbatch --export=ALL,SPLIT=train slurm/verify.sh
# Only the control puzzles (~2 min after model load):
#   sbatch --export=ALL,CONTROLS_ONLY=1 slurm/verify.sh
# Compare judge modes in one job (servers load once; runs are named <NAME>_<mode>):
#   sbatch --export=ALL,LIMIT=40,NAME=pilot,JUDGE_MODES="anchored blind" slurm/verify.sh  (see Variants below)
# Any args after the script go to run_verifier.py, e.g.
#   sbatch slurm/verify.sh --input outputs/generated/round1.jsonl --name round1

source slurm/lib.sh
setup_env

SPLIT="${SPLIT:-train}"
LIMIT="${LIMIT:-0}"
NAME="${NAME:-ocw_${SPLIT}}"

# Least-proven server first, so a load failure costs minutes, not the other two loads.
launch_and_wait mistral24 gemma27 qwen32

# Variants: JUDGE_MODES (anchored | blind) x MEMBER_CHECKS (holdout | anchored). With more than
# one variant, runs are suffixed, e.g. pilot4_holdout / controls_holdout. Servers load once.
#   sbatch --export=ALL,LIMIT=40,NAME=pilot4,MEMBER_CHECKS="holdout anchored" slurm/verify.sh
#
# Controls run first under every variant: hand-made puzzles with known verdicts
# (src/conngen/data/controls.py), so each job shows the verifier still rejects bad puzzles.
# Not resumed: always fresh verdicts under the current code (the LLM cache keeps it cheap).
# Named per run (controls_<NAME>) so parallel jobs never append to the same results file.
# CONTROLS=0 skips them; CONTROLS_ONLY=1 runs only them.
MODES=(${JUDGE_MODES:-anchored})
CHECKS=(${MEMBER_CHECKS:-anchored})
[ "${CONTROLS:-1}" = "1" ] && python scripts/make_controls.py

for MODE in "${MODES[@]}"; do
  for MC in "${CHECKS[@]}"; do
    SUFFIX=""
    [ "${#MODES[@]}" -gt 1 ] && SUFFIX="${SUFFIX}_${MODE}"
    [ "${#CHECKS[@]}" -gt 1 ] && SUFFIX="${SUFFIX}_${MC}"
    VARIANT=(--judge-mode "$MODE" --member-check "$MC")

    if [ "${CONTROLS:-1}" = "1" ]; then
      echo "[$(date +%T)] controls_${NAME}${SUFFIX} (${VARIANT[*]})"
      python scripts/run_verifier.py --input data/controls/controls.jsonl --split all \
        --name "controls_${NAME}${SUFFIX}" --workers 8 --export-web "${VARIANT[@]}"
    fi
    [ "${CONTROLS_ONLY:-0}" = "1" ] && continue

    echo "[$(date +%T)] ${NAME}${SUFFIX} (${VARIANT[*]})"
    python scripts/run_verifier.py \
      --split "$SPLIT" \
      --limit "$LIMIT" \
      --name "${NAME}${SUFFIX}" \
      --workers 24 \
      --resume \
      --export-web \
      "${VARIANT[@]}" \
      "$@"
  done
done
