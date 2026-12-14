#!/bin/bash
#SBATCH --account=p74787
#SBATCH -p gpu-h200
#SBATCH --qos=normal
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=06:00:00              # estimate ~1-2h for 616 walls x 3 models x 3 plays; resubmit to resume
#SBATCH --output=logs/solve_%j.log
#SBATCH --job-name=conngen-solve

# Solver ladder on one H200: qwen3b (weak), llama8b (typical), qwen32 (strong) play every wall
# 3 times at temperature 0.7 under Connections rules (scripts/run_solver.py).
#
# Smoke test first (10 walls, ~10 min incl. model load):
#   sbatch --export=ALL,LIMIT=10,NAME=solve_smoke slurm/solve.sh
# All OCW walls (all splits; the difficulty model needs every split):
#   sbatch slurm/solve.sh
# Generated puzzles later:
#   sbatch --export=ALL,NAME=round1 slurm/solve.sh --input outputs/generated/round1.jsonl

source slurm/lib.sh
setup_env

LIMIT="${LIMIT:-0}"
NAME="${NAME:-ocw}"

# Smallest first: the two new downloads fail fast if anything is wrong.
launch_and_wait qwen3b llama8b qwen32

python scripts/run_solver.py \
  --models qwen3b llama8b qwen32 \
  --plays 3 \
  --limit "$LIMIT" \
  --name "$NAME" \
  --workers 96 \
  --resume \
  "$@"
