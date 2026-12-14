#!/bin/bash
#SBATCH --account=p74787
#SBATCH -p gpu-h200
#SBATCH --qos=normal
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=16:00:00              # ~20 min generation, ~5h verification (600 candidates), ~1h solver; resubmit to resume
#SBATCH --output=logs/teacher_%j.log
#SBATCH --job-name=conngen-teacher

# Teacher seed (proposal Stage 1), three phases on one H200:
#   1. llama70 (whole GPU) writes N candidates -> outputs/generated/<NAME>.jsonl
#   2. llama70 stops; the three judges load; the verifier checks every candidate
#      (one adversarial proposer sample instead of three: proposal cut list, item 2).
#   3. the judges stop; the solver ladder plays the puzzles that passed -> outputs/solver/<NAME>/
# Results: outputs/verifier/<NAME>/, outputs/solver/<NAME>/ (resumable: resubmit with SKIP_GENERATE=1).
#
#   sbatch slurm/teacher.sh
#   sbatch --export=ALL,N=200,NAME=seed_smoke slurm/teacher.sh
#   sbatch --export=ALL,SKIP_GENERATE=1 slurm/teacher.sh      # resume verification only

source slurm/lib.sh
setup_env

N="${N:-600}"   # PoC size (proposal: ~1,500); verification is the slow part
NAME="${NAME:-seed1}"
CANDS="outputs/generated/${NAME}.jsonl"

if [ "${SKIP_GENERATE:-0}" != "1" ] || [ ! -f "$CANDS" ]; then
  launch_and_wait llama70
  echo "[$(date +%T)] generating $N candidates -> $CANDS"
  python scripts/generate_teacher.py --n "$N" --name "$NAME" --workers 64
  stop_servers
fi

launch_and_wait mistral24 gemma27 qwen32

echo "[$(date +%T)] controls_${NAME} (1 proposer sample)"
python scripts/run_verifier.py --input data/controls/controls.jsonl --split all \
  --name "controls_${NAME}" --workers 8 --proposer-samples 1 --export-web

echo "[$(date +%T)] verifying $CANDS"
python scripts/run_verifier.py --input "$CANDS" --split all --name "$NAME" \
  --workers 24 --proposer-samples 1 --resume --export-web

# 3. Solver ladder on the puzzles that passed (difficulty features for the tier labels).
stop_servers
PASSED="outputs/generated/${NAME}_passed.jsonl"
python scripts/filter_passed.py "$NAME"
launch_and_wait qwen3b llama8b qwen32
python scripts/run_solver.py --input "$PASSED" --models qwen3b llama8b qwen32 --plays 3 \
  --name "$NAME" --workers 96 --resume
