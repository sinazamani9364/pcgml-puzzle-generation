#!/bin/bash
#SBATCH --account=p74787
#SBATCH -p gpu-h200
#SBATCH --qos=normal
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=06:00:00              # estimate ~4.5 h; --resume, so resubmit if it times out
#SBATCH --output=logs/more_plays_%j.log
#SBATCH --job-name=conngen-plays

# Is the difficulty estimate limited by having only 3 plays per solver? Plays 3-5 on every OCW wall
# for all four rungs, written to a SEPARATE run (outputs/solver/ocw6, seeded with a copy of
# outputs/solver/ocw), so nothing that reads outputs/solver/ocw (ladder, stage-3 labels) changes.
#   python scripts/difficulty_forest.py --games ocw6 --plays 6     # afterwards, locally
#
#   sbatch slurm/more_plays.sh
#   DRY=1 bash slurm/more_plays.sh        # local, fake models

if [ "${DRY:-0}" = "1" ]; then
  export PATH="$PWD/.venv/bin:$PATH"
  source slurm/lib.sh
  export PYTHONPATH="$PWD/src" PYTHONUNBUFFERED=1
  launch_and_wait () { echo "[dry] would launch $*"; }
  stop_servers () { echo "[dry] would stop servers"; }
  DRYF=(--dry-run); NAME=ocw6_dry; LIM=(--limit 3)
else
  source slurm/lib.sh
  setup_env
  DRYF=(); NAME=ocw6; LIM=()
fi
twice () { "$@" || true; echo "[$(date +%T)] second pass (redo errors)"; "$@"; }

if [ ! -s "outputs/solver/$NAME/results.jsonl" ]; then   # start from plays 0-2, so only 3-5 are played
  mkdir -p "outputs/solver/$NAME"
  cp outputs/solver/ocw/results.jsonl "outputs/solver/$NAME/results.jsonl"
fi

echo "[$(date +%T)] small rungs: plays 3-5 on OCW"
launch_and_wait qwen3b llama8b qwen32
twice python scripts/run_solver.py --input data/processed/ocw.jsonl --models qwen3b llama8b qwen32 --plays 6 \
  --name "$NAME" --workers 96 --resume ${DRYF[@]+"${DRYF[@]}"} ${LIM[@]+"${LIM[@]}"}
stop_servers

echo "[$(date +%T)] llama70: plays 3-5 on OCW"
launch_and_wait llama70
twice python scripts/run_solver.py --input data/processed/ocw.jsonl --models llama70 --plays 6 \
  --name "$NAME" --workers 64 --resume ${DRYF[@]+"${DRYF[@]}"} ${LIM[@]+"${LIM[@]}"}
stop_servers
echo "[$(date +%T)] done"
