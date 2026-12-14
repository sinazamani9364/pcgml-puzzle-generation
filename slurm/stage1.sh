#!/bin/bash
#SBATCH --account=p74787
#SBATCH -p gpu-h200
#SBATCH --qos=normal
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=12:00:00              # ~20 min train, ~10 min sample, ~3h verify (2 x ~180), ~1h solve
#SBATCH --output=logs/stage1_%j.log
#SBATCH --job-name=conngen-stage1

# Stage-1 generator and the proof-of-concept sample, four phases on one H200:
#   1. LoRA fine-tune Qwen3-8B on outputs/sft/stage1.jsonl -> outputs/lora/stage1
#      (build it locally first: scripts/build_sft.py, after score_difficulty.py on the seed)
#   2. serve Qwen3-8B with the adapter; the same N difficulty requests go to the fine-tuned model
#      ("gen") and to the untuned base with a one-step prompt ("qwen8b", baseline B2)
#   3. judges verify both sets (1 proposer sample, as for the seed)
#   4. the solver ladder plays the puzzles that passed (difficulty features)
# Then locally: scripts/score_difficulty.py --name <NAME>_gen / <NAME>_qwen8b, and the plot.
#
#   sbatch slurm/stage1.sh
#   sbatch --export=ALL,SKIP_TRAIN=1 slurm/stage1.sh     # reuse the adapter, redo sampling onward
#   sbatch --export=ALL,SKIP_TRAIN=1,SKIP_SAMPLE=1 slurm/stage1.sh   # resume verify/solve

source slurm/lib.sh
setup_env

N="${N:-200}"
NAME="${NAME:-poc}"
ADAPTER="$PROJECT_DIR/outputs/lora/stage1"
SETS=("${NAME}_gen" "${NAME}_qwen8b")

if [ "${SKIP_TRAIN:-0}" != "1" ]; then
  echo "[$(date +%T)] training LoRA -> $ADAPTER"
  python scripts/train_lora.py --base Qwen/Qwen3-8B --data outputs/sft/stage1.jsonl --out "$ADAPTER"
fi

if [ "${SKIP_SAMPLE:-0}" != "1" ]; then
  VLLM_EXTRA_ARGS="--enable-lora --lora-modules gen=$ADAPTER --max-lora-rank 16" launch_and_wait qwen8b
  echo "[$(date +%T)] sampling $N requests from gen and qwen8b"
  python scripts/generate_lora.py --n "$N" --name "$NAME" --systems gen qwen8b
  stop_servers
fi

launch_and_wait mistral24 gemma27 qwen32
for S in "${SETS[@]}"; do
  echo "[$(date +%T)] verifying $S"
  python scripts/run_verifier.py --input "outputs/generated/$S.jsonl" --split all --name "$S" \
    --workers 24 --proposer-samples 1 --resume --export-web
done
stop_servers

launch_and_wait qwen3b llama8b qwen32
for S in "${SETS[@]}"; do
  python scripts/filter_passed.py "$S"
  python scripts/run_solver.py --input "outputs/generated/${S}_passed.jsonl" --models qwen3b llama8b qwen32 \
    --plays 3 --name "$S" --workers 96 --resume
done
