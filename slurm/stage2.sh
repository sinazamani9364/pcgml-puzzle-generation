#!/bin/bash
#SBATCH --account=p74787
#SBATCH -p gpu-h200
#SBATCH --qos=normal
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=08:00:00              # estimate ~4 h; every step resumes, so resubmit if it times out
#SBATCH --output=logs/stage2_%j.log
#SBATCH --job-name=conngen-stage2

# Step 4: retrain the generator on the new labels, then generate-and-select. One H200.
#   0. (CPU) choose the verifier rule and the ladder from slurm/improve.sh's outputs; build the
#      stage-2 fine-tuning set with ladder tiers (scripts/verifier_rules.py, ladder_analysis.py, build_sft.py)
#   1. LoRA fine-tune Qwen3-8B -> outputs/lora/stage2
#   2. K candidates for each of the first N PoC requests (same requests as the PoC)
#   3. selection plays (ids 0-2): small rungs, then llama70 if the ladder uses it (+ its votes if the rule does)
#   4. judges: verify candidates lazily in rank order (scripts/select_candidates.py), pick one per request
#   5. evaluation plays (ids 3-5) on the selected puzzles; report
#
#   sbatch --dependency=afterok:<improve job id> slurm/stage2.sh     # starts when slurm/improve.sh succeeds
#   sbatch --time=01:15:00 --export=ALL,SMOKE=1 slurm/stage2.sh      # 3 requests x 2 candidates, full training
#   sbatch --time=05:00:00 --export=ALL,SKIP_PREP=1,SKIP_TRAIN=1,SKIP_SAMPLE=1,SKIP_SELPLAYS=1 slurm/stage2.sh   # redo steps 4-5
#   DRY=1 SMOKE=1 bash slurm/stage2.sh                               # local, fake models, no training
#
# STAGE=3: same pipeline, generator "gen3" trained on hindsight-relabelled + tier-balanced data: the
# valid PoC-era generated puzzles (poc_gen, poc_qwen8b) join OCW + seed1, each labelled with the tiers
# and misdirection it MEASURED, and examples carrying rare tiers are oversampled (build_sft.py --balance).
# Uses the ladder and rule stage 2 chose (no re-choice). Outputs: final3_gen3, outputs/lora/stage3.
#   sbatch --output=logs/stage3_%j.log --job-name=conngen-stage3 --export=ALL,STAGE=3 slurm/stage2.sh
#   sbatch --output=logs/stage3_%j.log --time=01:15:00 --export=ALL,STAGE=3,SMOKE=1 slurm/stage2.sh

if [ "${DRY:-0}" = "1" ]; then
  export PATH="$PWD/.venv/bin:$PATH"
  source slurm/lib.sh
  export PYTHONPATH="$PWD/src" PYTHONUNBUFFERED=1
  launch_and_wait () { echo "[dry] would launch $*"; }
  stop_servers () { echo "[dry] would stop servers"; }
  DRYF=(--dry-run)
else
  source slurm/lib.sh
  setup_env
  DRYF=()
fi
dry () { echo ${DRYF[@]+"${DRYF[@]}"}; }
twice () { "$@" || true; echo "[$(date +%T)] second pass (redo errors)"; "$@"; }

STAGE=${STAGE:-2}
GEN="gen$STAGE"
if [ "$STAGE" = "3" ]; then
  SEEDS=(seed1 poc_gen poc_qwen8b); BAL=(--balance); BASE=final3
else
  SEEDS=(seed1); BAL=(); BASE=final
fi
if [ "${SMOKE:-0}" = "1" ]; then
  N=3; K=2; NAME=${BASE}smoke; SFT=stage${STAGE}_smoke; ADAPTER="$PROJECT_DIR/outputs/lora/stage${STAGE}_smoke"
  # Full training even in the smoke test (~96 steps, ~2 min): after 3 steps (job 331610) the adapter
  # still answers like the chat model, so nothing parses and steps 3-5 run on zero puzzles.
  ASUF=(--suffix _smoke); TRAIN=(); NOCACHE=(--no-cache)
  LADDER=outputs/difficulty/ladder_smoke.json; RULE=outputs/verifier/rule_smoke.json
  FORCE70=1   # exercise the llama70 branch even though the smoke ladder / rule may not need it
else
  N=100; K=4; NAME=$BASE; SFT=stage$STAGE; ADAPTER="$PROJECT_DIR/outputs/lora/stage$STAGE"
  ASUF=(); TRAIN=(); NOCACHE=()
  LADDER=outputs/difficulty/ladder.json; RULE=outputs/verifier/rule.json
  FORCE70=0
fi
[ "$STAGE" = "3" ] && LADDER=outputs/difficulty/ladder.json && RULE=outputs/verifier/rule.json  # stage 2's choice
SET="${NAME}_${GEN}"
CANDS="outputs/generated/${SET}.jsonl"
VSUF=""; [ "${DRY:-0}" = "1" ] && VSUF=_dry   # extra_votes --dry-run writes extra_votes_dry.jsonl
SEL=(--name "$SET" --ladder "$LADDER" --rule "$RULE" --votes-suffix "$VSUF")

if [ "${SKIP_PREP:-0}" != "1" ]; then
  if [ "$STAGE" = "2" ]; then
    echo "[$(date +%T)] 0. choose verifier rule and ladder; build the stage-2 set"
    python scripts/verifier_rules.py --write ${ASUF[@]+"${ASUF[@]}"}
    python scripts/ladder_analysis.py ${ASUF[@]+"${ASUF[@]}"}
  else
    echo "[$(date +%T)] 0. build the stage-$STAGE set (ladder and rule from stage 2)"
  fi
  python scripts/build_sft.py --labels ladder --seed "${SEEDS[@]}" --name "$SFT" --ocw-copies 1 --ladder "$LADDER" ${BAL[@]+"${BAL[@]}"}
fi
USES70=$(python -c "
import sys; sys.path.insert(0, 'src')
from pathlib import Path
from conngen.difficulty.ladder import load_ladder
from conngen.verifier.redecide import load_rule
lad, rule = load_ladder(Path('$LADDER')), load_rule(Path('$RULE'))
print(int('llama70' in lad.models), int('llama70' in rule.extra or 'llama70' in rule.fair_models), int(rule.fair_min is not None))")
read -r LADDER70 RULE70 FAIR <<< "$USES70"
[ "$FORCE70" = "1" ] && LADDER70=1 && RULE70=1 && FAIR=1
echo "ladder uses llama70: $LADDER70   rule uses llama70: $RULE70   fairness filter: $FAIR"

if [ "${SKIP_TRAIN:-0}" != "1" ]; then
  echo "[$(date +%T)] 1. train stage-$STAGE LoRA -> $ADAPTER"
  if [ "${DRY:-0}" = "1" ]; then
    echo "[dry] would train on outputs/sft/$SFT.jsonl ($(wc -l < outputs/sft/$SFT.jsonl) examples)"
  else
    python scripts/train_lora.py --base Qwen/Qwen3-8B --data "outputs/sft/$SFT.jsonl" --out "$ADAPTER" ${TRAIN[@]+"${TRAIN[@]}"}
  fi
fi

if [ "${SKIP_SAMPLE:-0}" != "1" ]; then
  VLLM_EXTRA_ARGS="--enable-lora --lora-modules $GEN=$ADAPTER --max-lora-rank 16" launch_and_wait qwen8b
  echo "[$(date +%T)] 2. $K candidates for each of $N requests"
  # COPY_CHECK=train: also reject near-copies of seed1/PoC training groups (stage 3 copied them), resample up to RETRIES
  python scripts/generate_lora.py --n "$N" --name "$NAME" --systems "$GEN" --k "$K" --retries "${RETRIES:-3}" \
    --copy-check "${COPY_CHECK:-ocw}" ${NOCACHE[@]+"${NOCACHE[@]}"} $(dry)
  stop_servers
fi
if [ ! -s "$CANDS" ]; then
  echo "ERROR: no candidates passed the cheap checks ($CANDS is empty); see outputs/generated/${SET}_rejected.jsonl"
  exit 1
fi

if [ "${SKIP_SELPLAYS:-0}" != "1" ]; then
echo "[$(date +%T)] 3. selection plays (0-2)"
launch_and_wait qwen3b llama8b qwen32
twice python scripts/run_solver.py --input "$CANDS" --models qwen3b llama8b qwen32 --plays 3 --name "$SET" --workers 96 --resume $(dry)
stop_servers
if [ "$LADDER70" = "1" ] || [ "$RULE70" = "1" ]; then
  launch_and_wait llama70
  [ "$LADDER70" = "1" ] && twice python scripts/run_solver.py --input "$CANDS" --models llama70 --plays 3 --name "$SET" --workers 64 --resume $(dry)
  [ "$RULE70" = "1" ] && twice python scripts/extra_votes.py --sets "$SET" --models llama70 --all-puzzles --workers 64 $(dry)
  stop_servers
fi
fi  # SKIP_SELPLAYS

echo "[$(date +%T)] 4. verify in rank order and select"
launch_and_wait mistral24 gemma27 qwen32
[ "$FAIR" = "1" ] && twice python scripts/extra_votes.py --sets "$SET" --models qwen32 gemma27 mistral24 --fair-only --all-puzzles --workers 48 $(dry)
python scripts/select_candidates.py rank "${SEL[@]}"
for R in $(seq 1 "$K"); do
  python scripts/select_candidates.py next "${SEL[@]}" --round "$R"
  IDS="outputs/select/$SET/verify_round$R.txt"
  if [ -s "$IDS" ]; then
    twice python scripts/run_verifier.py --input "$CANDS" --split all --ids-file "$IDS" --name "$SET" \
      --workers 32 --resume --proposer-samples 1 --adversarial-when-contested $(dry)
  fi
done
python scripts/select_candidates.py final "${SEL[@]}"
stop_servers

echo "[$(date +%T)] 5. evaluation plays (3-5) on the selected puzzles"
launch_and_wait qwen3b llama8b qwen32
twice python scripts/run_solver.py --input "outputs/generated/${SET}_selected.jsonl" --models qwen3b llama8b qwen32 --plays 6 \
  --name "$SET" --workers 96 --resume $(dry)
stop_servers
if [ "$LADDER70" = "1" ]; then
  launch_and_wait llama70
  twice python scripts/run_solver.py --input "outputs/generated/${SET}_selected.jsonl" --models llama70 --plays 6 \
    --name "$SET" --workers 64 --resume $(dry)
  stop_servers
fi

python scripts/select_candidates.py report "${SEL[@]}"
echo "[$(date +%T)] done"
