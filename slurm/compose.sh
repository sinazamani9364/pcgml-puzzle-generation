#!/bin/bash
#SBATCH --account=p74787
#SBATCH -p gpu-h200
#SBATCH --qos=normal
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=06:00:00              # estimate ~3-4 h; every step resumes, so resubmit if it times out
#SBATCH --output=logs/compose_%j.log
#SBATCH --job-name=conngen-compose

# Group-level selection (scripts/compose_candidates.py): build new boards from the best-matching
# groups of each request's K candidates, verify them, play them FRESH, report. One H200.
#   0. (CPU) compose up to R boards per request from <IN>'s candidates and selection plays
#   1. llama70 member votes on the composed boards (the verifier rule counts them)
#   2. judges: verify lazily in composition order, keep the first valid board per request
#   3. fresh plays (ids 0-2) on the kept boards: small rungs, then llama70
#   4. report (requested vs measured on those fresh plays)
#
#   sbatch slurm/compose.sh                                   # stage-2 candidates (final_gen2)
#   sbatch --export=ALL,IN=final3_gen3 slurm/compose.sh       # stage-3 candidates, once stage 3 has its selection plays
#   sbatch --time=01:15:00 --export=ALL,SMOKE=1 slurm/compose.sh
#   DRY=1 SMOKE=1 bash slurm/compose.sh                       # local, fake models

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

IN=${IN:-final_gen2}
N=100
if [ "${SMOKE:-0}" = "1" ]; then
  R=2; OUT="${IN}_compsmoke"; LIMIT=(--limit 3); N=3
else
  R=3; OUT="${IN}_comp"; LIMIT=()
fi
[ "${DRY:-0}" = "1" ] && OUT="${OUT}dry"
LADDER=outputs/difficulty/ladder.json; RULE=outputs/verifier/rule.json
VSUF=""; [ "${DRY:-0}" = "1" ] && VSUF=_dry
SEL=(--name "$OUT" --ladder "$LADDER" --rule "$RULE" --votes-suffix "$VSUF" --rank-by cand)
BOARDS="outputs/generated/${OUT}.jsonl"

echo "[$(date +%T)] 0. compose boards from $IN"
python scripts/compose_candidates.py --name "$IN" --out "$OUT" --r "$R" --ladder "$LADDER" ${LIMIT[@]+"${LIMIT[@]}"}
if [ ! -s "$BOARDS" ]; then echo "ERROR: no composed boards ($BOARDS)"; exit 1; fi

echo "[$(date +%T)] 1. llama70 member votes on the composed boards"
launch_and_wait llama70
twice python scripts/extra_votes.py --sets "$OUT" --models llama70 --all-puzzles --workers 64 $(dry)
stop_servers

echo "[$(date +%T)] 2. verify in composition order and select"
launch_and_wait mistral24 gemma27 qwen32
python scripts/select_candidates.py rank "${SEL[@]}"
for ROUND in $(seq 1 "$R"); do
  python scripts/select_candidates.py next "${SEL[@]}" --round "$ROUND"
  IDS="outputs/select/$OUT/verify_round$ROUND.txt"
  if [ -s "$IDS" ]; then
    twice python scripts/run_verifier.py --input "$BOARDS" --split all --ids-file "$IDS" --name "$OUT" \
      --workers 32 --resume --proposer-samples 1 --adversarial-when-contested $(dry)
  fi
done
python scripts/select_candidates.py final "${SEL[@]}"
stop_servers

SELECTED="outputs/generated/${OUT}_selected.jsonl"
if [ ! -s "$SELECTED" ]; then echo "ERROR: no composed board passed the verifier"; exit 1; fi
echo "[$(date +%T)] 3. fresh plays (0-2) on the kept boards"
launch_and_wait qwen3b llama8b qwen32
twice python scripts/run_solver.py --input "$SELECTED" --models qwen3b llama8b qwen32 --plays 3 --name "$OUT" --workers 96 --resume $(dry)
stop_servers
launch_and_wait llama70
twice python scripts/run_solver.py --input "$SELECTED" --models llama70 --plays 3 --name "$OUT" --workers 64 --resume $(dry)
stop_servers

python scripts/select_candidates.py report "${SEL[@]}" --eval-plays 0,1,2 --requests "$N"
echo "[$(date +%T)] done"
