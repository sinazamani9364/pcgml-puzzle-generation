#!/bin/bash
#SBATCH --account=p74787
#SBATCH -p gpu-h200
#SBATCH --qos=normal
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=10:00:00              # estimate ~6-7 h; every step resumes, so resubmit if it times out
#SBATCH --output=logs/improve_%j.log
#SBATCH --job-name=conngen-improve

# Verifier + difficulty-measure improvements, one H200, three model phases:
#   1. judges (mistral24, gemma27, qwen32)
#      - controls (sanity) and the perturbed OCW walls (data/controls/perturb.jsonl)
#      - re-run puzzles that failed only on contested cells, now with the hidden-group search
#        (<set>_rescue), so a tie-breaking judge can re-decide them offline
#      - fairness votes from the three judges on every intended group
#   2. llama70: a fourth judge on intended groups (member + fairness votes), then the new top
#      rung of the solver ladder on OCW and the generated candidates
#   3. small rungs (qwen3b, llama8b, qwen32) on generated puzzles they have not played yet
# Every step runs twice: the second pass (--resume) redoes only what ended in an error.
# Then locally: scripts/verifier_rules.py --write, scripts/ladder_analysis.py.
#
#   sbatch --time=01:00:00 --export=ALL,SMOKE=1 slurm/improve.sh   # 3-4 puzzles per step, *_smoke outputs
#   sbatch slurm/improve.sh
#   sbatch --export=ALL,SKIP_JUDGES=1 slurm/improve.sh                # resume from phase 2
#   SKIP_LLAMA70=1 / SKIP_SMALL=1 skip phases 2 / 3; SKIP_VOTES70=1 skips only the llama70 votes
#   sbatch --time=05:00:00 --export=ALL,SKIP_PREP=1,SKIP_JUDGES=1,SKIP_VOTES70=1 slurm/improve.sh  # solver rungs only, alongside a running full job
#   DRY=1 SMOKE=1 bash slurm/improve.sh                               # local, fake models, *_drysmoke outputs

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

if [ "${SMOKE:-0}" = "1" ]; then
  SUF=_smoke; [ "${DRY:-0}" = "1" ] && SUF=_drysmoke
  LIM=(--limit 3); SLIM=(--limit 4)
  VOTE_SETS=(ocw_test perturb poc_gen); RESCUE=(ocw_test poc_gen); GEN=(poc_gen)
else
  SUF=""; LIM=(); SLIM=()
  VOTE_SETS=(ocw_validation ocw_test perturb poc_gen poc_qwen8b seed1)
  RESCUE=(ocw_validation ocw_test poc_gen poc_qwen8b seed1); GEN=(poc_gen poc_qwen8b seed1)
fi
# "${ARR[@]}" on an empty array trips `set -u` in older bash; these forms are safe.
lim () { echo ${LIM[@]+"${LIM[@]}"} ${DRYF[@]+"${DRYF[@]}"}; }
slim () { echo ${SLIM[@]+"${SLIM[@]}"} ${DRYF[@]+"${DRYF[@]}"}; }
twice () { "$@" || true; echo "[$(date +%T)] second pass (redo errors)"; "$@"; }

if [ "${SKIP_PREP:-0}" != "1" ]; then   # deterministic; skip when another job is already using these files
  python scripts/make_controls.py
  python scripts/make_perturbations.py
  python scripts/rescue_candidates.py
fi

input_of () {  # set name -> verifier input file
  case "$1" in
    ocw_*) echo data/processed/ocw.jsonl ;;
    perturb) echo data/controls/perturb.jsonl ;;
    *) echo "outputs/generated/$1.jsonl" ;;
  esac
}

if [ "${SKIP_JUDGES:-0}" != "1" ]; then
  launch_and_wait mistral24 gemma27 qwen32
  echo "[$(date +%T)] controls"
  python scripts/run_verifier.py --input data/controls/controls.jsonl --split all --name "controls_improve$SUF" --workers 8 \
    ${DRYF[@]+"${DRYF[@]}"}
  echo "[$(date +%T)] perturbed OCW walls"
  twice python scripts/run_verifier.py --input data/controls/perturb.jsonl --split all --name "perturb$SUF" \
    --workers 24 --resume --proposer-samples 1 --adversarial-when-contested $(lim)
  for S in "${RESCUE[@]}"; do
    PS=3; [[ "$S" == ocw_* ]] || PS=1
    echo "[$(date +%T)] rescue re-run: $S ($(wc -l < outputs/verifier/$S/rescue_ids.txt) puzzles)"
    twice python scripts/run_verifier.py --input "$(input_of "$S")" --split all --ids-file "outputs/verifier/$S/rescue_ids.txt" \
      --name "${S}_rescue$SUF" --workers 24 --resume --proposer-samples "$PS" --adversarial-when-contested $(lim)
  done
  echo "[$(date +%T)] fairness votes from the three judges"
  twice python scripts/extra_votes.py --sets "${VOTE_SETS[@]}" --models qwen32 gemma27 mistral24 --fair-only --workers 48 \
    --suffix "$SUF" $(lim)
  stop_servers
fi

if [ "${SKIP_LLAMA70:-0}" != "1" ]; then
  launch_and_wait llama70
  if [ "${SKIP_VOTES70:-0}" != "1" ]; then   # votes need the judges' results; the solver rung does not
    echo "[$(date +%T)] llama70 member + fairness votes"
    twice python scripts/extra_votes.py --sets "${VOTE_SETS[@]}" --models llama70 --workers 64 --suffix "$SUF" $(lim)
  fi
  echo "[$(date +%T)] llama70 solver rung: OCW"
  twice python scripts/run_solver.py --input data/processed/ocw.jsonl --models llama70 --plays 3 --name "ocw$SUF" \
    --workers 64 --resume $(slim)
  for S in "${GEN[@]}"; do
    echo "[$(date +%T)] llama70 solver rung: $S"
    twice python scripts/run_solver.py --input "outputs/generated/${S}_cand.jsonl" --models llama70 --plays 3 --name "$S$SUF" \
      --workers 64 --resume $(slim)
  done
  stop_servers
fi

if [ "${SKIP_SMALL:-0}" != "1" ]; then
  launch_and_wait qwen3b llama8b qwen32
  for S in "${GEN[@]}"; do
    echo "[$(date +%T)] small rungs on new candidates: $S"
    twice python scripts/run_solver.py --input "outputs/generated/${S}_cand.jsonl" --models qwen3b llama8b qwen32 --plays 3 \
      --name "$S$SUF" --workers 96 --resume $(slim)
  done
fi

[ "${SMOKE:-0}" = "1" ] && python scripts/check_smoke.py "$SUF"
echo "[$(date +%T)] done"
