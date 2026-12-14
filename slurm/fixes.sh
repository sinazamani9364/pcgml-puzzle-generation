#!/bin/bash
#SBATCH --account=p74787
#SBATCH -p gpu-h200
#SBATCH --qos=normal
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=04:00:00              # estimate ~1.5-2 h for the stage-2 sets; everything resumes, so resubmit if it times out
#SBATCH --output=logs/fixes_%j.log
#SBATCH --job-name=conngen-fixes

# Two checks on finished selections, one H200:
#  A. weighted verifier end-to-end: re-select with the reliability-weighted judge rule
#     (select_candidates.py --weighted, tag _w); verify only what that needs; play the boards whose pick
#     changed (best of K: evaluation plays 3-5; composed: fresh plays 0-2).
#  B. held-out solvers: gemma27 + mistral24 (judges, not ladder rungs) play one-sample / selected /
#     composed boards (ids 0-2), so the control result is not only measured by the solvers that chose them.
#
#   sbatch slurm/fixes.sh                                                   # stage 2: final_gen2 + final_gen2_comp
#   sbatch --dependency=afterok:<stage-3 compose id> --export=ALL,SETS="final3_gen3 final3_gen3_comp" slurm/fixes.sh
#   sbatch --time=00:45:00 --export=ALL,SMOKE=1 slurm/fixes.sh               # real models, 2 boards per file, *_fixsmoke runs
#   DRY=1 bash slurm/fixes.sh                                               # local, fake models, writes *_fixdry runs only
# Afterwards, locally: python scripts/final_comparison.py ; python scripts/heldout_check.py

if [ "${DRY:-0}" = "1" ]; then
  export PATH="$PWD/.venv/bin:$PATH"
  source slurm/lib.sh
  export PYTHONPATH="$PWD/src" PYTHONUNBUFFERED=1
  launch_and_wait () { echo "[dry] would launch $*"; }
  stop_servers () { echo "[dry] would stop servers"; }
  DRYF=(--dry-run --limit 2); RSUF=_fixdry; TAG=_wdry
elif [ "${SMOKE:-0}" = "1" ]; then   # real models; plays go to separate *_fixsmoke runs, picks to *_wsmoke files
  source slurm/lib.sh
  setup_env
  DRYF=(--limit 2); RSUF=_fixsmoke; TAG=_wsmoke
else
  source slurm/lib.sh
  setup_env
  DRYF=(); RSUF=""; TAG=_w
fi
twice () { "$@" || true; echo "[$(date +%T)] second pass (redo errors)"; "$@"; }
SETS=(${SETS:-final_gen2 final_gen2_comp})
LADDER=outputs/difficulty/ladder.json; RULE=outputs/verifier/rule.json
G=outputs/generated

# Fail before loading any model if an input is missing (smoke 334255: weighted_report.json was made
# locally and outputs/ is not rsynced, so the job died after 9 min of model loading).
for F in "$LADDER" "$RULE" outputs/verifier/weighted_report.json; do
  if [ ! -s "$F" ]; then echo "ERROR: missing $F (push it: rsync -a $F sdre:/projects/p74787/pcgml-connections/$F)"; exit 1; fi
done

echo "[$(date +%T)] A1. re-select with the weighted rule (verify only what it needs)"
launch_and_wait mistral24 gemma27 qwen32
for S in "${SETS[@]}"; do
  if [ ! -s "outputs/select/$S/ranks.json" ]; then echo "skip $S (no ranks.json yet)"; continue; fi
  SEL=(--name "$S" --ladder "$LADDER" --rule "$RULE" --weighted --tag "$TAG")
  for ROUND in 1 2 3 4; do
    python scripts/select_candidates.py next "${SEL[@]}" --round "$ROUND"
    IDS="outputs/select/$S/verify_round$ROUND$TAG.txt"
    if [ -s "$IDS" ]; then
      if [ "${DRY:-0}" = "1" ]; then echo "[dry] would verify $(wc -l < "$IDS") boards of $S"; continue; fi
      twice python scripts/run_verifier.py --input "$G/$S.jsonl" --split all --ids-file "$IDS" --name "$S" \
        --workers 32 --resume --proposer-samples 1 --adversarial-when-contested
    fi
  done
  python scripts/select_candidates.py final "${SEL[@]}"
done

echo "[$(date +%T)] B. held-out solvers (gemma27, mistral24) on one-sample / selected / composed boards"
for S in "${SETS[@]}"; do
  for F in "${S}_first" "${S}_selected" "${S}_selected$TAG" "${S}_first$TAG"; do
    [ -s "$G/$F.jsonl" ] || { echo "skip $F"; continue; }
    twice python scripts/run_solver.py --input "$G/$F.jsonl" --models gemma27 mistral24 --plays 3 \
      --name "$S$RSUF" --workers 96 --resume ${DRYF[@]+"${DRYF[@]}"}
  done
done
stop_servers

echo "[$(date +%T)] A2. ladder plays on the weighted-rule picks (only boards not played yet)"
plays_for () { case "$1" in *_comp) echo 3 ;; *) echo 6 ;; esac; }   # composed: fresh 0-2; best of K: eval 3-5
launch_and_wait qwen3b llama8b qwen32
for S in "${SETS[@]}"; do
  [ -s "$G/${S}_selected$TAG.jsonl" ] || continue
  twice python scripts/run_solver.py --input "$G/${S}_selected$TAG.jsonl" --models qwen3b llama8b qwen32 \
    --plays "$(plays_for "$S")" --name "$S$RSUF" --workers 96 --resume ${DRYF[@]+"${DRYF[@]}"}
done
stop_servers
launch_and_wait llama70
for S in "${SETS[@]}"; do
  [ -s "$G/${S}_selected$TAG.jsonl" ] || continue
  twice python scripts/run_solver.py --input "$G/${S}_selected$TAG.jsonl" --models llama70 \
    --plays "$(plays_for "$S")" --name "$S$RSUF" --workers 64 --resume ${DRYF[@]+"${DRYF[@]}"}
done
stop_servers

if [ "${DRY:-0}" != "1" ] && [ "${SMOKE:-0}" = "1" ]; then
  echo "[$(date +%T)] smoke check: games and errors per run and model (expect 0 errors, every model present)"
  for S in "${SETS[@]}"; do
    python - "$S$RSUF" <<'PY'
import json, sys
from collections import Counter
from pathlib import Path
run = sys.argv[1]
rows = [json.loads(l) for l in Path(f"outputs/solver/{run}/results.jsonl").read_text().splitlines()] if Path(f"outputs/solver/{run}/results.jsonl").exists() else []
ok, err = Counter(r["model"] for r in rows if "error" not in r), Counter(r["model"] for r in rows if "error" in r)
print(f"  {run}: games {dict(ok)}  errors {dict(err)}")
for r in rows:
    if "error" in r:
        print("   ", r["model"], str(r["error"])[:160]); break
PY
    for F in outputs/generated/${S}_selected$TAG.jsonl outputs/generated/${S}_first$TAG.jsonl; do
      [ -s "$F" ] && echo "  $F: $(wc -l < "$F") boards"
    done
  done
elif [ "${DRY:-0}" != "1" ]; then
  for S in "${SETS[@]}"; do
    [ -s "$G/${S}_selected$TAG.jsonl" ] || continue
    case "$S" in
      *_comp) EP=0,1,2; RB=(--rank-by cand) ;;
      *) EP=3,4,5; RB=() ;;
    esac
    python scripts/select_candidates.py report --name "$S" --ladder "$LADDER" --rule "$RULE" --weighted --tag "$TAG" \
      ${RB[@]+"${RB[@]}"} --eval-plays "$EP" --requests 100
  done
fi
echo "[$(date +%T)] done"
