#!/bin/bash
# Shared helpers for SLURM jobs.
#
#   source slurm/lib.sh
#   setup_env
#   launch_model qwen32        # reads path/port/quantization/gpu_mem from configs/models.toml
#   wait_ready  qwen32
#   ...run python...
#
# Servers on one GPU are launched one at a time (launch, wait until healthy,
# then the next) so vLLM's memory profiling of one server never races another.

set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
cd "$PROJECT_DIR"
mkdir -p logs

SERVER_PIDS=()
SERVER_NAMES=()

setup_env () {
  module load cuda/12.6 2>/dev/null || true
  # OpenCV comes from the module system on this cluster (pip ships a dummy wheel);
  # vLLM needs it for Gemma's image processor. Must load BEFORE the venv.
  # Pin a version with: sbatch --export=ALL,OPENCV_MODULE=opencv/<version> ...
  module load gcc "${OPENCV_MODULE:-opencv}" 2>/dev/null || echo "WARNING: could not load ${OPENCV_MODULE:-opencv} module"
  export CUDA_HOME="${CUDA_PATH:-${CUDA_HOME:-}}"
  # Token from a one-time `hf auth login` on the cluster (needed for gated Gemma).
  export HF_HOME="${HF_HOME:-$PROJECT_DIR/.cache/huggingface}"
  export HF_TOKEN_PATH="${HF_TOKEN_PATH:-$HOME/.cache/huggingface/token}"
  export CONNGEN_VLLM_CACHE="${CONNGEN_VLLM_CACHE:-$PROJECT_DIR/.cache/vllm}"
  export PYTHONPATH="$PROJECT_DIR/src${PYTHONPATH:+:$PYTHONPATH}"
  export PYTHONUNBUFFERED=1
  # Per-job port offset: vLLM binds with SO_REUSEPORT, so a second job on the same node can bind
  # the same port silently and the two jobs end up sharing (and killing) each other's servers
  # (jobs 202588/9). The client adds the same offset (conngen.llm.client).
  export CONNGEN_PORT_OFFSET="${CONNGEN_PORT_OFFSET:-$(( (${SLURM_JOB_ID:-0} % 300) * 10 ))}"
  # Activate the environment that has requirements.txt installed.
  if [ -n "${CONNGEN_VENV:-}" ]; then
    # shellcheck disable=SC1091
    source "$CONNGEN_VENV/bin/activate"
  elif [ -f "$PROJECT_DIR/.venv-cluster/bin/activate" ]; then
    # shellcheck disable=SC1091
    source "$PROJECT_DIR/.venv-cluster/bin/activate"
  fi
  cache_checkout
}

# model_field <name> <field> [default]
model_field () {
  python - "$1" "$2" "${3:-}" <<'PY'
import sys, tomllib
name, field, default = sys.argv[1:4]
with open("configs/models.toml", "rb") as f:
    cfg = tomllib.load(f)
print(cfg["models"][name].get(field, default))
PY
}

# launch_model <name> [gpu]
launch_model () {
  local name=$1 gpu=${2:-0}
  local path port quant mem maxlen
  path=$(model_field "$name" path)
  port=$(( $(model_field "$name" port) + ${CONNGEN_PORT_OFFSET:-0} ))
  if curl -sf "http://localhost:$port/health" >/dev/null 2>&1; then
    echo "ERROR: something already serves port $port on $(hostname); refusing to share it" >&2
    exit 1
  fi
  quant=$(model_field "$name" quantization "")
  mem=$(model_field "$name" gpu_mem 0.90)
  maxlen=$(model_field "$name" max_model_len 4096)
  local extra=()
  [ -n "$quant" ] && extra+=(--quantization "$quant")
  # Extra vLLM flags for this launch only, e.g. VLLM_EXTRA_ARGS="--enable-lora ..." (slurm/stage1.sh).
  # shellcheck disable=SC2206
  [ -n "${VLLM_EXTRA_ARGS:-}" ] && extra+=(${VLLM_EXTRA_ARGS})
  # Per-model flags from configs/models.toml (vllm_args, space-separated, no spaces inside one flag).
  local margs
  margs=$(model_field "$name" vllm_args "")
  # shellcheck disable=SC2206
  [ -n "$margs" ] && extra+=($margs)
  CUDA_VISIBLE_DEVICES=$gpu VLLM_CACHE_ROOT="$CONNGEN_VLLM_CACHE/$name" vllm serve "$path" \
    --port "$port" \
    --served-model-name "$name" \
    --trust-remote-code \
    --max-model-len "$maxlen" \
    --gpu-memory-utilization "$mem" \
    --enable-prefix-caching \
    "${extra[@]}" \
    > "logs/vllm_${name}_${SLURM_JOB_ID:-local}.log" 2>&1 &
  SERVER_PIDS+=($!)
  SERVER_NAMES+=("$name")
  echo "[$(date +%T)] launched $name ($path) gpu=$gpu port=$port quant=${quant:-none} mem=$mem pid=$!"
}

# wait_ready <name> [timeout_s]: poll /health; fail fast if the process dies.
wait_ready () {
  local name=$1 timeout=${2:-1200} port pid="" i
  port=$(( $(model_field "$name" port) + ${CONNGEN_PORT_OFFSET:-0} ))
  for i in "${!SERVER_NAMES[@]}"; do
    [ "${SERVER_NAMES[$i]}" = "$name" ] && pid=${SERVER_PIDS[$i]}
  done
  local elapsed=0
  while ! curl -sf "http://localhost:$port/health" >/dev/null 2>&1; do
    if [ -n "$pid" ] && ! kill -0 "$pid" 2>/dev/null; then
      echo "ERROR: $name died while loading. Last 40 lines:" >&2
      tail -n 40 "logs/vllm_${name}_${SLURM_JOB_ID:-local}.log" >&2
      exit 1
    fi
    if [ "$elapsed" -ge "$timeout" ]; then
      echo "ERROR: $name not ready after ${timeout}s" >&2
      tail -n 40 "logs/vllm_${name}_${SLURM_JOB_ID:-local}.log" >&2
      exit 1
    fi
    sleep 5
    elapsed=$((elapsed + 5))
  done
  echo "[$(date +%T)] $name ready after ${elapsed}s"
}

# launch_and_wait <name>...: sequential bring-up on GPU 0.
launch_and_wait () {
  local n
  for n in "$@"; do
    launch_model "$n" 0
    wait_ready "$n"
  done
  nvidia-smi --query-gpu=memory.used,memory.total --format=csv || true
}

cleanup_servers () {
  if [ "${#SERVER_PIDS[@]}" -gt 0 ]; then
    echo "stopping servers: ${SERVER_NAMES[*]}"
    kill "${SERVER_PIDS[@]}" 2>/dev/null || true
    wait 2>/dev/null || true
  fi
}

# stop_servers: stop every server this job started (e.g. the 70B teacher before the judges load).
stop_servers () {
  cleanup_servers
  SERVER_PIDS=()
  SERVER_NAMES=()
  sleep 10  # let the GPU memory free up
  nvidia-smi --query-gpu=memory.used,memory.total --format=csv || true
}

# Each job works on a node-local copy of the LLM response cache and merges it back on exit
# (scripts/cache_sync.py): SQLite on the shared filesystem broke when two jobs wrote it at once.
cache_checkout () {
  local dir="${SLURM_TMPDIR:-/tmp}/conngen_${SLURM_JOB_ID:-$$}"
  export CONNGEN_CACHE="$dir/llm_cache.sqlite"
  python scripts/cache_sync.py checkout "$CONNGEN_CACHE"
}

cache_checkin () {
  if [ -n "${CONNGEN_CACHE:-}" ] && [ -f "$CONNGEN_CACHE" ]; then
    python scripts/cache_sync.py checkin "$CONNGEN_CACHE" || echo "WARNING: cache checkin failed; local copy kept at $CONNGEN_CACHE"
  fi
}

on_exit () {
  cleanup_servers
  cache_checkin
}
trap on_exit EXIT
trap 'exit 143' TERM  # time limit / scancel: exit through on_exit so the cache still merges back
