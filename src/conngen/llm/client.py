"""Chat client for the project's vLLM model servers, with a persistent cache.

Every component (judge panel, proposer, solvers, teacher, generator sampling)
goes through `LLM.chat`. Responses are cached in SQLite keyed by everything
that determines the output (model path, messages, sampling params, sample
index), so re-running a pipeline after a crash or a code change only pays for
calls whose inputs changed.

Sampling at temperature > 0 is made reproducible by deriving the request seed
from the cache key's sample index: sample k of a prompt is always the same
draw, and a cache hit returns exactly that draw.

Backends:
  * "openai" (default): the vLLM OpenAI-compatible HTTP API, one server per
    model as configured in configs/models.toml.
  * any callable `fn(model_name, messages, params) -> str`: used by tests and
    for dry runs without a GPU.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import sqlite3
import threading
import time
import tomllib
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable, Iterable

log = logging.getLogger("conngen.llm")

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CONFIG = ROOT / "configs" / "models.toml"
SHARED_CACHE = ROOT / "outputs" / "cache" / "llm_cache.sqlite"
# SLURM jobs point this at a node-local copy (slurm/lib.sh, scripts/cache_sync.py): SQLite on the
# cluster's shared filesystem is not safe for two jobs at once (jobs 191705/6 corrupted it).
DEFAULT_CACHE = Path(os.environ.get("CONNGEN_CACHE") or SHARED_CACHE)

Backend = Callable[[str, list[dict], dict], str]


def derive_seed(*parts: Any) -> int:
    """Stable across processes (unlike hash())."""
    return zlib.crc32(":".join(map(str, parts)).encode()) & 0x7FFFFFFF


def load_config(path: Path | str = DEFAULT_CONFIG) -> dict:
    with open(path, "rb") as f:
        return tomllib.load(f)


class ResponseCache:
    def __init__(self, path: Path | str | None):
        self.path = path
        self._lock = threading.Lock()
        if path is None:
            self._mem: dict[str, str] | None = {}
            self._db = None
            return
        self._mem = None
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(str(path), check_same_thread=False, timeout=60)
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.execute("CREATE TABLE IF NOT EXISTS cache (k TEXT PRIMARY KEY, v TEXT, t REAL)")
        self._db.commit()

    def get(self, k: str) -> str | None:
        with self._lock:
            if self._mem is not None:
                return self._mem.get(k)
            row = self._db.execute("SELECT v FROM cache WHERE k=?", (k,)).fetchone()
            return row[0] if row else None

    def put(self, k: str, v: str) -> None:
        with self._lock:
            if self._mem is not None:
                self._mem[k] = v
                return
            self._db.execute("INSERT OR REPLACE INTO cache VALUES (?,?,?)", (k, v, time.time()))
            self._db.commit()


class LLM:
    def __init__(
        self,
        config: dict | Path | str | None = None,
        cache_path: Path | str | None = DEFAULT_CACHE,
        backend: Backend | str = "openai",
        host: str | None = None,
        max_workers: int = 64,
        timeout: float = 900.0,  # queues on a shared GPU can exceed 5 min (pilot job 175926)
    ):
        self.config = config if isinstance(config, dict) else load_config(config or DEFAULT_CONFIG)
        self.models: dict[str, dict] = self.config.get("models", {})
        self.roles: dict[str, Any] = self.config.get("roles", {})
        self.cache = ResponseCache(cache_path)
        self.host = host or os.environ.get("CONNGEN_MODEL_HOST", "localhost")
        self.max_workers = max_workers
        self.timeout = timeout
        self._clients: dict[str, Any] = {}
        self._client_lock = threading.Lock()
        self.backend: Backend = self._openai_backend if backend == "openai" else backend  # type: ignore[assignment]
        self.stats = {"calls": 0, "cache_hits": 0}

    # ------------------------------------------------------------ public

    def chat(
        self,
        model: str,
        messages: list[dict],
        *,
        temperature: float = 0.0,
        max_tokens: int = 512,
        json_schema: dict | None = None,
        sample: int = 0,
        use_cache: bool = True,
        extra: dict | None = None,
    ) -> str:
        """One completion. `sample` distinguishes independent draws of the same prompt.

        `extra` goes to vLLM as extra request fields, e.g. {"top_p": 0.95,
        "chat_template_kwargs": {"enable_thinking": False}} for Qwen3."""
        if model not in self.models and not callable(self.backend):
            raise KeyError(f"unknown model {model!r}; add it to configs/models.toml")
        path = self.models.get(model, {}).get("path", model)
        params = {
            "temperature": temperature,
            "max_tokens": max_tokens,
            "json_schema": json_schema,
            "seed": derive_seed(path, sample) if temperature > 0 else 0,
        }
        if extra:  # only when set, so cache keys of earlier calls are unchanged
            params["extra"] = extra
        k = hashlib.sha256(
            json.dumps({"model": path, "messages": messages, "params": params, "sample": sample}, sort_keys=True).encode()
        ).hexdigest()
        if use_cache:
            hit = self.cache.get(k)
            if hit is not None:
                self.stats["cache_hits"] += 1
                return hit
        out = self.backend(model, messages, params)
        self.stats["calls"] += 1
        if use_cache:
            self.cache.put(k, out)
        return out

    def chat_json(self, model: str, messages: list[dict], *, json_schema: dict, retries: int = 2, **kw) -> Any:
        """Chat with guided JSON decoding; parse, retrying with fresh samples on parse failure."""
        base = kw.pop("sample", 0)
        last = ""
        for attempt in range(retries + 1):
            # Retries use distinct sample ids so they are not served the same cached bad output.
            last = self.chat(model, messages, json_schema=json_schema, sample=base + 1000 * attempt, **kw)
            parsed = parse_json(last)
            # Every schema we use is an object. Anything else (a bare number, a list) is treated as
            # unparseable and resampled: 2,854 rows salvaged by `sqlite3 .recover` from the corrupted
            # cache held integers in place of answers, and judges silently dropped out (jobs 191975/6).
            if isinstance(parsed, dict):
                return parsed
            if attempt == 0 and kw.get("temperature", 0.0) == 0.0:
                kw["temperature"] = 0.3
        raise ValueError(f"{model}: could not parse JSON from output: {last[:300]!r}")

    def map(self, fn: Callable[[Any], Any], items: Iterable[Any], max_workers: int | None = None) -> list[Any]:
        """Run fn over items concurrently (order preserved)."""
        items = list(items)
        if len(items) <= 1:
            return [fn(x) for x in items]
        with ThreadPoolExecutor(max_workers=max_workers or self.max_workers) as ex:
            return list(ex.map(fn, items))

    def role(self, name: str) -> Any:
        return self.roles[name]

    # ------------------------------------------------------------ backends

    def _client(self, model: str):
        with self._client_lock:
            if model not in self._clients:
                from openai import OpenAI

                # slurm/lib.sh shifts every server port by a per-job offset (see CONNGEN_PORT_OFFSET there).
                port = int(self.models[model]["port"]) + int(os.environ.get("CONNGEN_PORT_OFFSET") or 0)
                self._clients[model] = OpenAI(
                    base_url=f"http://{self.host}:{port}/v1", api_key="EMPTY", timeout=self.timeout, max_retries=0
                )
            return self._clients[model]

    def _openai_backend(self, model: str, messages: list[dict], params: dict) -> str:
        from openai import APIConnectionError, APITimeoutError, InternalServerError, RateLimitError

        req: dict[str, Any] = {
            "model": model,  # servers are launched with --served-model-name <table name>
            "messages": messages,
            "temperature": params["temperature"],
            "max_tokens": params["max_tokens"],
            "seed": params["seed"],
        }
        if params.get("extra"):
            req["extra_body"] = params["extra"]
        if params.get("json_schema"):
            req["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "output", "schema": params["json_schema"]},
            }
        delay = 2.0
        for attempt in range(8):
            try:
                resp = self._client(model).chat.completions.create(**req)
                return resp.choices[0].message.content or ""
            except (APIConnectionError, APITimeoutError, InternalServerError, RateLimitError) as e:
                if attempt == 7:
                    raise
                log.warning("%s: %s; retrying in %.0fs", model, type(e).__name__, delay)
                time.sleep(delay)
                delay = min(delay * 2, 60)
        raise RuntimeError("unreachable")


_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.S)


def parse_json(text: str) -> Any:
    """Parse model output as JSON, tolerating code fences and surrounding prose."""
    text = text.strip()
    for candidate in (text, *(m.group(1) for m in _FENCE.finditer(text))):
        try:
            return json.loads(candidate)
        except (json.JSONDecodeError, TypeError):
            pass
    for open_c, close_c in (("{", "}"), ("[", "]")):
        i, j = text.find(open_c), text.rfind(close_c)
        if 0 <= i < j:
            try:
                return json.loads(text[i : j + 1])
            except json.JSONDecodeError:
                pass
    return None
