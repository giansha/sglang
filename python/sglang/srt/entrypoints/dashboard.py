"""Built-in hardware + Prefill/Decode (PD) visual telemetry dashboard for SGLang."""

from __future__ import annotations

import asyncio
import logging
import os
import re
import subprocess
import time
from collections import deque
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse

logger = logging.getLogger(__name__)

_BOOT_TIME = time.time()
_GPU_CACHE: Dict[str, Any] = {"ts": 0.0, "data": None}
_ENGINE_STATE_CACHE: Dict[str, Any] = {"ts": 0.0, "st0": {}}
_PREV_COUNTERS: Dict[str, float] = {
    "ts": 0.0,
    "prompt_tokens": 0.0,
    "gen_tokens": 0.0,
    "cached_tokens": 0.0,
}

_HISTORY_MAXLEN = 120
_HISTORY: deque[Dict[str, Any]] = deque(maxlen=_HISTORY_MAXLEN)
_LATEST_SNAPSHOT: Dict[str, Any] = {"mono": 0.0, "payload": None}
_LAST_HIST_MONO: float = 0.0
_SAMPLER_TASK: Optional[asyncio.Task] = None
_SNAPSHOT_LOCK: Optional[asyncio.Lock] = None
_SNAPSHOT_LOCK_LOOP: Optional[asyncio.AbstractEventLoop] = None

_BATCH_LINE_RE = re.compile(
    r"\[(?P<ts>[\d\-: ]+?)(?:\s+PID\d+)?\]\s+(?P<kind>Prefill batch|Decode batch)(?:\s+\[\d+\])?,\s+(?P<body>.+)"
)
_BATCH_FIELD_RES = {
    "new_seq": re.compile(r"#new-seq:\s*(\d+)"),
    "new_token": re.compile(r"#new-token:\s*(\d+)"),
    "cached_token": re.compile(r"#cached-token:\s*(\d+)"),
    "running_req": re.compile(r"#running-req:\s*(\d+)"),
    "queue_req": re.compile(r"#queue-req:\s*(\d+)"),
    "input_tps": re.compile(r"input throughput \(token/s\):\s*([\d.]+)"),
    "gen_tps": re.compile(r"gen throughput \(token/s\):\s*([\d.]+)"),
    "token_usage": re.compile(r"(?:full )?token usage:\s*([\d.]+)"),
    "mamba_usage": re.compile(r"mamba usage:\s*([\d.]+)"),
    "accept_len": re.compile(r"accept len(?:gth)?:\s*([\d.]+)"),
    "accept_rate": re.compile(r"accept rate:\s*([\d.]+)"),
    "cache_hit": re.compile(r"cache hit rate:\s*([\d.]+)"),
}


def _safe_float(val: Any, default: Optional[float] = None) -> Optional[float]:
    if val is None:
        return default
    s = str(val).strip()
    if not s or s.upper() in ("N/A", "[N/A]", "NONE", "NAN"):
        return default
    try:
        return float(s)
    except ValueError:
        return default


def _get_snapshot_lock() -> asyncio.Lock:
    global _SNAPSHOT_LOCK, _SNAPSHOT_LOCK_LOOP
    loop = asyncio.get_running_loop()
    if _SNAPSHOT_LOCK is None or _SNAPSHOT_LOCK_LOOP is not loop:
        _SNAPSHOT_LOCK = asyncio.Lock()
        _SNAPSHOT_LOCK_LOOP = loop
    return _SNAPSHOT_LOCK


def _query_gpu_sync() -> List[Dict[str, Any]]:
    now = time.monotonic()
    if _GPU_CACHE["data"] is not None and (now - _GPU_CACHE["ts"]) < 0.4:
        return _GPU_CACHE["data"]

    fields = [
        "index",
        "name",
        "utilization.gpu",
        "utilization.memory",
        "memory.used",
        "memory.free",
        "memory.total",
        "temperature.gpu",
        "power.draw",
        "power.limit",
        "clocks.current.sm",
        "clocks.current.memory",
        "fan.speed",
    ]
    gpus: List[Dict[str, Any]] = []
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                f"--query-gpu={','.join(fields)}",
                "--format=csv,noheader,nounits",
            ],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=2.0,
        )
        for line in out.strip().splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) < len(fields):
                continue
            mem_used = _safe_float(parts[4], 0.0) or 0.0
            mem_free = _safe_float(parts[5], 0.0) or 0.0
            mem_total = _safe_float(parts[6], 0.0) or 0.0
            gpus.append(
                {
                    "index": int(_safe_float(parts[0], 0) or 0),
                    "name": parts[1],
                    "util_gpu_pct": _safe_float(parts[2]),
                    "util_mem_pct": _safe_float(parts[3]),
                    "mem_used_mib": mem_used,
                    "mem_free_mib": mem_free,
                    "mem_total_mib": mem_total,
                    "mem_used_pct": round(mem_used / mem_total * 100.0, 1)
                    if mem_total > 0
                    else 0.0,
                    "temp_c": _safe_float(parts[7]),
                    "power_w": _safe_float(parts[8]),
                    "power_limit_w": _safe_float(parts[9]),
                    "clock_sm_mhz": _safe_float(parts[10]),
                    "clock_mem_mhz": _safe_float(parts[11]),
                    "fan_pct": _safe_float(parts[12]),
                }
            )
    except Exception:
        pass

    _GPU_CACHE["ts"] = now
    _GPU_CACHE["data"] = gpus
    return gpus


def _query_host_memory_sync() -> Dict[str, Any]:
    meminfo: Dict[str, int] = {}
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as f:
            for line in f:
                if ":" not in line:
                    continue
                k, v = line.split(":", 1)
                parts = v.strip().split()
                if parts:
                    meminfo[k] = int(parts[0])  # KiB
    except Exception:
        pass

    total_gib = meminfo.get("MemTotal", 0) / (1024 * 1024)
    avail_gib = meminfo.get("MemAvailable", 0) / (1024 * 1024)
    used_gib = max(0.0, total_gib - avail_gib)

    sglang_rss_kib = 0
    sglang_lck_kib = 0
    try:
        for entry in os.scandir("/proc"):
            if not entry.name.isdigit():
                continue
            try:
                with open(f"/proc/{entry.name}/cmdline", "rb") as cf:
                    cmd = cf.read()
                if b"sglang" not in cmd:
                    continue
                with open(f"/proc/{entry.name}/status", "r", encoding="utf-8") as sf:
                    for line in sf:
                        if line.startswith("VmRSS:"):
                            sglang_rss_kib += int(line.split()[1])
                        elif line.startswith("VmLck:"):
                            sglang_lck_kib += int(line.split()[1])
            except Exception:
                continue
    except Exception:
        pass

    load_avg = [0.0, 0.0, 0.0]
    try:
        load_avg = [round(x, 2) for x in os.getloadavg()]
    except Exception:
        pass

    return {
        "ram_total_gib": round(total_gib, 2),
        "ram_used_gib": round(used_gib, 2),
        "ram_avail_gib": round(avail_gib, 2),
        "ram_used_pct": round(used_gib / total_gib * 100.0, 1) if total_gib > 0 else 0.0,
        "sglang_rss_gib": round(sglang_rss_kib / (1024 * 1024), 2),
        "sglang_pinned_gib": round(sglang_lck_kib / (1024 * 1024), 2),
        "cpu_count": os.cpu_count() or 0,
        "load_avg": load_avg,
    }


def _collect_prometheus_metrics() -> Dict[str, Any]:
    """Read live SGLang scheduler & server metrics from the multiprocess registry."""
    metrics: Dict[str, float] = {}
    hist_sums: Dict[str, float] = {}
    hist_counts: Dict[str, float] = {}
    enabled = False

    try:
        from prometheus_client import REGISTRY, CollectorRegistry, multiprocess

        if os.environ.get("PROMETHEUS_MULTIPROC_DIR"):
            reg = CollectorRegistry()
            multiprocess.MultiProcessCollector(reg)
            families = list(reg.collect())
        else:
            families = list(REGISTRY.collect())

        for fam in families:
            if not fam.name.startswith("sglang:"):
                continue
            enabled = True
            for sample in fam.samples:
                name = sample.name
                val = float(sample.value)
                if name.endswith("_sum"):
                    base = name[:-4]
                    hist_sums[base] = hist_sums.get(base, 0.0) + val
                elif name.endswith("_count"):
                    base = name[:-6]
                    hist_counts[base] = hist_counts.get(base, 0.0) + val
                elif name.endswith("_bucket") or name.endswith("_created"):
                    continue
                else:
                    if name in (
                        "sglang:gen_throughput",
                        "sglang:token_usage",
                        "sglang:full_token_usage",
                        "sglang:mamba_usage",
                        "sglang:cache_hit_rate",
                        "sglang:spec_accept_length",
                        "sglang:spec_accept_rate",
                        "sglang:spec_block_accept_length",
                    ):
                        metrics[name] = max(metrics.get(name, 0.0), val)
                    else:
                        metrics[name] = metrics.get(name, 0.0) + val
    except Exception:
        pass

    def avg_ms(base_name: str) -> Optional[float]:
        cnt = hist_counts.get(base_name, 0.0)
        if cnt <= 0:
            return None
        return round((hist_sums.get(base_name, 0.0) / cnt) * 1000.0, 2)

    now = time.monotonic()
    prompt_total = metrics.get("sglang:prompt_tokens_total", 0.0)
    gen_total = metrics.get("sglang:generation_tokens_total", 0.0)
    cached_total = metrics.get("sglang:cached_tokens_total", 0.0)

    prefill_tps = 0.0
    decode_tps_delta = 0.0
    if _PREV_COUNTERS["ts"] > 0:
        dt = max(now - _PREV_COUNTERS["ts"], 0.1)
        dp = max(0.0, prompt_total - _PREV_COUNTERS["prompt_tokens"])
        dg = max(0.0, gen_total - _PREV_COUNTERS["gen_tokens"])
        prefill_tps = round(dp / dt, 1)
        decode_tps_delta = round(dg / dt, 1)

    _PREV_COUNTERS["ts"] = now
    _PREV_COUNTERS["prompt_tokens"] = prompt_total
    _PREV_COUNTERS["gen_tokens"] = gen_total
    _PREV_COUNTERS["cached_tokens"] = cached_total

    gauge_hit_rate = metrics.get("sglang:cache_hit_rate", 0.0)
    cum_hit_rate = (
        min(1.0, max(0.0, cached_total / prompt_total))
        if prompt_total > 0
        else 0.0
    )
    effective_hit_rate = gauge_hit_rate if gauge_hit_rate > 0 else cum_hit_rate

    return {
        "enabled": enabled,
        "num_running_reqs": int(metrics.get("sglang:num_running_reqs", 0)),
        "num_queue_reqs": int(metrics.get("sglang:num_queue_reqs", 0)),
        "http_requests_active": int(metrics.get("sglang:http_requests_active", 0)),
        "gen_throughput_tps": round(metrics.get("sglang:gen_throughput", 0.0), 2),
        "prefill_tps_delta": prefill_tps,
        "decode_tps_delta": decode_tps_delta,
        "token_usage": round(metrics.get("sglang:token_usage", 0.0), 4),
        "full_token_usage": round(metrics.get("sglang:full_token_usage", 0.0), 4),
        "mamba_usage": round(metrics.get("sglang:mamba_usage", 0.0), 4),
        "num_used_tokens": int(metrics.get("sglang:num_used_tokens", 0)),
        "kv_used_tokens": int(metrics.get("sglang:kv_used_tokens", 0)),
        "kv_available_tokens": int(metrics.get("sglang:kv_available_tokens", 0)),
        "kv_evictable_tokens": int(metrics.get("sglang:kv_evictable_tokens", 0)),
        "mamba_used_tokens": int(metrics.get("sglang:mamba_used_tokens", 0)),
        "mamba_available_tokens": int(metrics.get("sglang:mamba_available_tokens", 0)),
        "mamba_evictable_tokens": int(metrics.get("sglang:mamba_evictable_tokens", 0)),
        "cache_hit_rate": round(effective_hit_rate, 4),
        "cache_hit_rate_cumulative": round(cum_hit_rate, 4),
        "spec_accept_length": round(metrics.get("sglang:spec_accept_length", 0.0), 2),
        "spec_accept_rate": round(metrics.get("sglang:spec_accept_rate", 0.0), 4),
        "prompt_tokens_total": int(prompt_total),
        "generation_tokens_total": int(gen_total),
        "cached_tokens_total": int(cached_total),
        "ttft_avg_ms": avg_ms("sglang:time_to_first_token_seconds"),
        "itl_avg_ms": avg_ms("sglang:inter_token_latency_seconds"),
        "e2e_avg_ms": avg_ms("sglang:e2e_request_latency_seconds"),
    }


def _parse_batch_detail(detail: str) -> Dict[str, Any]:
    parsed: Dict[str, Any] = {}
    for key, regex in _BATCH_FIELD_RES.items():
        m = regex.search(detail)
        if m:
            raw = m.group(1)
            parsed[key] = float(raw) if "." in raw else int(raw)
    return parsed


def _read_recent_batches_sync(limit: int = 24) -> List[Dict[str, Any]]:
    log_path = os.environ.get("SGLANG_DASHBOARD_LOG_PATH", "/opt/qwen4/sglang.log")
    if not log_path or not os.path.exists(log_path):
        return []
    events: deque[Dict[str, Any]] = deque(maxlen=limit)
    try:
        with open(log_path, "rb") as f:
            f.seek(0, os.SEEK_END)
            size = f.tell()
            read_size = min(size, 131072)
            f.seek(size - read_size)
            chunk = f.read().decode("utf-8", errors="ignore")
        for line in chunk.splitlines():
            m = _BATCH_LINE_RE.search(line)
            if m:
                detail = m.group("body").strip()
                events.append(
                    {
                        "ts": m.group("ts").strip(),
                        "kind": "PREFILL"
                        if m.group("kind").startswith("Prefill")
                        else "DECODE",
                        "detail": detail,
                        "parsed": _parse_batch_detail(detail),
                    }
                )
    except Exception:
        pass
    return list(reversed(events))


def _derive_pd_phase(prom: Dict[str, Any], recent_batches: List[Dict[str, Any]]) -> str:
    running = prom.get("num_running_reqs", 0)
    queued = prom.get("num_queue_reqs", 0)
    active_http = prom.get("http_requests_active", 0)
    prefill_tps = prom.get("prefill_tps_delta", 0.0)
    decode_tps = prom.get("decode_tps_delta", 0.0)

    if prefill_tps > 0 and decode_tps > 0:
        return "PREFILL + DECODE"
    if prefill_tps > 0:
        return "PREFILL"
    if decode_tps > 0 or (running > 0 and prom.get("gen_throughput_tps", 0.0) > 0):
        return "DECODE"
    if running > 0 or queued > 0 or active_http > 1:
        if recent_batches:
            return recent_batches[0]["kind"]
        return "ACTIVE"
    return "IDLE"


def _make_history_point(
    now_wall: float,
    pd_phase: str,
    engine_info: Dict[str, Any],
    gpus: List[Dict[str, Any]],
    prom: Dict[str, Any],
) -> Dict[str, Any]:
    g = gpus[0] if gpus else {}
    live_dec = (
        prom.get("gen_throughput_tps", 0.0)
        if prom.get("gen_throughput_tps", 0.0) > 0
        else prom.get("decode_tps_delta", 0.0)
    )
    cap = engine_info.get("max_total_tokens") or 1
    used_tok = prom.get("kv_used_tokens") or prom.get("num_used_tokens") or 0
    kv_pct = (
        prom.get("full_token_usage")
        or prom.get("token_usage")
        or (used_tok / cap)
    ) * 100.0
    power_w = g.get("power_w") or 0.0
    power_lim = g.get("power_limit_w") or 0.0
    power_pct = round(power_w / power_lim * 100.0, 1) if power_lim > 0 else 0.0
    acc_len = prom.get("spec_accept_length") or engine_info.get("avg_spec_accept_length") or 0.0

    return {
        "ts": round(now_wall, 1),
        "phase": pd_phase,
        "decode_tps": round(float(live_dec), 2),
        "prefill_tps": round(float(prom.get("prefill_tps_delta") or 0.0), 2),
        "gpu_util": round(float(g.get("util_gpu_pct") or 0.0), 1),
        "mem_util": round(float(g.get("util_mem_pct") or 0.0), 1),
        "vram_pct": round(float(g.get("mem_used_pct") or 0.0), 1),
        "temp_c": round(float(g.get("temp_c") or 0.0), 1),
        "power_w": round(float(power_w), 1),
        "power_pct": power_pct,
        "kv_pct": round(float(kv_pct), 2),
        "mamba_pct": round(float((prom.get("mamba_usage") or 0.0) * 100.0), 2),
        "spec_accept_len": round(float(acc_len), 2),
    }


async def _capture_snapshot(get_global_state: Any, force: bool = False) -> Dict[str, Any]:
    global _LAST_HIST_MONO
    lock = _get_snapshot_lock()
    async with lock:
        now_mono = time.monotonic()
        if (
            not force
            and _LATEST_SNAPSHOT["payload"] is not None
            and (now_mono - _LATEST_SNAPSHOT["mono"]) < 0.7
        ):
            return _LATEST_SNAPSHOT["payload"]

        gpus_task = asyncio.to_thread(_query_gpu_sync)
        host_task = asyncio.to_thread(_query_host_memory_sync)
        prom_task = asyncio.to_thread(_collect_prometheus_metrics)
        batches_task = asyncio.to_thread(_read_recent_batches_sync, 24)

        gpus, host, prom, recent_batches = await asyncio.gather(
            gpus_task, host_task, prom_task, batches_task
        )

        engine_info: Dict[str, Any] = {}
        try:
            global_state = (
                get_global_state() if callable(get_global_state) else get_global_state
            )
            tm = getattr(global_state, "tokenizer_manager", None)
            if tm is not None:
                sa = tm.server_args
                if (now_mono - _ENGINE_STATE_CACHE["ts"]) >= 10.0 or not _ENGINE_STATE_CACHE["st0"]:
                    try:
                        internal_states = await asyncio.wait_for(
                            tm.get_internal_state(), timeout=1.5
                        )
                        if internal_states:
                            _ENGINE_STATE_CACHE["st0"] = internal_states[0]
                            _ENGINE_STATE_CACHE["ts"] = now_mono
                    except Exception:
                        pass
                st0 = _ENGINE_STATE_CACHE["st0"] or {}
                mem_usage = st0.get("memory_usage", {}) or {}
                engine_info = {
                    "model": sa.served_model_name or sa.model_path,
                    "context_length": sa.context_length,
                    "max_total_tokens": mem_usage.get("token_capacity")
                    or sa.max_total_tokens,
                    "kv_cache_dtype": sa.kv_cache_dtype,
                    "qsa_indexer_dtype": getattr(sa, "qsa_indexer_dtype", None),
                    "speculative_algorithm": sa.speculative_algorithm,
                    "chunked_prefill_size": sa.chunked_prefill_size,
                    "max_running_requests": st0.get(
                        "effective_max_running_requests_per_dp"
                    )
                    or sa.max_running_requests,
                    "last_gen_throughput": round(
                        float(st0.get("last_gen_throughput") or 0.0), 2
                    ),
                    "avg_spec_accept_length": round(
                        float(st0.get("avg_spec_accept_length") or 0.0), 2
                    ),
                    "memory_usage": mem_usage,
                    "offloads": {
                        "ple_pinned": bool(getattr(sa, "ple_offload_embedding", False)),
                        "embed_tokens_pinned": os.environ.get(
                            "SGLANG_QWEN4_OFFLOAD_EMBED_TOKENS", "0"
                        ).lower()
                        in ("1", "true", "yes", "on"),
                        "visual_on_demand": os.environ.get(
                            "SGLANG_QWEN4_OFFLOAD_VISUAL", "0"
                        ).lower()
                        in ("1", "true", "yes", "on"),
                        "dflash_kv_ring": os.environ.get(
                            "SGLANG_ENABLE_DFLASH_DRAFT_KV_RING", "0"
                        ).lower()
                        in ("1", "true", "yes", "on"),
                    },
                }
        except Exception as exc:
            engine_info = {"error": str(exc)}

        now_wall = time.time()
        pd_phase = _derive_pd_phase(prom, recent_batches)
        point = _make_history_point(now_wall, pd_phase, engine_info, gpus, prom)

        if not _HISTORY or (now_mono - _LAST_HIST_MONO) >= 1.0:
            _HISTORY.append(point)
            _LAST_HIST_MONO = now_mono

        payload = {
            "timestamp": now_wall,
            "uptime_sec": int(now_wall - _BOOT_TIME),
            "pd_phase": pd_phase,
            "engine": engine_info,
            "gpus": gpus,
            "host": host,
            "metrics": prom,
            "recent_batches": recent_batches,
            "point": point,
        }
        _LATEST_SNAPSHOT["mono"] = now_mono
        _LATEST_SNAPSHOT["payload"] = payload
        return payload


async def _background_sampler(get_global_state: Any) -> None:
    while True:
        try:
            await asyncio.sleep(2.0)
            await _capture_snapshot(get_global_state, force=False)
        except asyncio.CancelledError:
            break
        except Exception:
            await asyncio.sleep(2.0)


def _ensure_background_sampler(get_global_state: Any) -> None:
    global _SAMPLER_TASK
    try:
        if _SAMPLER_TASK is None or _SAMPLER_TASK.done():
            _SAMPLER_TASK = asyncio.create_task(_background_sampler(get_global_state))
    except RuntimeError:
        pass


class _DashboardAccessLogFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        try:
            msg = record.getMessage()
            if "/dashboard/api/telemetry" in msg and " 200" in msg:
                return False
        except Exception:
            pass
        return True


def register_dashboard_routes(app: FastAPI, get_global_state: Any) -> None:
    """Mount /dashboard and /dashboard/api/telemetry directly onto SGLang's FastAPI app."""
    access_logger = logging.getLogger("uvicorn.access")
    if not any(isinstance(f, _DashboardAccessLogFilter) for f in access_logger.filters):
        access_logger.addFilter(_DashboardAccessLogFilter())

    @app.get("/dashboard", response_class=HTMLResponse, include_in_schema=False)
    async def dashboard_page():
        _ensure_background_sampler(get_global_state)
        return HTMLResponse(content=_DASHBOARD_HTML)

    @app.get("/dashboard/api/telemetry", include_in_schema=False)
    async def dashboard_telemetry(request: Request):
        _ensure_background_sampler(get_global_state)
        payload = await _capture_snapshot(get_global_state, force=False)
        include_hist = request.query_params.get("include_history") in (
            "1",
            "true",
            "yes",
        )
        if include_hist:
            resp = dict(payload)
            resp["history"] = list(_HISTORY)
            return JSONResponse(resp)
        return JSONResponse(payload)


_DASHBOARD_HTML = """<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>SGLang Qwen4 · Hardware &amp; PD Telemetry</title>
<style>
  :root {
    --bg: #070b12;
    --bg-grad-1: rgba(56, 189, 248, 0.08);
    --bg-grad-2: rgba(139, 92, 246, 0.07);
    --card: rgba(15, 23, 38, 0.86);
    --card-2: rgba(21, 31, 50, 0.72);
    --border: rgba(148, 163, 184, 0.14);
    --border-strong: rgba(148, 163, 184, 0.24);
    --text: #edf2f9;
    --text-dim: #94a3b8;
    --text-muted: #64748b;
    --cyan: #38bdf8;
    --emerald: #10b981;
    --teal: #2dd4bf;
    --indigo: #818cf8;
    --violet: #c084fc;
    --amber: #f59e0b;
    --rose: #fb7185;
    --track: rgba(30, 41, 59, 0.9);
  }
  * { box-sizing: border-box; }
  html, body { height: 100%; }
  body {
    margin: 0;
    padding: 18px 22px 34px;
    background:
      radial-gradient(900px 420px at 8% -5%, var(--bg-grad-1), transparent 70%),
      radial-gradient(800px 380px at 92% -10%, var(--bg-grad-2), transparent 70%),
      var(--bg);
    color: var(--text);
    font-family: "Inter", ui-sans-serif, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "PingFang SC", "Microsoft YaHei", sans-serif;
    font-size: 13px;
    line-height: 1.45;
    -webkit-font-smoothing: antialiased;
  }
  .mono {
    font-family: "JetBrains Mono", ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    font-variant-numeric: tabular-nums;
  }
  .wrap { max-width: 1520px; margin: 0 auto; }

  /* Header */
  header {
    display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between;
    gap: 12px; padding: 12px 18px;
    background: linear-gradient(180deg, rgba(20, 30, 48, 0.92), rgba(13, 20, 34, 0.92));
    border: 1px solid var(--border);
    border-radius: 14px;
    box-shadow: 0 12px 32px rgba(0, 0, 0, 0.35), inset 0 1px 0 rgba(255, 255, 255, 0.05);
    margin-bottom: 14px;
    backdrop-filter: blur(10px);
  }
  .brand { display: flex; align-items: center; gap: 11px; flex-wrap: wrap; }
  .logo {
    width: 32px; height: 32px; border-radius: 9px;
    background: linear-gradient(135deg, rgba(56,189,248,.22), rgba(129,140,248,.28));
    border: 1px solid rgba(56,189,248,.38);
    display: grid; place-items: center;
    box-shadow: 0 0 18px rgba(56,189,248,.18);
  }
  h1 { margin: 0; font-size: 16px; font-weight: 700; letter-spacing: 0.2px; }
  .subtitle { font-size: 11px; color: var(--text-dim); margin-top: 1px; }

  .pill {
    display: inline-flex; align-items: center; gap: 6px;
    padding: 4px 10px; border-radius: 999px; font-size: 11px; font-weight: 600;
    background: rgba(30, 41, 59, 0.7); border: 1px solid var(--border); color: var(--text-dim);
    white-space: nowrap;
  }
  .pill.emerald { color: #6ee7b7; border-color: rgba(16,185,129,.45); background: rgba(16,185,129,.12); }
  .pill.cyan { color: #7dd3fc; border-color: rgba(56,189,248,.45); background: rgba(56,189,248,.12); }
  .pill.amber { color: #fcd34d; border-color: rgba(245,158,11,.5); background: rgba(245,158,11,.13); }
  .pill.violet { color: #e9d5ff; border-color: rgba(192,132,252,.45); background: rgba(192,132,252,.13); }
  .pill.rose { color: #fecdd3; border-color: rgba(251,113,133,.5); background: rgba(251,113,133,.14); }
  .dot { width: 7px; height: 7px; border-radius: 50%; background: currentColor; position: relative; }
  .pulse .dot::after {
    content: ""; position: absolute; inset: -4px; border-radius: 50%;
    border: 2px solid currentColor; opacity: 0.5;
    animation: ping 1.4s cubic-bezier(0,0,0.2,1) infinite;
  }
  @keyframes ping { 0% { transform: scale(0.75); opacity: 0.7; } 100% { transform: scale(1.9); opacity: 0; } }

  .controls { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
  select, button, .btn-link {
    background: var(--card-2); color: var(--text); border: 1px solid var(--border);
    border-radius: 8px; padding: 6px 10px; font-size: 12px; cursor: pointer;
    text-decoration: none; transition: border-color .18s, background .18s;
  }
  select:hover, button:hover, .btn-link:hover {
    border-color: rgba(56,189,248,.55); background: rgba(30, 41, 59, 0.9);
  }
  button.active { border-color: var(--cyan); color: var(--cyan); background: rgba(56,189,248,.12); }

  /* Grid System */
  .grid { display: grid; gap: 14px; margin-bottom: 14px; }
  .g-hw { grid-template-columns: 7fr 5fr; }
  .g-2 { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  .g-3 { grid-template-columns: repeat(3, minmax(0, 1fr)); }
  @media (max-width: 1180px) {
    .g-hw, .g-3 { grid-template-columns: 1fr; }
  }
  @media (max-width: 860px) {
    .g-2 { grid-template-columns: 1fr; }
  }

  /* Cards */
  .card {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 16px 18px;
    box-shadow: 0 10px 28px rgba(0, 0, 0, 0.28), inset 0 1px 0 rgba(255, 255, 255, 0.04);
    position: relative;
  }
  .card-head {
    display: flex; align-items: center; justify-content: space-between; gap: 10px;
    margin-bottom: 14px; flex-wrap: wrap;
  }
  .card-title {
    font-size: 11.5px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.85px;
    color: var(--text-dim); display: flex; align-items: center; gap: 8px;
  }
  .card-title .accent-bar {
    width: 3px; height: 13px; border-radius: 2px; background: var(--cyan);
  }
  .card-meta { font-size: 11.5px; color: var(--text-muted); }

  /* Radial Gauges */
  .gauges-row {
    display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 10px;
    margin-bottom: 16px;
  }
  @media (max-width: 680px) { .gauges-row { grid-template-columns: repeat(2, 1fr); } }
  .gauge-tile {
    background: rgba(10, 16, 28, 0.65);
    border: 1px solid rgba(148, 163, 184, 0.1);
    border-radius: 12px;
    padding: 10px 8px 11px;
    display: flex; flex-direction: column; align-items: center;
  }
  .gauge-svg { width: 108px; height: 108px; display: block; overflow: visible; }
  .gauge-track { fill: none; stroke: rgba(30, 41, 59, 0.95); stroke-width: 8.5; stroke-linecap: round; }
  .gauge-val { fill: none; stroke-width: 8.5; stroke-linecap: round; transition: stroke-dashoffset .45s cubic-bezier(.22,1,.36,1), stroke .3s; }
  .gauge-num { font-size: 18px; font-weight: 700; fill: var(--text); text-anchor: middle; dominant-baseline: central; }
  .gauge-unit { font-size: 10px; fill: var(--text-dim); text-anchor: middle; }
  .gauge-label { font-size: 11px; font-weight: 600; color: var(--text-dim); margin-top: 2px; }
  .gauge-sub { font-size: 11px; color: var(--text-muted); margin-top: 2px; text-align: center; }

  /* Stacked Allocation Bar */
  .alloc-wrap {
    background: rgba(10, 16, 28, 0.6);
    border: 1px solid rgba(148, 163, 184, 0.1);
    border-radius: 11px;
    padding: 11px 13px;
  }
  .alloc-head {
    display: flex; justify-content: space-between; align-items: baseline;
    font-size: 11.5px; color: var(--text-dim); margin-bottom: 8px;
  }
  .stack-bar {
    height: 14px; width: 100%; border-radius: 999px; overflow: hidden;
    display: flex; background: var(--track);
    border: 1px solid rgba(148, 163, 184, 0.12);
    gap: 1.5px; padding: 1.5px;
  }
  .stack-seg {
    height: 100%; border-radius: 999px; transition: width .4s ease;
    min-width: 0; position: relative;
  }
  .legend-row {
    display: flex; flex-wrap: wrap; gap: 10px 14px; margin-top: 9px;
    font-size: 11px; color: var(--text-dim);
  }
  .legend-item { display: inline-flex; align-items: center; gap: 6px; }
  .swatch { width: 8px; height: 8px; border-radius: 3px; display: inline-block; flex-shrink: 0; }

  /* Host DDR5 + CPU */
  .host-top {
    display: grid; grid-template-columns: 155px 1fr; gap: 14px; align-items: center;
    margin-bottom: 14px;
  }
  @media (max-width: 520px) { .host-top { grid-template-columns: 1fr; } }
  .donut-wrap { display: flex; flex-direction: column; align-items: center; }
  .donut-svg { width: 142px; height: 142px; }
  .load-list { display: flex; flex-direction: column; gap: 9px; }
  .load-row { display: flex; flex-direction: column; gap: 4px; }
  .load-meta { display: flex; justify-content: space-between; font-size: 11.5px; color: var(--text-dim); }
  .bar-track {
    height: 8px; background: var(--track); border-radius: 999px; overflow: hidden;
    border: 1px solid rgba(148, 163, 184, 0.1);
  }
  .bar-fill { height: 100%; border-radius: 999px; transition: width .4s ease; }

  .offload-grid {
    display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 8px;
  }
  .off-tile {
    display: flex; align-items: center; justify-content: space-between;
    padding: 8px 11px; border-radius: 9px;
    background: rgba(10, 16, 28, 0.65);
    border: 1px solid rgba(148, 163, 184, 0.11);
    font-size: 11.5px;
  }
  .off-tile.on { border-color: rgba(16, 185, 129, 0.32); background: rgba(16, 185, 129, 0.06); }
  .off-name { color: var(--text); font-weight: 500; }
  .off-state { font-size: 10.5px; font-weight: 700; display: inline-flex; align-items: center; gap: 5px; }
  .off-state.on { color: #6ee7b7; }
  .off-state.off { color: var(--text-muted); }

  /* Main Charts */
  .kpi-strip {
    display: flex; flex-wrap: wrap; gap: 14px; align-items: baseline; margin-bottom: 10px;
  }
  .kpi { display: flex; flex-direction: column; }
  .kpi-lbl { font-size: 10.5px; color: var(--text-muted); text-transform: uppercase; letter-spacing: 0.5px; }
  .kpi-val { font-size: 22px; font-weight: 700; line-height: 1.15; }
  .kpi-val.sm { font-size: 16px; }
  .chart-shell {
    position: relative; width: 100%; height: 215px;
    background: rgba(8, 13, 23, 0.72);
    border: 1px solid rgba(148, 163, 184, 0.11);
    border-radius: 11px;
    overflow: hidden;
  }
  .chart-svg { width: 100%; height: 100%; display: block; }
  .series-toggles { display: flex; flex-wrap: wrap; gap: 6px; }
  .series-btn {
    display: inline-flex; align-items: center; gap: 5px;
    padding: 3px 9px; border-radius: 999px; font-size: 11px; font-weight: 600;
    background: rgba(30, 41, 59, 0.65); border: 1px solid rgba(148, 163, 184, 0.18);
    color: var(--text-dim); cursor: pointer; user-select: none;
    transition: opacity .15s, border-color .15s;
  }
  .series-btn.muted { opacity: 0.36; }

  /* Floating Chart Tooltip */
  .tooltip {
    position: fixed; pointer-events: none; z-index: 99;
    background: rgba(9, 14, 25, 0.96);
    border: 1px solid rgba(148, 163, 184, 0.28);
    border-radius: 10px; padding: 8px 11px;
    font-size: 11.5px; color: var(--text);
    box-shadow: 0 12px 30px rgba(0, 0, 0, 0.5);
    display: none; min-width: 155px;
    backdrop-filter: blur(8px);
  }
  .tt-head { font-size: 10.5px; color: var(--text-muted); margin-bottom: 5px; border-bottom: 1px solid rgba(148,163,184,.14); padding-bottom: 3px; }
  .tt-row { display: flex; justify-content: space-between; gap: 14px; padding: 1.5px 0; }

  /* Row 3 Visual Widgets */
  .kv-hero { display: flex; align-items: center; justify-content: space-between; gap: 12px; margin-bottom: 10px; }
  .kv-big { font-size: 20px; font-weight: 700; }
  .mamba-slots {
    display: flex; gap: 6px; flex-wrap: wrap; margin: 8px 0 10px;
  }
  .slot-box {
    flex: 1; min-width: 26px; height: 22px; border-radius: 6px;
    display: grid; place-items: center; font-size: 10px; font-weight: 700;
    border: 1px solid rgba(148, 163, 184, 0.14);
    background: rgba(15, 23, 42, 0.9); color: var(--text-muted);
    transition: all .25s ease;
  }
  .slot-box.used { background: rgba(245, 158, 11, 0.22); border-color: rgba(245, 158, 11, 0.55); color: #fcd34d; }
  .slot-box.evict { background: rgba(56, 189, 248, 0.16); border-color: rgba(56, 189, 248, 0.45); color: #7dd3fc; }
  .slot-box.req-active { background: rgba(16, 185, 129, 0.22); border-color: rgba(16, 185, 129, 0.6); color: #6ee7b7; box-shadow: 0 0 12px rgba(16,185,129,.22); }

  /* DFlash2 Block Meter */
  .spec-top { display: grid; grid-template-columns: 1fr 118px; gap: 12px; align-items: center; margin-bottom: 10px; }
  .step-blocks { display: grid; grid-template-columns: repeat(8, 1fr); gap: 5px; margin-top: 8px; }
  .step-block {
    height: 26px; border-radius: 6px; background: var(--track);
    border: 1px solid rgba(148, 163, 184, 0.12);
    position: relative; overflow: hidden;
  }
  .step-block-fill {
    position: absolute; inset: 0; width: 0%;
    background: linear-gradient(180deg, #2dd4bf, #10b981);
    transition: width .35s ease;
  }
  .step-block-num {
    position: relative; z-index: 1; height: 100%;
    display: grid; place-items: center; font-size: 10px; font-weight: 700; color: rgba(237,242,249,.85);
  }
  .mini-chart {
    width: 100%; height: 68px; display: block;
    background: rgba(8, 13, 23, 0.72);
    border: 1px solid rgba(148, 163, 184, 0.1);
    border-radius: 9px;
  }

  /* Latency Bars */
  .lat-group { display: flex; flex-direction: column; gap: 10px; margin-top: 10px; }
  .lat-item { display: flex; flex-direction: column; gap: 4px; }
  .lat-head { display: flex; justify-content: space-between; font-size: 11.5px; }
  .lat-k { color: var(--text-dim); }
  .lat-v { font-weight: 700; color: var(--text); }

  /* Batch Activity Bar Chart + Feed */
  .tabs { display: inline-flex; background: rgba(10,16,28,.8); border: 1px solid var(--border); border-radius: 8px; padding: 2px; gap: 2px; }
  .tab {
    padding: 4px 10px; border-radius: 6px; font-size: 11px; font-weight: 600;
    color: var(--text-dim); cursor: pointer; border: none; background: transparent;
  }
  .tab.active { background: rgba(56,189,248,.18); color: #7dd3fc; }
  .batch-chart-box {
    height: 92px; width: 100%;
    background: rgba(8, 13, 23, 0.72);
    border: 1px solid rgba(148, 163, 184, 0.11);
    border-radius: 10px; margin-bottom: 10px; overflow: hidden;
  }
  .log-box {
    max-height: 220px; overflow-y: auto;
    background: rgba(8, 13, 23, 0.78);
    border: 1px solid rgba(148, 163, 184, 0.1);
    border-radius: 10px; padding: 6px 10px;
  }
  .log-row {
    display: flex; align-items: center; flex-wrap: wrap; gap: 8px;
    padding: 6px 4px; border-bottom: 1px solid rgba(148, 163, 184, 0.08);
    font-size: 11.5px;
  }
  .log-row:last-child { border-bottom: none; }
  .log-ts { color: var(--text-muted); font-size: 11px; }
  .tag-p, .tag-d {
    font-size: 10px; font-weight: 700; padding: 2px 7px; border-radius: 5px; letter-spacing: 0.4px;
  }
  .tag-p { background: rgba(56,189,248,.15); color: #7dd3fc; border: 1px solid rgba(56,189,248,.35); }
  .tag-d { background: rgba(16,185,129,.15); color: #6ee7b7; border: 1px solid rgba(16,185,129,.35); }
  .mchip {
    font-size: 11px; padding: 1.5px 7px; border-radius: 5px;
    background: rgba(30, 41, 59, 0.72); color: var(--text-dim);
  }
  .mchip strong { color: var(--text); font-weight: 600; }
  .divider-label {
    font-size: 10.5px; color: var(--text-muted); text-transform: uppercase; letter-spacing: 0.6px;
    margin: 12px 0 6px; display: flex; justify-content: space-between;
  }
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div class="brand">
      <div class="logo">
        <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="#38bdf8" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round">
          <polyline points="22 12 18 12 15 21 9 3 6 12 2 12"></polyline>
        </svg>
      </div>
      <div>
        <h1 id="modelTitle">SGLang Telemetry</h1>
        <div class="subtitle mono" id="modelSub">Loading engine metadata...</div>
      </div>
      <span id="phasePill" class="pill cyan"><span class="dot"></span><span id="phaseText">IDLE</span></span>
      <span id="kvBadge" class="pill violet">KV: --</span>
      <span id="specBadge" class="pill emerald">SPEC: --</span>
    </div>
    <div class="controls">
      <span id="uptimeBadge" class="pill mono">Uptime --</span>
      <select id="intervalSel" aria-label="Refresh interval">
        <option value="1000" selected>1s</option>
        <option value="2000">2s</option>
        <option value="5000">5s</option>
      </select>
      <button id="pauseBtn">暂停</button>
      <a class="btn-link mono" href="/metrics" target="_blank">/metrics</a>
      <a class="btn-link mono" href="/dashboard/api/telemetry" target="_blank">JSON</a>
    </div>
  </header>

  <!-- Row 1: Hardware Gauges & Host DDR5 -->
  <div class="grid g-hw">
    <div class="card">
      <div class="card-head">
        <div class="card-title"><span class="accent-bar" style="background:var(--indigo);"></span>GPU Hardware &amp; VRAM Map</div>
        <span id="gpuName" class="card-meta mono">--</span>
      </div>
      <div class="gauges-row">
        <div class="gauge-tile">
          <svg class="gauge-svg" viewBox="0 0 120 120" id="gVram"></svg>
          <div class="gauge-label">VRAM 使用率</div>
          <div class="gauge-sub mono" id="gVramSub">-- / -- GiB</div>
        </div>
        <div class="gauge-tile">
          <svg class="gauge-svg" viewBox="0 0 120 120" id="gCore"></svg>
          <div class="gauge-label">GPU 计算负载</div>
          <div class="gauge-sub mono" id="gCoreSub">SM -- MHz</div>
        </div>
        <div class="gauge-tile">
          <svg class="gauge-svg" viewBox="0 0 120 120" id="gPower"></svg>
          <div class="gauge-label">整卡功耗</div>
          <div class="gauge-sub mono" id="gPowerSub">Limit -- W</div>
        </div>
        <div class="gauge-tile">
          <svg class="gauge-svg" viewBox="0 0 120 120" id="gTemp"></svg>
          <div class="gauge-label">核心温度</div>
          <div class="gauge-sub mono" id="gTempSub">Fan --%</div>
        </div>
      </div>

      <div class="alloc-wrap">
        <div class="alloc-head">
          <span>VRAM 显存分配构成 (32 GiB Card)</span>
          <span class="mono" id="vramFreePill" style="color:var(--emerald);">Free -- MiB</span>
        </div>
        <div class="stack-bar" id="vramStackBar"></div>
        <div class="legend-row mono" id="vramLegend"></div>
      </div>
    </div>

    <div class="card">
      <div class="card-head">
        <div class="card-title"><span class="accent-bar" style="background:var(--violet);"></span>Host DDR5 &amp; Offload Pipeline</div>
        <span id="cpuInfo" class="card-meta mono">-- vCPU</span>
      </div>
      <div class="host-top">
        <div class="donut-wrap">
          <svg class="donut-svg" viewBox="0 0 140 140" id="hostDonut"></svg>
          <div class="gauge-sub mono" id="hostRamSub">-- / -- GiB</div>
        </div>
        <div>
          <div class="load-list">
            <div class="load-row">
              <div class="load-meta"><span>SGLang 进程 RSS</span><span class="mono" id="sglangRssVal">-- GiB</span></div>
              <div class="bar-track"><div class="bar-fill" id="sglangRssBar" style="width:0%;background:linear-gradient(90deg,#818cf8,#c084fc);"></div></div>
            </div>
            <div class="load-row">
              <div class="load-meta"><span>CPU Load · 1m</span><span class="mono" id="load1Val">--</span></div>
              <div class="bar-track"><div class="bar-fill" id="load1Bar" style="width:0%;background:linear-gradient(90deg,#38bdf8,#818cf8);"></div></div>
            </div>
            <div class="load-row">
              <div class="load-meta"><span>CPU Load · 5m / 15m</span><span class="mono" id="load515Val">-- / --</span></div>
              <div class="bar-track"><div class="bar-fill" id="load5Bar" style="width:0%;background:linear-gradient(90deg,#2dd4bf,#38bdf8);"></div></div>
            </div>
          </div>
        </div>
      </div>
      <div class="divider-label"><span>Active Memory Offloads</span><span class="mono">DDR5 Zero-OOM</span></div>
      <div class="offload-grid" id="offloadGrid"></div>
    </div>
  </div>

  <!-- Row 2: Live Interactive Time-Series Charts -->
  <div class="grid g-2">
    <div class="card">
      <div class="card-head">
        <div class="card-title"><span class="accent-bar" style="background:var(--emerald);"></span>Prefill &amp; Decode Throughput</div>
        <div class="legend-row" style="margin:0;">
          <span class="legend-item"><span class="swatch" style="background:var(--emerald);"></span>Decode</span>
          <span class="legend-item"><span class="swatch" style="background:var(--cyan);"></span>Prefill</span>
        </div>
      </div>
      <div class="kpi-strip">
        <div class="kpi">
          <span class="kpi-lbl">Live Decode</span>
          <span class="kpi-val mono" id="decodeTps" style="color:var(--emerald);">0.0 <small style="font-size:12px;color:var(--text-muted);">tok/s</small></span>
        </div>
        <div class="kpi">
          <span class="kpi-lbl">Live Prefill</span>
          <span class="kpi-val mono" id="prefillTps" style="color:var(--cyan);">0.0 <small style="font-size:12px;color:var(--text-muted);">tok/s</small></span>
        </div>
        <div class="kpi">
          <span class="kpi-lbl">Window Peak</span>
          <span class="kpi-val sm mono" id="peakTps" style="color:var(--text-dim);">0.0 tok/s</span>
        </div>
        <div class="kpi">
          <span class="kpi-lbl">Last Gen</span>
          <span class="kpi-val sm mono" id="lastGenTps" style="color:var(--text-dim);">--</span>
        </div>
      </div>
      <div class="chart-shell" id="tpChartWrap">
        <svg class="chart-svg" id="tpChart" viewBox="0 0 640 215"></svg>
      </div>
    </div>

    <div class="card">
      <div class="card-head">
        <div class="card-title"><span class="accent-bar" style="background:var(--amber);"></span>GPU Compute, Power &amp; Thermal</div>
        <div class="series-toggles" id="hwSeriesToggles">
          <button class="series-btn" data-key="gpu_util"><span class="swatch" style="background:#818cf8;"></span>GPU%</button>
          <button class="series-btn" data-key="mem_util"><span class="swatch" style="background:#c084fc;"></span>Mem%</button>
          <button class="series-btn" data-key="power_pct"><span class="swatch" style="background:#f59e0b;"></span>Power%</button>
          <button class="series-btn" data-key="temp_c"><span class="swatch" style="background:#fb7185;"></span>Temp°C</button>
        </div>
      </div>
      <div class="kpi-strip">
        <div class="kpi">
          <span class="kpi-lbl">GPU Core</span>
          <span class="kpi-val sm mono" id="hwKpiGpu" style="color:var(--indigo);">--%</span>
        </div>
        <div class="kpi">
          <span class="kpi-lbl">Mem Ctrl</span>
          <span class="kpi-val sm mono" id="hwKpiMem" style="color:var(--violet);">--%</span>
        </div>
        <div class="kpi">
          <span class="kpi-lbl">Power</span>
          <span class="kpi-val sm mono" id="hwKpiPwr" style="color:var(--amber);">-- W</span>
        </div>
        <div class="kpi">
          <span class="kpi-lbl">Temp</span>
          <span class="kpi-val sm mono" id="hwKpiTmp" style="color:var(--rose);">-- °C</span>
        </div>
        <div class="kpi">
          <span class="kpi-lbl">Mem Clock</span>
          <span class="kpi-val sm mono" id="hwKpiClk" style="color:var(--text-dim);">-- MHz</span>
        </div>
      </div>
      <div class="chart-shell" id="hwChartWrap">
        <svg class="chart-svg" id="hwChart" viewBox="0 0 640 215"></svg>
      </div>
    </div>
  </div>

  <!-- Row 3: KV Pool + DFlash2 Speculative + Concurrency & Latency -->
  <div class="grid g-3">
    <div class="card">
      <div class="card-head">
        <div class="card-title"><span class="accent-bar" style="background:var(--emerald);"></span>KV Cache (K8V8) &amp; Mamba Pool</div>
        <span class="card-meta mono" id="kvPctBadge">0.0%</span>
      </div>
      <div class="kv-hero">
        <div>
          <div class="kv-big mono" id="kvMain">0 / 524,288</div>
          <div class="subtitle mono" id="kvSplitSub">Used 0 · Evict 0 · Avail 0</div>
        </div>
        <svg width="60" height="60" viewBox="0 0 64 64" id="kvMiniRing"></svg>
      </div>
      <div class="stack-bar" id="kvStackBar" style="height:11px;"></div>
      <div class="legend-row mono" style="margin-top:6px;margin-bottom:8px;">
        <span class="legend-item"><span class="swatch" style="background:var(--emerald);"></span>Active</span>
        <span class="legend-item"><span class="swatch" style="background:var(--cyan);"></span>Radix Evictable</span>
        <span class="legend-item"><span class="swatch" style="background:#1e293b;"></span>Free</span>
      </div>

      <div class="divider-label"><span>Mamba / GDN State Slots</span><span class="mono" id="mambaSlotLabel">0 / 6</span></div>
      <div class="mamba-slots" id="mambaSlots"></div>

      <div class="divider-label"><span>Radix Hit Rate &amp; Token Mix</span><span class="mono" id="hitRateVal">0.0%</span></div>
      <div class="stack-bar" id="tokMixBar" style="height:9px;"></div>
      <div class="legend-row mono" id="tokMixLegend" style="margin-top:6px;"></div>
    </div>

    <div class="card">
      <div class="card-head">
        <div class="card-title"><span class="accent-bar" style="background:var(--teal);"></span>DFlash2 Speculative Decoding</div>
        <span class="card-meta mono" id="specAlgoLabel">DFLASH</span>
      </div>
      <div class="spec-top">
        <div>
          <div class="kpi-lbl">Mean Accepted Length</div>
          <div class="kpi-val mono" id="specLenBig" style="color:var(--teal);">0.00 <small style="font-size:12px;color:var(--text-muted);">tok/step</small></div>
          <div class="subtitle mono" id="specStepHint">Draft block verify (1–8 tokens)</div>
        </div>
        <div style="display:flex;flex-direction:column;align-items:center;">
          <svg width="112" height="66" viewBox="0 0 120 72" id="specSemiGauge"></svg>
          <div class="subtitle" style="margin-top:-2px;">Accept Rate</div>
        </div>
      </div>
      <div class="step-blocks" id="specBlocks"></div>
      <div class="divider-label"><span>Accept Length Trend</span><span class="mono" id="specAvgHist">--</span></div>
      <svg class="mini-chart" id="specSpark" viewBox="0 0 360 68"></svg>
    </div>

    <div class="card">
      <div class="card-head">
        <div class="card-title"><span class="accent-bar" style="background:var(--cyan);"></span>Concurrency &amp; Latency Profile</div>
        <span class="card-meta mono" id="metricsFlag">Prometheus: --</span>
      </div>
      <div class="divider-label" style="margin-top:0;">
        <span>Running Request Slots</span>
        <span class="mono" id="reqSlotSummary">0 running · 0 queued</span>
      </div>
      <div class="mamba-slots" id="reqSlots"></div>

      <div class="lat-group">
        <div class="lat-item">
          <div class="lat-head"><span class="lat-k">TTFT (Time to First Token)</span><span class="lat-v mono" id="latTtft">--</span></div>
          <div class="bar-track"><div class="bar-fill" id="barTtft" style="width:0%;background:linear-gradient(90deg,#38bdf8,#818cf8);"></div></div>
        </div>
        <div class="lat-item">
          <div class="lat-head"><span class="lat-k">ITL / TPOT (Inter-Token)</span><span class="lat-v mono" id="latItl">--</span></div>
          <div class="bar-track"><div class="bar-fill" id="barItl" style="width:0%;background:linear-gradient(90deg,#10b981,#2dd4bf);"></div></div>
        </div>
        <div class="lat-item">
          <div class="lat-head"><span class="lat-k">E2E Request Latency</span><span class="lat-v mono" id="latE2e">--</span></div>
          <div class="bar-track"><div class="bar-fill" id="barE2e" style="width:0%;background:linear-gradient(90deg,#c084fc,#fb7185);"></div></div>
        </div>
      </div>

      <div class="legend-row mono" style="margin-top:14px;padding-top:10px;border-top:1px solid rgba(148,163,184,.1);" id="engineFootPills"></div>
    </div>
  </div>

  <!-- Row 4: Batch Activity Chart & Feed -->
  <div class="card">
    <div class="card-head">
      <div class="card-title"><span class="accent-bar" style="background:var(--cyan);"></span>Recent Prefill / Decode Batch Activity</div>
      <div style="display:flex;align-items:center;gap:10px;flex-wrap:wrap;">
        <div class="tabs" id="batchTabs">
          <button class="tab active" data-filter="ALL">All</button>
          <button class="tab" data-filter="PREFILL">Prefill</button>
          <button class="tab" data-filter="DECODE">Decode</button>
        </div>
        <span class="card-meta mono" id="lastUpdated">--</span>
      </div>
    </div>
    <div class="batch-chart-box" id="batchChartWrap">
      <svg class="chart-svg" id="batchBarChart" viewBox="0 0 1200 92"></svg>
    </div>
    <div class="log-box mono" id="batchLog">Waiting for batches...</div>
  </div>
</div>

<div class="tooltip mono" id="tooltip"></div>

<script>
const MAX_PTS = 120;
let historyPts = [];
let latestBatches = [];
let batchFilter = "ALL";
let timer = null;
let paused = false;
let initializedHistory = false;
const hwVisible = { gpu_util: true, mem_util: true, power_pct: true, temp_c: true };

const $ = (id) => document.getElementById(id);
const tipEl = $("tooltip");

function escHtml(s) {
  return String(s ?? "").replace(/[&<>"']/g, (c) => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"
  }[c]));
}
function fmtNum(n, dec = 0) {
  if (n == null || Number.isNaN(Number(n))) return "--";
  return Number(n).toLocaleString(undefined, { maximumFractionDigits: dec, minimumFractionDigits: dec });
}
function fmtMs(ms) {
  if (ms == null || Number.isNaN(Number(ms))) return "--";
  if (ms >= 1000) return `${(ms / 1000).toFixed(2)} s`;
  return `${Number(ms).toFixed(1)} ms`;
}
function fmtUptime(s) {
  const h = Math.floor(s / 3600), m = Math.floor((s % 3600) / 60), sec = s % 60;
  return h > 0 ? `${h}h ${m}m ${sec}s` : `${m}m ${sec}s`;
}
function fmtClock(tsSec) {
  if (!tsSec) return "--";
  const d = new Date(tsSec * 1000);
  return d.toTimeString().slice(0, 8);
}

function showTip(evt, html) {
  tipEl.innerHTML = html;
  tipEl.style.display = "block";
  const pad = 14;
  const w = tipEl.offsetWidth || 180;
  const h = tipEl.offsetHeight || 80;
  let x = evt.clientX + pad;
  let y = evt.clientY - h / 2;
  if (x + w > window.innerWidth - 10) x = evt.clientX - w - pad;
  if (y < 10) y = 10;
  if (y + h > window.innerHeight - 10) y = window.innerHeight - h - 10;
  tipEl.style.left = `${x}px`;
  tipEl.style.top = `${y}px`;
}
function hideTip() { tipEl.style.display = "none"; }

/* ---------- SVG Radial Arc Gauge (240-deg sweep) ---------- */
function renderRadialGauge(svgId, pct, mainText, unitText, colorA, colorB) {
  const svg = $(svgId);
  const clamped = Math.max(0, Math.min(100, Number(pct) || 0));
  const r = 46, cx = 60, cy = 60;
  const circ = 2 * Math.PI * r;
  const sweep = circ * (240 / 360);
  const gap = circ - sweep;
  const fillLen = sweep * (clamped / 100);
  const gradId = `grad_${svgId}`;
  svg.innerHTML = `
    <defs>
      <linearGradient id="${gradId}" x1="0%" y1="0%" x2="100%" y2="100%">
        <stop offset="0%" stop-color="${colorA}" />
        <stop offset="100%" stop-color="${colorB}" />
      </linearGradient>
    </defs>
    <g transform="rotate(150 ${cx} ${cy})">
      <circle class="gauge-track" cx="${cx}" cy="${cy}" r="${r}" stroke-dasharray="${sweep.toFixed(1)} ${gap.toFixed(1)}" />
      <circle class="gauge-val" cx="${cx}" cy="${cy}" r="${r}" stroke="url(#${gradId})"
        stroke-dasharray="${fillLen.toFixed(1)} ${circ.toFixed(1)}"
        style="filter:drop-shadow(0 0 6px ${colorA}55);" />
    </g>
    <text class="gauge-num mono" x="${cx}" y="${cy - 3}">${escHtml(mainText)}</text>
    <text class="gauge-unit mono" x="${cx}" y="${cy + 16}">${escHtml(unitText)}</text>
  `;
}

/* ---------- Host DDR5 Donut ---------- */
function renderHostDonut(usedPct, usedGib, totalGib) {
  const svg = $("hostDonut");
  const pct = Math.max(0, Math.min(100, Number(usedPct) || 0));
  const r = 52, cx = 70, cy = 70;
  const circ = 2 * Math.PI * r;
  const fill = circ * (pct / 100);
  svg.innerHTML = `
    <defs>
      <linearGradient id="gradHost" x1="0%" y1="0%" x2="100%" y2="100%">
        <stop offset="0%" stop-color="#c084fc" />
        <stop offset="100%" stop-color="#38bdf8" />
      </linearGradient>
    </defs>
    <circle cx="${cx}" cy="${cy}" r="${r}" fill="none" stroke="rgba(30,41,59,.95)" stroke-width="11" />
    <circle cx="${cx}" cy="${cy}" r="${r}" fill="none" stroke="url(#gradHost)" stroke-width="11"
      stroke-linecap="round" transform="rotate(-90 ${cx} ${cy})"
      stroke-dasharray="${fill.toFixed(1)} ${circ.toFixed(1)}"
      style="transition:stroke-dasharray .45s ease;filter:drop-shadow(0 0 6px rgba(192,132,252,.35));" />
    <text class="mono" x="${cx}" y="${cy - 4}" text-anchor="middle" fill="#edf2f9" font-size="20" font-weight="700">${pct.toFixed(1)}%</text>
    <text class="mono" x="${cx}" y="${cy + 15}" text-anchor="middle" fill="#94a3b8" font-size="10.5">DDR5 USED</text>
  `;
  $("hostRamSub").textContent = `${fmtNum(usedGib, 1)} / ${fmtNum(totalGib, 1)} GiB`;
}

/* ---------- Mini KV Ring ---------- */
function renderMiniRing(svgId, usedPct, evictPct) {
  const svg = $(svgId);
  const r = 24, cx = 32, cy = 32, circ = 2 * Math.PI * r;
  const p1 = Math.max(0, Math.min(100, usedPct));
  const p2 = Math.max(0, Math.min(100 - p1, evictPct));
  const len1 = circ * (p1 / 100);
  const len2 = circ * (p2 / 100);
  svg.innerHTML = `
    <circle cx="${cx}" cy="${cy}" r="${r}" fill="none" stroke="rgba(30,41,59,.95)" stroke-width="6" />
    <circle cx="${cx}" cy="${cy}" r="${r}" fill="none" stroke="#38bdf8" stroke-width="6"
      transform="rotate(-90 ${cx} ${cy})" stroke-dasharray="${(len1 + len2).toFixed(1)} ${circ.toFixed(1)}" opacity="0.7" />
    <circle cx="${cx}" cy="${cy}" r="${r}" fill="none" stroke="#10b981" stroke-width="6"
      stroke-linecap="round" transform="rotate(-90 ${cx} ${cy})" stroke-dasharray="${len1.toFixed(1)} ${circ.toFixed(1)}" />
    <text class="mono" x="${cx}" y="${cy + 4}" text-anchor="middle" fill="#edf2f9" font-size="11.5" font-weight="700">${p1.toFixed(0)}%</text>
  `;
}

/* ---------- Semicircle Gauge (Accept Rate) ---------- */
function renderSemiGauge(svgId, pct) {
  const svg = $(svgId);
  const p = Math.max(0, Math.min(100, Number(pct) || 0));
  const r = 46, cx = 60, cy = 58;
  const half = Math.PI * r;
  const fill = half * (p / 100);
  svg.innerHTML = `
    <defs>
      <linearGradient id="gradSemi" x1="0%" y1="0%" x2="100%" y2="0%">
        <stop offset="0%" stop-color="#38bdf8" />
        <stop offset="100%" stop-color="#10b981" />
      </linearGradient>
    </defs>
    <path d="M ${cx - r} ${cy} A ${r} ${r} 0 0 1 ${cx + r} ${cy}" fill="none" stroke="rgba(30,41,59,.95)" stroke-width="9" stroke-linecap="round" />
    <path d="M ${cx - r} ${cy} A ${r} ${r} 0 0 1 ${cx + r} ${cy}" fill="none" stroke="url(#gradSemi)" stroke-width="9" stroke-linecap="round"
      stroke-dasharray="${fill.toFixed(1)} ${(half * 2).toFixed(1)}"
      style="transition:stroke-dasharray .4s ease;" />
    <text class="mono" x="${cx}" y="${cy - 6}" text-anchor="middle" fill="#edf2f9" font-size="16" font-weight="700">${p.toFixed(1)}%</text>
  `;
}

/* ---------- Monotone Cubic Spline (Zero Overshoot) ---------- */
function smoothPath(coords) {
  const n = coords.length;
  if (!n) return "";
  if (n === 1) return `M${coords[0][0].toFixed(1)},${coords[0][1].toFixed(1)}`;
  if (n === 2) {
    return `M${coords[0][0].toFixed(1)},${coords[0][1].toFixed(1)} L${coords[1][0].toFixed(1)},${coords[1][1].toFixed(1)}`;
  }
  const dx = [], dy = [], m = [];
  for (let i = 0; i < n - 1; i++) {
    dx[i] = coords[i + 1][0] - coords[i][0] || 1e-6;
    dy[i] = coords[i + 1][1] - coords[i][1];
    m[i] = dy[i] / dx[i];
  }
  const tangents = new Array(n).fill(0);
  tangents[0] = m[0];
  tangents[n - 1] = m[n - 2];
  for (let i = 1; i < n - 1; i++) {
    if (m[i - 1] * m[i] <= 0) {
      tangents[i] = 0;
    } else {
      const w1 = 2 * dx[i] + dx[i - 1];
      const w2 = dx[i] + 2 * dx[i - 1];
      tangents[i] = (w1 + w2) / (w1 / m[i - 1] + w2 / m[i]);
    }
  }
  let d = `M${coords[0][0].toFixed(1)},${coords[0][1].toFixed(1)}`;
  for (let i = 0; i < n - 1; i++) {
    const h = dx[i] / 3;
    const cp1x = coords[i][0] + h;
    const cp1y = coords[i][1] + tangents[i] * h;
    const cp2x = coords[i + 1][0] - h;
    const cp2y = coords[i + 1][1] - tangents[i + 1] * h;
    d += ` C${cp1x.toFixed(1)},${cp1y.toFixed(1)} ${cp2x.toFixed(1)},${cp2y.toFixed(1)} ${coords[i + 1][0].toFixed(1)},${coords[i + 1][1].toFixed(1)}`;
  }
  return d;
}

function syncViewBox(svg, fallbackW, H) {
  const W = Math.max(240, Math.round(svg.clientWidth || fallbackW));
  svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
  return W;
}

/* ---------- Chart 1: Throughput (Decode Area + Prefill Bars) ---------- */
function renderThroughputChart() {
  const svg = $("tpChart");
  const H = 215, W = syncViewBox(svg, 640, H);
  const padL = 44, padR = 14, padT = 16, padB = 24;
  const plotW = W - padL - padR, plotH = H - padT - padB;
  const pts = historyPts;

  const maxDec = Math.max(10, ...pts.map((p) => p.decode_tps || 0));
  const maxPre = Math.max(10, ...pts.map((p) => p.prefill_tps || 0));
  const rawMax = Math.max(maxDec, maxPre);
  const niceStep = rawMax <= 50 ? 10 : rawMax <= 200 ? 50 : rawMax <= 500 ? 100 : rawMax <= 2000 ? 500 : 1000;
  const yMax = Math.ceil(rawMax / niceStep) * niceStep;

  let html = `
    <defs>
      <linearGradient id="decFill" x1="0" y1="0" x2="0" y2="1">
        <stop offset="0%" stop-color="#10b981" stop-opacity="0.34" />
        <stop offset="100%" stop-color="#10b981" stop-opacity="0.01" />
      </linearGradient>
    </defs>
  `;

  // Horizontal gridlines
  for (let i = 0; i <= 4; i++) {
    const y = padT + (plotH * i) / 4;
    const val = yMax * (1 - i / 4);
    html += `<line x1="${padL}" y1="${y.toFixed(1)}" x2="${W - padR}" y2="${y.toFixed(1)}" stroke="rgba(148,163,184,0.1)" stroke-dasharray="${i === 4 ? "" : "3,4"}" />`;
    html += `<text x="${padL - 6}" y="${(y + 3.5).toFixed(1)}" text-anchor="end" fill="#64748b" font-size="10" class="mono">${val >= 1000 ? (val / 1000).toFixed(1) + "k" : Math.round(val)}</text>`;
  }

  if (pts.length) {
    const stepX = pts.length > 1 ? plotW / (pts.length - 1) : plotW;
    const barW = Math.max(2.5, Math.min(9, plotW / Math.max(pts.length, 24) * 0.65));

    // Prefill bars
    pts.forEach((p, i) => {
      const v = p.prefill_tps || 0;
      if (v <= 0) return;
      const x = padL + (pts.length > 1 ? i * stepX : plotW) - barW / 2;
      const bh = Math.max(2, (Math.min(v, yMax) / yMax) * plotH);
      const y = padT + plotH - bh;
      html += `<rect x="${x.toFixed(1)}" y="${y.toFixed(1)}" width="${barW.toFixed(1)}" height="${bh.toFixed(1)}" rx="2" fill="#38bdf8" opacity="0.55" />`;
    });

    // Decode smooth area + line
    const coords = pts.map((p, i) => {
      const x = padL + (pts.length > 1 ? i * stepX : plotW);
      const y = padT + plotH - (Math.min(p.decode_tps || 0, yMax) / yMax) * plotH;
      return [x, y];
    });
    const lineD = smoothPath(coords);
    const areaD = `${lineD} L${coords[coords.length - 1][0].toFixed(1)},${(padT + plotH).toFixed(1)} L${coords[0][0].toFixed(1)},${(padT + plotH).toFixed(1)} Z`;
    html += `<path d="${areaD}" fill="url(#decFill)" />`;
    html += `<path d="${lineD}" fill="none" stroke="#10b981" stroke-width="2.2" stroke-linejoin="round" />`;

    const last = coords[coords.length - 1];
    html += `<circle cx="${last[0].toFixed(1)}" cy="${last[1].toFixed(1)}" r="3.6" fill="#10b981" stroke="#070b12" stroke-width="1.5" />`;

    // Time ticks
    const tickIdxs = pts.length > 2 ? [0, Math.floor(pts.length / 2), pts.length - 1] : [pts.length - 1];
    tickIdxs.forEach((idx, k) => {
      const x = padL + (pts.length > 1 ? idx * stepX : plotW);
      const anchor = k === 0 && tickIdxs.length > 1 ? "start" : (k === tickIdxs.length - 1 ? "end" : "middle");
      html += `<text x="${x.toFixed(1)}" y="${H - 6}" text-anchor="${anchor}" fill="#64748b" font-size="10" class="mono">${fmtClock(pts[idx].ts)}</text>`;
    });
  }

  html += `<line id="tpCross" x1="0" y1="${padT}" x2="0" y2="${padT + plotH}" stroke="rgba(148,163,184,0.35)" stroke-dasharray="3,3" visibility="hidden" />`;
  svg.innerHTML = html;
}

/* ---------- Chart 2: GPU Hardware Multi-Series Timeline ---------- */
function renderHwChart() {
  const svg = $("hwChart");
  const H = 215, W = syncViewBox(svg, 640, H);
  const padL = 38, padR = 14, padT = 16, padB = 24;
  const plotW = W - padL - padR, plotH = H - padT - padB;
  const pts = historyPts;

  const series = [
    { key: "gpu_util", color: "#818cf8", fill: "rgba(129,140,248,0.16)", width: 2.2 },
    { key: "mem_util", color: "#c084fc", fill: null, width: 1.7 },
    { key: "power_pct", color: "#f59e0b", fill: null, width: 1.7 },
    { key: "temp_c", color: "#fb7185", fill: null, width: 1.8 },
  ];

  let html = "";
  for (let i = 0; i <= 4; i++) {
    const y = padT + (plotH * i) / 4;
    const val = 100 - i * 25;
    html += `<line x1="${padL}" y1="${y.toFixed(1)}" x2="${W - padR}" y2="${y.toFixed(1)}" stroke="rgba(148,163,184,0.1)" stroke-dasharray="${i === 4 ? "" : "3,4"}" />`;
    html += `<text x="${padL - 6}" y="${(y + 3.5).toFixed(1)}" text-anchor="end" fill="#64748b" font-size="10" class="mono">${val}</text>`;
  }

  if (pts.length) {
    const stepX = pts.length > 1 ? plotW / (pts.length - 1) : plotW;
    series.forEach((s) => {
      if (!hwVisible[s.key]) return;
      const coords = pts.map((p, i) => {
        const x = padL + (pts.length > 1 ? i * stepX : plotW);
        const v = Math.max(0, Math.min(100, Number(p[s.key]) || 0));
        const y = padT + plotH - (v / 100) * plotH;
        return [x, y];
      });
      const lineD = smoothPath(coords);
      if (s.fill) {
        const areaD = `${lineD} L${coords[coords.length - 1][0].toFixed(1)},${(padT + plotH).toFixed(1)} L${coords[0][0].toFixed(1)},${(padT + plotH).toFixed(1)} Z`;
        html += `<path d="${areaD}" fill="${s.fill}" />`;
      }
      html += `<path d="${lineD}" fill="none" stroke="${s.color}" stroke-width="${s.width}" stroke-linejoin="round" />`;
    });

    const tickIdxs = pts.length > 2 ? [0, Math.floor(pts.length / 2), pts.length - 1] : [pts.length - 1];
    tickIdxs.forEach((idx, k) => {
      const x = padL + (pts.length > 1 ? idx * stepX : plotW);
      const anchor = k === 0 && tickIdxs.length > 1 ? "start" : (k === tickIdxs.length - 1 ? "end" : "middle");
      html += `<text x="${x.toFixed(1)}" y="${H - 6}" text-anchor="${anchor}" fill="#64748b" font-size="10" class="mono">${fmtClock(pts[idx].ts)}</text>`;
    });
  }

  html += `<line id="hwCross" x1="0" y1="${padT}" x2="0" y2="${padT + plotH}" stroke="rgba(148,163,184,0.35)" stroke-dasharray="3,3" visibility="hidden" />`;
  svg.innerHTML = html;
}

/* ---------- Spec Accept Length Mini Sparkline ---------- */
function renderSpecSpark() {
  const svg = $("specSpark");
  const H = 68, W = syncViewBox(svg, 360, H), pad = 6;
  const pts = historyPts.map((p) => p.spec_accept_len || 0);
  if (!pts.length) { svg.innerHTML = ""; return; }
  const maxV = Math.max(8, ...pts);
  const coords = pts.map((v, i) => {
    const x = pts.length > 1 ? pad + (i / (pts.length - 1)) * (W - pad * 2) : W - pad;
    const y = H - pad - (Math.min(v, maxV) / maxV) * (H - pad * 2);
    return [x, y];
  });
  const d = smoothPath(coords);
  const area = `${d} L${coords[coords.length - 1][0].toFixed(1)},${H - pad} L${coords[0][0].toFixed(1)},${H - pad} Z`;
  const nonZero = pts.filter((v) => v > 0);
  const avg = nonZero.length ? (nonZero.reduce((a, b) => a + b, 0) / nonZero.length) : 0;
  $("specAvgHist").textContent = nonZero.length ? `Avg ${avg.toFixed(2)} · Max ${Math.max(...nonZero).toFixed(2)}` : "No decode steps yet";
  svg.innerHTML = `
    <defs>
      <linearGradient id="specFill" x1="0" y1="0" x2="0" y2="1">
        <stop offset="0%" stop-color="#2dd4bf" stop-opacity="0.35" />
        <stop offset="100%" stop-color="#2dd4bf" stop-opacity="0.02" />
      </linearGradient>
    </defs>
    <line x1="0" y1="${H / 2}" x2="${W}" y2="${H / 2}" stroke="rgba(148,163,184,0.12)" stroke-dasharray="3,4" />
    <path d="${area}" fill="url(#specFill)" />
    <path d="${d}" fill="none" stroke="#2dd4bf" stroke-width="2" />
  `;
}

/* ---------- Batch Bar Chart + Feed ---------- */
function renderBatches() {
  const filtered = latestBatches.filter((b) => batchFilter === "ALL" || b.kind === batchFilter);
  const chrono = [...filtered].reverse();

  // Mini Bar Chart
  const svg = $("batchBarChart");
  const H = 92, W = syncViewBox(svg, 1200, H);
  const padL = 12, padR = 12, padT = 12, padB = 18;
  const plotW = W - padL - padR, plotH = H - padT - padB;
  if (!chrono.length) {
    svg.innerHTML = `<text x="${W / 2}" y="${H / 2 + 4}" text-anchor="middle" fill="#64748b" font-size="12" class="mono">No recent Prefill / Decode batches in current filter</text>`;
  } else {
    const vals = chrono.map((b) => {
      const pr = b.parsed || {};
      return b.kind === "DECODE" ? (pr.gen_tps || 0) : (pr.input_tps || pr.new_token || 0);
    });
    const maxV = Math.max(10, ...vals);
    const slotW = plotW / Math.max(chrono.length, 1);
    const barW = Math.max(10, Math.min(34, slotW * 0.62));
    let html = `<line x1="${padL}" y1="${padT + plotH}" x2="${W - padR}" y2="${padT + plotH}" stroke="rgba(148,163,184,0.14)" />`;
    chrono.forEach((b, i) => {
      const v = vals[i];
      const bh = Math.max(4, (v / maxV) * plotH);
      const cx = padL + i * slotW + slotW / 2;
      const x = cx - barW / 2;
      const y = padT + plotH - bh;
      const col = b.kind === "DECODE" ? "#10b981" : "#38bdf8";
      html += `<rect class="bbar" data-idx="${i}" x="${x.toFixed(1)}" y="${y.toFixed(1)}" width="${barW.toFixed(1)}" height="${bh.toFixed(1)}" rx="3" fill="${col}" opacity="0.82" style="cursor:pointer;" />`;
      if (chrono.length <= 16 || i % 2 === 0) {
        const shortTs = (b.ts || "").slice(-8);
        html += `<text x="${cx.toFixed(1)}" y="${H - 4}" text-anchor="middle" fill="#64748b" font-size="9.5" class="mono">${escHtml(shortTs)}</text>`;
      }
    });
    svg.innerHTML = html;
    svg.querySelectorAll(".bbar").forEach((el) => {
      el.addEventListener("mousemove", (evt) => {
        const b = chrono[Number(el.dataset.idx)];
        const pr = b.parsed || {};
        showTip(evt, `
          <div class="tt-head">${escHtml(b.kind)} · ${escHtml(b.ts)}</div>
          ${pr.gen_tps != null ? `<div class="tt-row"><span>Gen Throughput</span><strong style="color:#10b981;">${pr.gen_tps} tok/s</strong></div>` : ""}
          ${pr.input_tps != null ? `<div class="tt-row"><span>Input Throughput</span><strong style="color:#38bdf8;">${pr.input_tps} tok/s</strong></div>` : ""}
          ${pr.new_token != null ? `<div class="tt-row"><span>New Tokens</span><strong>${fmtNum(pr.new_token)}</strong></div>` : ""}
          ${pr.cached_token != null ? `<div class="tt-row"><span>Cached Tokens</span><strong>${fmtNum(pr.cached_token)}</strong></div>` : ""}
          ${pr.accept_len != null ? `<div class="tt-row"><span>Accept Len</span><strong style="color:#2dd4bf;">${pr.accept_len}</strong></div>` : ""}
          ${pr.accept_rate != null ? `<div class="tt-row"><span>Accept Rate</span><strong style="color:#2dd4bf;">${(pr.accept_rate * 100).toFixed(0)}%</strong></div>` : ""}
          ${pr.token_usage != null ? `<div class="tt-row"><span>KV Usage</span><strong>${(pr.token_usage * 100).toFixed(1)}%</strong></div>` : ""}
        `);
      });
      el.addEventListener("mouseleave", hideTip);
    });
  }

  // Feed rows
  const box = $("batchLog");
  if (!filtered.length) {
    box.innerHTML = `<div style="padding:10px;color:var(--text-muted);">暂无匹配的 Prefill / Decode 批次记录</div>`;
    return;
  }
  box.innerHTML = filtered.map((b) => {
    const pr = b.parsed || {};
    const chips = [];
    if (pr.new_token != null) chips.push(`<span class="mchip">+<strong>${fmtNum(pr.new_token)}</strong> tok</span>`);
    if (pr.cached_token) chips.push(`<span class="mchip">cached <strong>${fmtNum(pr.cached_token)}</strong></span>`);
    if (pr.gen_tps != null) chips.push(`<span class="mchip" style="color:#6ee7b7;"><strong>${pr.gen_tps}</strong> tok/s</span>`);
    if (pr.input_tps != null) chips.push(`<span class="mchip" style="color:#7dd3fc;"><strong>${pr.input_tps}</strong> tok/s</span>`);
    if (pr.accept_len != null) chips.push(`<span class="mchip" style="color:#2dd4bf;">acc <strong>${pr.accept_len}</strong></span>`);
    if (pr.accept_rate != null) chips.push(`<span class="mchip" style="color:#2dd4bf;">rate <strong>${(pr.accept_rate * 100).toFixed(0)}%</strong></span>`);
    if (pr.token_usage != null) chips.push(`<span class="mchip">KV <strong>${(pr.token_usage * 100).toFixed(1)}%</strong></span>`);
    if (pr.mamba_usage != null) chips.push(`<span class="mchip">Mamba <strong>${(pr.mamba_usage * 100).toFixed(0)}%</strong></span>`);
    const body = chips.length ? chips.join("") : `<span style="color:var(--text-dim);">${escHtml(b.detail)}</span>`;
    return `
      <div class="log-row">
        <span class="log-ts">${escHtml(b.ts)}</span>
        <span class="${b.kind === "PREFILL" ? "tag-p" : "tag-d"}">${escHtml(b.kind)}</span>
        ${body}
      </div>
    `;
  }).join("");
}

/* ---------- Chart Hover Interactions ---------- */
function bindChartHover(wrapId, svgId, crossId, padL, padR, renderTipHtml) {
  const wrap = $(wrapId);
  wrap.addEventListener("mousemove", (evt) => {
    if (!historyPts.length) return;
    const svg = $(svgId);
    const rect = wrap.getBoundingClientRect();
    const vbW = Math.max(240, Math.round(svg.clientWidth || rect.width || 640));
    const relX = (evt.clientX - rect.left) / rect.width;
    const svgX = relX * vbW;
    const plotW = vbW - padL - padR;
    const t = Math.max(0, Math.min(1, (svgX - padL) / plotW));
    const idx = historyPts.length > 1 ? Math.round(t * (historyPts.length - 1)) : 0;
    const pt = historyPts[idx];
    const cross = $(crossId);
    if (cross) {
      const cx = padL + (historyPts.length > 1 ? (idx / (historyPts.length - 1)) * plotW : plotW);
      cross.setAttribute("x1", cx.toFixed(1));
      cross.setAttribute("x2", cx.toFixed(1));
      cross.setAttribute("visibility", "visible");
    }
    showTip(evt, renderTipHtml(pt));
  });
  wrap.addEventListener("mouseleave", () => {
    const cross = $(crossId);
    if (cross) cross.setAttribute("visibility", "hidden");
    hideTip();
  });
}

bindChartHover("tpChartWrap", "tpChart", "tpCross", 44, 14, (pt) => `
  <div class="tt-head">${fmtClock(pt.ts)} · ${escHtml(pt.phase)}</div>
  <div class="tt-row"><span style="color:#10b981;">Decode</span><strong>${fmtNum(pt.decode_tps, 1)} tok/s</strong></div>
  <div class="tt-row"><span style="color:#38bdf8;">Prefill</span><strong>${fmtNum(pt.prefill_tps, 1)} tok/s</strong></div>
  <div class="tt-row"><span style="color:#2dd4bf;">Spec Accept</span><strong>${fmtNum(pt.spec_accept_len, 2)} tok</strong></div>
  <div class="tt-row"><span style="color:#94a3b8;">KV Pool</span><strong>${fmtNum(pt.kv_pct, 1)}%</strong></div>
`);

bindChartHover("hwChartWrap", "hwChart", "hwCross", 38, 14, (pt) => `
  <div class="tt-head">${fmtClock(pt.ts)} · GPU Telemetry</div>
  <div class="tt-row"><span style="color:#818cf8;">GPU Util</span><strong>${fmtNum(pt.gpu_util, 0)}%</strong></div>
  <div class="tt-row"><span style="color:#c084fc;">Mem Ctrl</span><strong>${fmtNum(pt.mem_util, 0)}%</strong></div>
  <div class="tt-row"><span style="color:#f59e0b;">Power</span><strong>${fmtNum(pt.power_w, 1)} W (${fmtNum(pt.power_pct, 0)}%)</strong></div>
  <div class="tt-row"><span style="color:#fb7185;">Temp</span><strong>${fmtNum(pt.temp_c, 1)} °C</strong></div>
`);

/* ---------- Stacked Bar Builder ---------- */
function renderStack(barId, legendId, items) {
  const total = items.reduce((acc, it) => acc + Math.max(0, it.val), 0) || 1;
  $(barId).innerHTML = items.map((it) => {
    const pct = (Math.max(0, it.val) / total) * 100;
    if (pct <= 0.05) return "";
    return `<div class="stack-seg" style="width:${pct.toFixed(2)}%;background:${it.color};" title="${escHtml(it.label)}: ${escHtml(it.text)} (${pct.toFixed(1)}%)"></div>`;
  }).join("");
  if (legendId) {
    $(legendId).innerHTML = items.map((it) =>
      `<span class="legend-item"><span class="swatch" style="background:${it.color};"></span>${escHtml(it.label)} <strong style="color:var(--text);">${escHtml(it.text)}</strong></span>`
    ).join("");
  }
}

/* ---------- Main Poll Loop ---------- */
async function poll() {
  if (paused) return;
  try {
    const url = initializedHistory
      ? "/dashboard/api/telemetry"
      : "/dashboard/api/telemetry?include_history=1";
    const res = await fetch(url, { cache: "no-store" });
    const d = await res.json();
    const eng = d.engine || {};
    const m = d.metrics || {};
    const g = (d.gpus && d.gpus[0]) || {};
    const h = d.host || {};

    if (!initializedHistory && Array.isArray(d.history)) {
      historyPts = d.history.slice(-MAX_PTS);
      initializedHistory = true;
    } else if (d.point) {
      const last = historyPts[historyPts.length - 1];
      if (!last || Math.abs((d.point.ts || 0) - (last.ts || 0)) >= 0.4) {
        historyPts.push(d.point);
        if (historyPts.length > MAX_PTS) historyPts.shift();
      } else {
        historyPts[historyPts.length - 1] = d.point;
      }
    }

    // Header
    $("modelTitle").textContent = eng.model || "SGLang Server";
    $("modelSub").textContent = `Context ${fmtNum(eng.context_length)} · QSA ${eng.qsa_indexer_dtype || "--"} · Chunk ${fmtNum(eng.chunked_prefill_size)}`;
    $("kvBadge").textContent = `KV ${eng.kv_cache_dtype || "--"} · ${fmtNum(eng.max_total_tokens)}`;
    $("specBadge").textContent = `SPEC ${eng.speculative_algorithm || "OFF"}`;
    $("uptimeBadge").textContent = `UP ${fmtUptime(d.uptime_sec || 0)}`;

    const phase = d.pd_phase || "IDLE";
    $("phaseText").textContent = phase;
    const isActive = phase !== "IDLE";
    const phaseCls = phase.includes("PREFILL") && phase.includes("DECODE")
      ? "violet" : phase === "PREFILL" ? "amber" : phase === "DECODE" ? "emerald" : "cyan";
    $("phasePill").className = `pill ${phaseCls}${isActive ? " pulse" : ""}`;

    // GPU Gauges
    $("gpuName").textContent = g.name || "GPU N/A";
    const usedGib = (g.mem_used_mib || 0) / 1024;
    const totalGib = (g.mem_total_mib || 0) / 1024;
    const freeGib = (g.mem_free_mib || 0) / 1024;
    const vramPct = g.mem_used_pct || 0;
    renderRadialGauge("gVram", vramPct, `${vramPct.toFixed(1)}%`, "VRAM", "#818cf8", "#c084fc");
    $("gVramSub").textContent = `${usedGib.toFixed(1)} / ${totalGib.toFixed(1)} GiB`;

    const gpuUtil = g.util_gpu_pct ?? 0;
    renderRadialGauge("gCore", gpuUtil, `${Math.round(gpuUtil)}%`, "UTIL", "#38bdf8", "#818cf8");
    $("gCoreSub").textContent = `SM ${fmtNum(g.clock_sm_mhz)} MHz`;

    const pwrW = g.power_w ?? 0;
    const pwrLim = g.power_limit_w || 575;
    const pwrPct = (pwrW / pwrLim) * 100;
    renderRadialGauge("gPower", pwrPct, `${Math.round(pwrW)}W`, `${pwrPct.toFixed(0)}%`, "#f59e0b", "#fb7185");
    $("gPowerSub").textContent = `Limit ${fmtNum(pwrLim)} W`;

    const tempC = g.temp_c ?? 0;
    const tColA = tempC >= 78 ? "#fb7185" : tempC >= 62 ? "#f59e0b" : "#10b981";
    const tColB = tempC >= 78 ? "#ef4444" : tempC >= 62 ? "#fb7185" : "#38bdf8";
    renderRadialGauge("gTemp", Math.min(100, tempC), `${Math.round(tempC)}°C`, "TEMP", tColA, tColB);
    $("gTempSub").textContent = `Fan ${g.fan_pct != null ? Math.round(g.fan_pct) + "%" : "--"}`;

    // VRAM Composition Breakdown
    const mu = eng.memory_usage || {};
    const wGb = Number(mu.weight || 0);
    const kvGb = Number(mu.kvcache || 0);
    const graphObj = mu.graph || {};
    const graphGb = Object.values(graphObj).reduce((a, b) => a + (Number(b) || 0), 0);
    const otherUsedGb = Math.max(0, usedGib - wGb - kvGb - graphGb);
    $("vramFreePill").textContent = `Free ${fmtNum(g.mem_free_mib)} MiB (${freeGib.toFixed(2)} GiB)`;
    renderStack("vramStackBar", "vramLegend", [
      { label: "Weights", val: wGb, color: "#6366f1", text: `${wGb.toFixed(2)} GB` },
      { label: "KV K8V8", val: kvGb, color: "#10b981", text: `${kvGb.toFixed(2)} GB` },
      { label: "Graphs", val: graphGb, color: "#f59e0b", text: `${graphGb.toFixed(2)} GB` },
      { label: "Draft/Mamba/Runtime", val: otherUsedGb, color: "#c084fc", text: `${otherUsedGb.toFixed(2)} GB` },
      { label: "Free", val: freeGib, color: "#1e293b", text: `${freeGib.toFixed(2)} GiB` },
    ]);

    // Host DDR5 & CPU
    const vcpus = h.cpu_count || 1;
    $("cpuInfo").textContent = `${vcpus} vCPU`;
    renderHostDonut(h.ram_used_pct || 0, h.ram_used_gib || 0, h.ram_total_gib || 0);
    const rssGib = h.sglang_rss_gib || 0;
    const ramTot = h.ram_total_gib || 1;
    $("sglangRssVal").textContent = `${rssGib.toFixed(1)} GiB`;
    $("sglangRssBar").style.width = `${Math.min(100, (rssGib / ramTot) * 100)}%`;

    const la = h.load_avg || [0, 0, 0];
    $("load1Val").textContent = `${la[0]} / ${vcpus}`;
    $("load1Bar").style.width = `${Math.min(100, (la[0] / vcpus) * 100)}%`;
    $("load515Val").textContent = `${la[1]} / ${la[2]}`;
    $("load5Bar").style.width = `${Math.min(100, (la[1] / vcpus) * 100)}%`;

    const off = eng.offloads || {};
    $("offloadGrid").innerHTML = [
      ["PLE Pinned", off.ple_pinned],
      ["embed_tokens", off.embed_tokens_pinned],
      ["visual On-Demand", off.visual_on_demand],
      ["DFlash2 KV Ring", off.dflash_kv_ring],
    ].map(([name, on]) => `
      <div class="off-tile ${on ? "on" : ""}">
        <span class="off-name">${escHtml(name)}</span>
        <span class="off-state ${on ? "on" : "off"}"><span class="dot"></span>${on ? "ON" : "OFF"}</span>
      </div>
    `).join("");

    // Throughput KPIs & Charts
    const liveDec = m.gen_throughput_tps > 0 ? m.gen_throughput_tps : (m.decode_tps_delta || 0);
    const livePre = m.prefill_tps_delta || 0;
    const peakDec = Math.max(liveDec, ...historyPts.map((p) => p.decode_tps || 0));
    $("decodeTps").innerHTML = `${liveDec.toFixed(1)} <small style="font-size:12px;color:var(--text-muted);">tok/s</small>`;
    $("prefillTps").innerHTML = `${livePre.toFixed(1)} <small style="font-size:12px;color:var(--text-muted);">tok/s</small>`;
    $("peakTps").textContent = `${peakDec.toFixed(1)} tok/s`;
    $("lastGenTps").textContent = `${fmtNum(eng.last_gen_throughput, 1)} tok/s`;

    $("hwKpiGpu").textContent = `${Math.round(gpuUtil)}%`;
    $("hwKpiMem").textContent = `${g.util_mem_pct != null ? Math.round(g.util_mem_pct) + "%" : "--"}`;
    $("hwKpiPwr").textContent = `${pwrW.toFixed(1)} W`;
    $("hwKpiTmp").textContent = `${tempC.toFixed(1)} °C`;
    $("hwKpiClk").textContent = `${fmtNum(g.clock_mem_mhz)} MHz`;

    renderThroughputChart();
    renderHwChart();

    // KV Cache & Mamba Pool
    const cap = eng.max_total_tokens || 1;
    const kvUsed = m.kv_used_tokens || m.num_used_tokens || 0;
    const kvEvict = m.kv_evictable_tokens || 0;
    const kvAvail = m.kv_available_tokens != null ? m.kv_available_tokens : Math.max(0, cap - kvUsed - kvEvict);
    const kvUsedPct = (kvUsed / cap) * 100;
    const kvEvictPct = (kvEvict / cap) * 100;
    $("kvPctBadge").textContent = `${kvUsedPct.toFixed(1)}% active`;
    $("kvMain").textContent = `${fmtNum(kvUsed)} / ${fmtNum(cap)}`;
    $("kvSplitSub").textContent = `Active ${fmtNum(kvUsed)} · Evict ${fmtNum(kvEvict)} · Free ${fmtNum(kvAvail)}`;
    renderMiniRing("kvMiniRing", kvUsedPct, kvEvictPct);
    renderStack("kvStackBar", null, [
      { label: "Active", val: kvUsed, color: "#10b981", text: fmtNum(kvUsed) },
      { label: "Evictable", val: kvEvict, color: "#38bdf8", text: fmtNum(kvEvict) },
      { label: "Free", val: kvAvail, color: "#1e293b", text: fmtNum(kvAvail) },
    ]);

    // Mamba Slots
    const mUsed = m.mamba_used_tokens || 0;
    const mEvict = m.mamba_evictable_tokens || 0;
    const mAvail = m.mamba_available_tokens || 0;
    const mTot = Math.max(mUsed + mEvict + mAvail, 1);
    $("mambaSlotLabel").textContent = `${mUsed} used · ${mEvict} cached · ${mTot} total`;
    const slotCount = Math.min(mTot, 12);
    let slotsHtml = "";
    for (let i = 0; i < slotCount; i++) {
      const cls = i < mUsed ? "used" : i < mUsed + mEvict ? "evict" : "";
      const txt = i < mUsed ? "ACT" : i < mUsed + mEvict ? "RAD" : String(i + 1);
      slotsHtml += `<div class="slot-box ${cls}" title="Mamba Slot ${i + 1}">${txt}</div>`;
    }
    $("mambaSlots").innerHTML = slotsHtml;

    // Radix Hit Rate & Cumulative Tokens
    const hitPct = (m.cache_hit_rate || 0) * 100;
    $("hitRateVal").textContent = `Hit ${hitPct.toFixed(1)}%`;
    const pTok = m.prompt_tokens_total || 0;
    const cTok = m.cached_tokens_total || 0;
    const gTok = m.generation_tokens_total || 0;
    renderStack("tokMixBar", "tokMixLegend", [
      { label: "Prompt", val: Math.max(0, pTok - cTok), color: "#38bdf8", text: fmtNum(pTok) },
      { label: "Cached", val: cTok, color: "#818cf8", text: fmtNum(cTok) },
      { label: "Gen", val: gTok, color: "#10b981", text: fmtNum(gTok) },
    ]);

    // DFlash2 Speculative Decoding
    $("specAlgoLabel").textContent = eng.speculative_algorithm || "OFF";
    const accLen = m.spec_accept_length || eng.avg_spec_accept_length || 0;
    const accRatePct = (m.spec_accept_rate || 0) * 100;
    $("specLenBig").innerHTML = `${accLen.toFixed(2)} <small style="font-size:12px;color:var(--text-muted);">tok/step</small>`;
    renderSemiGauge("specSemiGauge", accRatePct);

    let blkHtml = "";
    for (let i = 1; i <= 8; i++) {
      const fillPct = Math.max(0, Math.min(1, accLen - (i - 1))) * 100;
      blkHtml += `
        <div class="step-block">
          <div class="step-block-fill" style="width:${fillPct.toFixed(0)}%;"></div>
          <div class="step-block-num mono">${i}</div>
        </div>
      `;
    }
    $("specBlocks").innerHTML = blkHtml;
    renderSpecSpark();

    // Concurrency & Latency
    $("metricsFlag").textContent = m.enabled ? "Prometheus: ON" : "Prometheus: OFF";
    const runReq = m.num_running_reqs || 0;
    const qReq = m.num_queue_reqs || 0;
    const maxReq = Math.max(eng.max_running_requests || 2, runReq, 1);
    $("reqSlotSummary").textContent = `${runReq} / ${maxReq} running · ${qReq} queued`;
    let reqHtml = "";
    for (let i = 0; i < Math.min(maxReq, 8); i++) {
      const active = i < runReq;
      reqHtml += `<div class="slot-box ${active ? "req-active" : ""}">${active ? "RUN" : "IDLE"}</div>`;
    }
    if (qReq > 0) reqHtml += `<div class="slot-box used">+${qReq} Q</div>`;
    $("reqSlots").innerHTML = reqHtml;

    const ttft = m.ttft_avg_ms;
    const itl = m.itl_avg_ms;
    const e2e = m.e2e_avg_ms;
    $("latTtft").textContent = fmtMs(ttft);
    $("latItl").textContent = fmtMs(itl);
    $("latE2e").textContent = fmtMs(e2e);
    const barScale = (ms, refMs) => ms == null ? 0 : Math.min(100, Math.max(4, (Math.log10(ms + 1) / Math.log10(refMs + 1)) * 100));
    $("barTtft").style.width = `${barScale(ttft, 10000)}%`;
    $("barItl").style.width = `${barScale(itl, 200)}%`;
    $("barE2e").style.width = `${barScale(e2e, 30000)}%`;

    $("engineFootPills").innerHTML = `
      <span class="legend-item"><span class="swatch" style="background:var(--cyan);"></span>Chunk <strong>${fmtNum(eng.chunked_prefill_size)}</strong></span>
      <span class="legend-item"><span class="swatch" style="background:var(--violet);"></span>QSA <strong>${escHtml(eng.qsa_indexer_dtype || "--")}</strong></span>
      <span class="legend-item"><span class="swatch" style="background:var(--emerald);"></span>HTTP <strong>${Math.max(0, (m.http_requests_active || 1) - 1)}</strong></span>
    `;

    // Batches
    latestBatches = d.recent_batches || [];
    renderBatches();
    $("lastUpdated").textContent = `Updated ${new Date().toLocaleTimeString()}`;
  } catch (e) {
    $("phaseText").textContent = "OFFLINE";
    $("phasePill").className = "pill rose";
  }
}

/* ---------- UI Event Bindings ---------- */
function resetTimer() {
  if (timer) clearInterval(timer);
  timer = setInterval(poll, Number($("intervalSel").value));
}
$("intervalSel").addEventListener("change", resetTimer);
$("pauseBtn").addEventListener("click", () => {
  paused = !paused;
  $("pauseBtn").textContent = paused ? "继续" : "暂停";
  $("pauseBtn").classList.toggle("active", paused);
  if (!paused) poll();
});

$("hwSeriesToggles").addEventListener("click", (evt) => {
  const btn = evt.target.closest(".series-btn");
  if (!btn) return;
  const k = btn.dataset.key;
  hwVisible[k] = !hwVisible[k];
  btn.classList.toggle("muted", !hwVisible[k]);
  renderHwChart();
});

$("batchTabs").addEventListener("click", (evt) => {
  const tab = evt.target.closest(".tab");
  if (!tab) return;
  batchFilter = tab.dataset.filter;
  $("batchTabs").querySelectorAll(".tab").forEach((t) => t.classList.toggle("active", t === tab));
  renderBatches();
});

window.addEventListener("resize", () => {
  renderThroughputChart();
  renderHwChart();
  renderSpecSpark();
  renderBatches();
});

poll();
resetTimer();
</script>
</body>
</html>
"""
