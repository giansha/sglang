"""Built-in lightweight hardware + Prefill/Decode (PD) telemetry dashboard for SGLang."""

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
_PREV_COUNTERS: Dict[str, float] = {
    "ts": 0.0,
    "prompt_tokens": 0.0,
    "gen_tokens": 0.0,
    "cached_tokens": 0.0,
}

_BATCH_LINE_RE = re.compile(
    r"\[(?P<ts>[\d\-: ]+?)(?:\s+PID\d+)?\]\s+(?P<kind>Prefill batch|Decode batch),\s+(?P<body>.+)"
)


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

    # Sum RSS and VmLck (pinned/locked RAM) across python sglang processes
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
                    # Gauges/counters: aggregate across labels cleanly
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
        dt = max(now - _PREV_COUNTERS["ts"], 1e-3)
        dp = max(0.0, prompt_total - _PREV_COUNTERS["prompt_tokens"])
        dg = max(0.0, gen_total - _PREV_COUNTERS["gen_tokens"])
        prefill_tps = round(dp / dt, 1)
        decode_tps_delta = round(dg / dt, 1)

    _PREV_COUNTERS["ts"] = now
    _PREV_COUNTERS["prompt_tokens"] = prompt_total
    _PREV_COUNTERS["gen_tokens"] = gen_total
    _PREV_COUNTERS["cached_tokens"] = cached_total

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
        "cache_hit_rate": round(metrics.get("sglang:cache_hit_rate", 0.0), 4),
        "spec_accept_length": round(metrics.get("sglang:spec_accept_length", 0.0), 2),
        "spec_accept_rate": round(metrics.get("sglang:spec_accept_rate", 0.0), 4),
        "prompt_tokens_total": int(prompt_total),
        "generation_tokens_total": int(gen_total),
        "cached_tokens_total": int(cached_total),
        "ttft_avg_ms": avg_ms("sglang:time_to_first_token_seconds"),
        "itl_avg_ms": avg_ms("sglang:inter_token_latency_seconds"),
        "e2e_avg_ms": avg_ms("sglang:e2e_request_latency_seconds"),
    }


def _read_recent_batches_sync(limit: int = 16) -> List[Dict[str, str]]:
    log_path = os.environ.get("SGLANG_DASHBOARD_LOG_PATH", "/opt/qwen4/sglang.log")
    if not log_path or not os.path.exists(log_path):
        return []
    events: deque[Dict[str, str]] = deque(maxlen=limit)
    try:
        with open(log_path, "rb") as f:
            f.seek(0, os.SEEK_END)
            size = f.tell()
            read_size = min(size, 65536)
            f.seek(size - read_size)
            chunk = f.read().decode("utf-8", errors="ignore")
        for line in chunk.splitlines():
            m = _BATCH_LINE_RE.search(line)
            if m:
                events.append(
                    {
                        "ts": m.group("ts").strip(),
                        "kind": "PREFILL" if m.group("kind").startswith("Prefill") else "DECODE",
                        "detail": m.group("body").strip(),
                    }
                )
    except Exception:
        pass
    return list(reversed(events))


def _derive_pd_phase(prom: Dict[str, Any], recent_batches: List[Dict[str, str]]) -> str:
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


def register_dashboard_routes(app: FastAPI, get_global_state: Any) -> None:
    """Mount /dashboard and /dashboard/api/telemetry directly onto SGLang's FastAPI app."""

    @app.get("/dashboard", response_class=HTMLResponse, include_in_schema=False)
    async def dashboard_page():
        return HTMLResponse(content=_DASHBOARD_HTML)

    @app.get("/dashboard/api/telemetry", include_in_schema=False)
    async def dashboard_telemetry(request: Request):
        gpus_task = asyncio.to_thread(_query_gpu_sync)
        host_task = asyncio.to_thread(_query_host_memory_sync)
        prom_task = asyncio.to_thread(_collect_prometheus_metrics)
        batches_task = asyncio.to_thread(_read_recent_batches_sync, 16)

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
                internal_states = await tm.get_internal_state()
                st0 = internal_states[0] if internal_states else {}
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

        pd_phase = _derive_pd_phase(prom, recent_batches)

        return JSONResponse(
            {
                "timestamp": time.time(),
                "uptime_sec": int(time.time() - _BOOT_TIME),
                "pd_phase": pd_phase,
                "engine": engine_info,
                "gpus": gpus,
                "host": host,
                "metrics": prom,
                "recent_batches": recent_batches,
            }
        )


_DASHBOARD_HTML = """<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>SGLang Qwen4 Hardware &amp; PD Monitor</title>
<style>
  :root {
    --bg: #0b0f17;
    --panel: #131a26;
    --panel-2: #192233;
    --border: #253147;
    --text: #e6edf7;
    --muted: #8b9bb4;
    --accent: #38bdf8;
    --green: #22c55e;
    --amber: #f59e0b;
    --purple: #a78bfa;
    --rose: #fb7185;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0; padding: 18px 22px 32px;
    background: var(--bg); color: var(--text);
    font-family: ui-sans-serif, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "PingFang SC", "Microsoft YaHei", sans-serif;
    font-size: 13px;
  }
  .mono { font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; }
  header {
    display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between;
    gap: 12px; padding: 12px 16px; background: var(--panel);
    border: 1px solid var(--border); border-radius: 10px; margin-bottom: 14px;
  }
  .title-wrap { display: flex; align-items: center; gap: 10px; flex-wrap: wrap; }
  h1 { margin: 0; font-size: 16px; font-weight: 700; letter-spacing: 0.2px; }
  .pill {
    display: inline-flex; align-items: center; gap: 6px;
    padding: 3px 9px; border-radius: 999px; font-size: 11px; font-weight: 600;
    background: var(--panel-2); border: 1px solid var(--border); color: var(--text);
  }
  .pill.green { border-color: rgba(34,197,94,.45); color: #86efac; background: rgba(34,197,94,.12); }
  .pill.blue { border-color: rgba(56,189,248,.45); color: #7dd3fc; background: rgba(56,189,248,.12); }
  .pill.amber { border-color: rgba(245,158,11,.5); color: #fcd34d; background: rgba(245,158,11,.14); }
  .pill.purple { border-color: rgba(167,139,250,.5); color: #ddd6fe; background: rgba(167,139,250,.14); }
  .pill.rose { border-color: rgba(251,113,133,.5); color: #fecdd3; background: rgba(251,113,133,.14); }
  .dot { width: 7px; height: 7px; border-radius: 50%; background: currentColor; }
  .controls { display: flex; align-items: center; gap: 8px; }
  select, button {
    background: var(--panel-2); color: var(--text); border: 1px solid var(--border);
    border-radius: 6px; padding: 5px 10px; font-size: 12px; cursor: pointer;
  }
  button:hover, select:hover { border-color: var(--accent); }
  .grid { display: grid; gap: 12px; margin-bottom: 12px; }
  .g3 { grid-template-columns: repeat(auto-fit, minmax(300px, 1fr)); }
  .g4 { grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); }
  .g2 { grid-template-columns: repeat(auto-fit, minmax(380px, 1fr)); }
  .card {
    background: var(--panel); border: 1px solid var(--border); border-radius: 10px;
    padding: 14px 16px;
  }
  .card-title {
    font-size: 11px; text-transform: uppercase; letter-spacing: 0.7px;
    color: var(--muted); margin: 0 0 10px; display: flex; justify-content: space-between; align-items: center;
  }
  .big { font-size: 24px; font-weight: 700; line-height: 1.15; }
  .sub { font-size: 12px; color: var(--muted); margin-top: 4px; }
  .bar-bg {
    height: 8px; background: #0c121d; border-radius: 999px; overflow: hidden;
    border: 1px solid #1e293b; margin: 8px 0 6px;
  }
  .bar-fill { height: 100%; border-radius: 999px; transition: width .35s ease; }
  .kv-row { display: flex; justify-content: space-between; padding: 4px 0; border-bottom: 1px solid rgba(37,49,71,.45); }
  .kv-row:last-child { border-bottom: none; }
  .kv-k { color: var(--muted); }
  .kv-v { font-weight: 600; }
  .tags { display: flex; flex-wrap: wrap; gap: 6px; margin-top: 8px; }
  svg.spark { width: 100%; height: 68px; display: block; margin-top: 6px; background: #0d131f; border-radius: 6px; border: 1px solid #1d273a; }
  .log-box {
    max-height: 240px; overflow-y: auto; background: #0b1019;
    border: 1px solid #1e293b; border-radius: 8px; padding: 8px 10px;
    font-size: 11.5px; line-height: 1.55;
  }
  .log-item { display: flex; gap: 8px; padding: 2px 0; border-bottom: 1px dashed rgba(37,49,71,.35); }
  .log-item:last-child { border-bottom: none; }
  .badge-p { color: #38bdf8; font-weight: 700; min-width: 58px; }
  .badge-d { color: #22c55e; font-weight: 700; min-width: 58px; }
  .ts { color: var(--muted); white-space: nowrap; }
</style>
</head>
<body>
<header>
  <div class="title-wrap">
    <h1 id="modelTitle">SGLang Monitor</h1>
    <span id="phasePill" class="pill blue"><span class="dot"></span><span id="phaseText">IDLE</span></span>
    <span id="kvBadge" class="pill purple">KV: --</span>
    <span id="specBadge" class="pill green">SPEC: --</span>
    <span id="uptimeBadge" class="pill">Uptime: --</span>
  </div>
  <div class="controls">
    <select id="intervalSel">
      <option value="1000" selected>1s 刷新</option>
      <option value="2000">2s 刷新</option>
      <option value="5000">5s 刷新</option>
    </select>
    <button id="pauseBtn">暂停</button>
    <a href="/metrics" target="_blank" style="color:var(--accent);text-decoration:none;font-size:12px;">/metrics</a>
  </div>
</header>

<!-- Row 1: Hardware -->
<div class="grid g3">
  <div class="card">
    <div class="card-title"><span>GPU Hardware</span><span id="gpuName" class="mono">--</span></div>
    <div style="display:flex;justify-content:space-between;align-items:baseline;">
      <div class="big mono" id="vramMain">-- / -- MiB</div>
      <div class="mono" id="gpuUtilMain" style="font-size:16px;color:var(--accent);">GPU --%</div>
    </div>
    <div class="bar-bg"><div id="vramBar" class="bar-fill" style="width:0%;background:linear-gradient(90deg,#38bdf8,#a78bfa);"></div></div>
    <div class="kv-row"><span class="kv-k">温度 / 风扇</span><span class="kv-v mono" id="gpuTempFan">-- °C / --%</span></div>
    <div class="kv-row"><span class="kv-k">功耗 / 限制</span><span class="kv-v mono" id="gpuPower">-- W / -- W</span></div>
    <div class="kv-row"><span class="kv-k">SM / 显存频率</span><span class="kv-v mono" id="gpuClock">-- / -- MHz</span></div>
    <div class="kv-row"><span class="kv-k">剩余显存 / 显存带宽占比</span><span class="kv-v mono" id="gpuFreeMem">-- MiB / --%</span></div>
  </div>

  <div class="card">
    <div class="card-title"><span>Host DDR5 &amp; Offloads</span><span id="cpuInfo" class="mono">-- cores</span></div>
    <div style="display:flex;justify-content:space-between;align-items:baseline;">
      <div class="big mono" id="ramMain">-- / -- GiB</div>
      <div class="mono" id="ramPct" style="font-size:15px;color:var(--purple);">--%</div>
    </div>
    <div class="bar-bg"><div id="ramBar" class="bar-fill" style="width:0%;background:linear-gradient(90deg,#a78bfa,#38bdf8);"></div></div>
    <div class="kv-row"><span class="kv-k">SGLang 进程 RSS / 锁页</span><span class="kv-v mono" id="procMem">-- GiB / -- GiB</span></div>
    <div class="kv-row"><span class="kv-k">CPU Load (1m / 5m / 15m)</span><span class="kv-v mono" id="cpuLoad">--</span></div>
    <div class="tags" id="offloadTags"></div>
  </div>

  <div class="card">
    <div class="card-title"><span>Prefill / Decode &amp; DFlash2</span><span id="metricsFlag" class="mono">--</span></div>
    <div style="display:grid;grid-template-columns:1fr 1fr;gap:10px;margin-bottom:8px;">
      <div>
        <div class="sub" style="margin:0;">Decode 吞吐</div>
        <div class="big mono" id="decodeTps" style="color:var(--green);">0.0</div>
        <div class="sub">tok/s (last: <span id="lastGenTps" class="mono">--</span>)</div>
      </div>
      <div>
        <div class="sub" style="margin:0;">Prefill 吞吐</div>
        <div class="big mono" id="prefillTps" style="color:var(--accent);">0.0</div>
        <div class="sub">tok/s (chunk: <span id="chunkSize" class="mono">--</span>)</div>
      </div>
    </div>
    <div class="kv-row"><span class="kv-k">运行中 / 排队 / 上限</span><span class="kv-v mono" id="reqCounts">0 / 0 / --</span></div>
    <div class="kv-row"><span class="kv-k">DFlash2 接受长度 / 接受率</span><span class="kv-v mono" id="specStats">-- / --%</span></div>
    <div class="kv-row"><span class="kv-k">平均 TTFT / ITL (TPOT)</span><span class="kv-v mono" id="latStats">-- ms / -- ms</span></div>
  </div>
</div>

<!-- Row 2: Memory Pools -->
<div class="grid g3">
  <div class="card">
    <div class="card-title"><span>KV Cache Pool (K8V8)</span><span id="kvPct" class="mono">0.0%</span></div>
    <div class="big mono" id="kvMain">0 / 524,288</div>
    <div class="bar-bg"><div id="kvBar" class="bar-fill" style="width:0%;background:linear-gradient(90deg,#22c55e,#f59e0b);"></div></div>
    <div class="kv-row"><span class="kv-k">Used / Evictable / Avail</span><span class="kv-v mono" id="kvSplit">--</span></div>
    <div class="kv-row"><span class="kv-k">Static Weights / KV VRAM</span><span class="kv-v mono" id="staticMem">--</span></div>
  </div>

  <div class="card">
    <div class="card-title"><span>Mamba / GDN State &amp; Radix Cache</span><span id="mambaPct" class="mono">0.0%</span></div>
    <div class="big mono" id="hitRateMain">Hit --%</div>
    <div class="bar-bg"><div id="mambaBar" class="bar-fill" style="width:0%;background:linear-gradient(90deg,#f59e0b,#fb7185);"></div></div>
    <div class="kv-row"><span class="kv-k">Mamba Slots (Used / Evict / Avail)</span><span class="kv-v mono" id="mambaSplit">--</span></div>
    <div class="kv-row"><span class="kv-k">累计 Prompt / Cached / Gen</span><span class="kv-v mono" id="tokTotals">--</span></div>
  </div>

  <div class="card">
    <div class="card-title"><span>Live Curves (60s Window)</span><span class="mono" style="color:var(--green);">Decode</span> / <span class="mono" style="color:var(--accent);">GPU%</span></div>
    <svg id="chartThroughput" class="spark" viewBox="0 0 300 68" preserveAspectRatio="none"></svg>
    <svg id="chartGpu" class="spark" viewBox="0 0 300 68" preserveAspectRatio="none"></svg>
  </div>
</div>

<!-- Row 3: Live PD Batch Feed -->
<div class="card">
  <div class="card-title">
    <span>Recent Prefill / Decode Batches</span>
    <span id="lastUpdated" class="mono">--</span>
  </div>
  <div class="log-box mono" id="batchLog">Waiting for batches...</div>
</div>

<script>
const histDecode = [], histGpu = [], histVram = [];
const MAX_PTS = 60;
let timer = null, paused = false;

const $ = (id) => document.getElementById(id);
const fmtNum = (n) => (n == null || isNaN(n)) ? "--" : Number(n).toLocaleString();
const fmtUptime = (s) => {
  const h = Math.floor(s / 3600), m = Math.floor((s % 3600) / 60), sec = s % 60;
  return `${h}h ${m}m ${sec}s`;
};

function drawSpark(svgId, seriesA, colorA, maxA, seriesB, colorB, maxB) {
  const svg = $(svgId);
  const w = 300, h = 68, pad = 4;
  const toPath = (arr, maxV) => {
    if (!arr.length) return "";
    const top = Math.max(maxV || 1, ...arr, 1);
    return arr.map((v, i) => {
      const x = arr.length === 1 ? w : (i / (MAX_PTS - 1)) * w;
      const y = h - pad - (Math.min(v, top) / top) * (h - pad * 2);
      return `${i === 0 ? "M" : "L"}${x.toFixed(1)},${y.toFixed(1)}`;
    }).join(" ");
  };
  let html = `<line x1="0" y1="${h/2}" x2="${w}" y2="${h/2}" stroke="#1e293b" stroke-dasharray="3,3" stroke-width="1"/>`;
  if (seriesB && seriesB.length) {
    html += `<path d="${toPath(seriesB, maxB)}" fill="none" stroke="${colorB}" stroke-width="1.5" opacity="0.75"/>`;
  }
  if (seriesA && seriesA.length) {
    html += `<path d="${toPath(seriesA, maxA)}" fill="none" stroke="${colorA}" stroke-width="2"/>`;
  }
  svg.innerHTML = html;
}

async function poll() {
  if (paused) return;
  try {
    const res = await fetch("/dashboard/api/telemetry", { cache: "no-store" });
    const d = await res.json();
    const eng = d.engine || {};
    const m = d.metrics || {};
    const g = (d.gpus && d.gpus[0]) || {};
    const h = d.host || {};

    $("modelTitle").textContent = eng.model || "SGLang Server";
    $("kvBadge").textContent = `KV: ${eng.kv_cache_dtype || "--"} (${fmtNum(eng.max_total_tokens)})`;
    $("specBadge").textContent = `SPEC: ${eng.speculative_algorithm || "OFF"}`;
    $("uptimeBadge").textContent = `Uptime: ${fmtUptime(d.uptime_sec || 0)}`;

    const phase = d.pd_phase || "IDLE";
    $("phaseText").textContent = phase;
    $("phasePill").className = "pill " + (
      phase.includes("PREFILL") && phase.includes("DECODE") ? "purple" :
      phase === "PREFILL" ? "amber" :
      phase === "DECODE" ? "green" : "blue"
    );

    // GPU
    $("gpuName").textContent = g.name || "GPU N/A";
    $("vramMain").textContent = `${fmtNum(g.mem_used_mib)} / ${fmtNum(g.mem_total_mib)} MiB`;
    $("gpuUtilMain").textContent = `GPU ${g.util_gpu_pct ?? "--"}%`;
    $("vramBar").style.width = `${Math.min(100, g.mem_used_pct || 0)}%`;
    $("gpuTempFan").textContent = `${g.temp_c ?? "--"} °C / ${g.fan_pct ?? "--"}%`;
    $("gpuPower").textContent = `${g.power_w != null ? g.power_w.toFixed(1) : "--"} W / ${g.power_limit_w != null ? g.power_limit_w.toFixed(0) : "--"} W`;
    $("gpuClock").textContent = `${g.clock_sm_mhz ?? "--"} / ${g.clock_mem_mhz ?? "--"} MHz`;
    $("gpuFreeMem").textContent = `${fmtNum(g.mem_free_mib)} MiB / ${g.util_mem_pct ?? "--"}%`;

    // Host
    $("cpuInfo").textContent = `${h.cpu_count || "--"} vCPU`;
    $("ramMain").textContent = `${h.ram_used_gib ?? "--"} / ${h.ram_total_gib ?? "--"} GiB`;
    $("ramPct").textContent = `${h.ram_used_pct ?? "--"}%`;
    $("ramBar").style.width = `${Math.min(100, h.ram_used_pct || 0)}%`;
    $("procMem").textContent = `${h.sglang_rss_gib ?? "--"} GiB / ${h.sglang_pinned_gib ?? "--"} GiB`;
    $("cpuLoad").textContent = (h.load_avg || []).join(" / ") || "--";

    const off = eng.offloads || {};
    $("offloadTags").innerHTML = [
      ["PLE Pinned", off.ple_pinned],
      ["embed_tokens Pinned", off.embed_tokens_pinned],
      ["visual On-Demand", off.visual_on_demand],
      ["DFlash2 KV Ring", off.dflash_kv_ring],
    ].map(([label, on]) =>
      `<span class="pill ${on ? "green" : ""}">${label}: ${on ? "ON" : "OFF"}</span>`
    ).join("");

    // PD & Spec
    $("metricsFlag").textContent = m.enabled ? "Prometheus: ON" : "Prometheus: OFF (--enable-metrics)";
    const liveDec = m.gen_throughput_tps > 0 ? m.gen_throughput_tps : (m.decode_tps_delta || 0);
    $("decodeTps").textContent = liveDec.toFixed(1);
    $("lastGenTps").textContent = `${eng.last_gen_throughput ?? 0} tok/s`;
    $("prefillTps").textContent = (m.prefill_tps_delta || 0).toFixed(1);
    $("chunkSize").textContent = eng.chunked_prefill_size ?? "--";
    $("reqCounts").textContent = `${m.num_running_reqs ?? 0} / ${m.num_queue_reqs ?? 0} / ${eng.max_running_requests ?? "--"}`;
    const accLen = m.spec_accept_length || eng.avg_spec_accept_length || 0;
    const accRate = ((m.spec_accept_rate || 0) * 100).toFixed(1);
    $("specStats").textContent = `${accLen.toFixed(2)} tok/step / ${accRate}%`;
    $("latStats").textContent = `${m.ttft_avg_ms ?? "--"} ms / ${m.itl_avg_ms ?? "--"} ms`;

    // KV & Mamba
    const cap = eng.max_total_tokens || 1;
    const usedTok = m.kv_used_tokens || m.num_used_tokens || 0;
    const kvPct = ((m.full_token_usage || m.token_usage || (usedTok / cap)) * 100);
    $("kvPct").textContent = `${kvPct.toFixed(1)}%`;
    $("kvMain").textContent = `${fmtNum(usedTok)} / ${fmtNum(cap)}`;
    $("kvBar").style.width = `${Math.min(100, kvPct)}%`;
    $("kvSplit").textContent = `${fmtNum(m.kv_used_tokens)} / ${fmtNum(m.kv_evictable_tokens)} / ${fmtNum(m.kv_available_tokens)}`;
    const mu = eng.memory_usage || {};
    $("staticMem").textContent = `${mu.weight ?? "--"} GB / ${mu.kvcache ?? "--"} GB`;

    const mPct = (m.mamba_usage || 0) * 100;
    $("mambaPct").textContent = `Mamba ${mPct.toFixed(1)}%`;
    $("hitRateMain").textContent = `Hit ${((m.cache_hit_rate || 0) * 100).toFixed(1)}%`;
    $("mambaBar").style.width = `${Math.min(100, mPct)}%`;
    $("mambaSplit").textContent = `${fmtNum(m.mamba_used_tokens)} / ${fmtNum(m.mamba_evictable_tokens)} / ${fmtNum(m.mamba_available_tokens)}`;
    $("tokTotals").textContent = `${fmtNum(m.prompt_tokens_total)} / ${fmtNum(m.cached_tokens_total)} / ${fmtNum(m.generation_tokens_total)}`;

    // Curves
    histDecode.push(liveDec); if (histDecode.length > MAX_PTS) histDecode.shift();
    histGpu.push(g.util_gpu_pct || 0); if (histGpu.length > MAX_PTS) histGpu.shift();
    histVram.push(g.mem_used_pct || 0); if (histVram.length > MAX_PTS) histVram.shift();
    drawSpark("chartThroughput", histDecode, "#22c55e", 300, null, null, null);
    drawSpark("chartGpu", histGpu, "#38bdf8", 100, histVram, "#a78bfa", 100);

    // Recent batches
    const batches = d.recent_batches || [];
    $("batchLog").innerHTML = batches.length
      ? batches.map((b) =>
          `<div class="log-item"><span class="ts">${b.ts}</span><span class="${b.kind === "PREFILL" ? "badge-p" : "badge-d"}">[${b.kind}]</span><span>${b.detail}</span></div>`
        ).join("")
      : "<div class='sub'>暂无最近 Prefill/Decode 批次日志</div>";
    $("lastUpdated").textContent = new Date().toLocaleTimeString();
  } catch (e) {
    $("phaseText").textContent = "OFFLINE";
    $("phasePill").className = "pill rose";
  }
}

function resetTimer() {
  if (timer) clearInterval(timer);
  timer = setInterval(poll, Number($("intervalSel").value));
}
$("intervalSel").addEventListener("change", resetTimer);
$("pauseBtn").addEventListener("click", () => {
  paused = !paused;
  $("pauseBtn").textContent = paused ? "继续" : "暂停";
  if (!paused) poll();
});
poll();
resetTimer();
</script>
</body>
</html>
"""
