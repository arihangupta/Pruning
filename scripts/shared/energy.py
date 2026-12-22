"""Energy measurement.

Primary GPU energy:  NVML nvmlDeviceGetTotalEnergyConsumption (mJ counter, Volta+), read at
                     window start/end. If unsupported, nvmlDeviceGetPowerUsage is sampled at
                     >= 20 Hz (config.ENERGY['power_sample_hz']) in a background thread and
                     integrated with the trapezoid rule. NOTE: on some GPUs (e.g. A100/H100
                     with recent drivers) GetPowerUsage is itself a ~1 s moving average, which
                     is why the counter is preferred; the method used is recorded per window.
Idle power:          measured once per session (default 30 s, GPU idle). Every window reports
                     energy raw and idle-subtracted (raw - idle_W * wall_s).
CPU energy:          Intel/AMD RAPL via /sys/class/powercap (package + dram domains) when
                     readable; polled at 1 Hz so counter wrap-around is handled.
CodeCarbon:          secondary whole-machine estimate (measure_power_secs=1). Its CPU tracking
                     mode (RAPL vs TDP/constant fallback), country/region and carbon intensity are
                     recorded. Failures (e.g. "another instance running") are recorded in
                     cc_status and logged loudly - never silently turned into NaN.
Telemetry (1 Hz):    SM/memory clocks, temperature, enforced power limit, GPU utilization,
                     memory-bandwidth utilization, throttle reasons. A window is flagged
                     `throttled` if any sample shows power-cap, thermal or HW slowdown.

Usage:
    sess = energy.init_session()          # once, at process start, GPU idle
    with energy.EnergyWindow("kd_train_ep3") as w:
        ...compression compute only...
    w.result["energy_J"]                  # idle-subtracted GPU energy (primary)

Windows can never be nested (asserted). Use CompressionLedger to sum several sequential
windows (e.g. one per training epoch, with validation between them outside any window).
"""
from __future__ import annotations

import glob
import inspect
import logging
import math
import os
import threading
import time
import warnings
from contextlib import contextmanager
from typing import Dict, List, Optional

from . import config

log = logging.getLogger("energy")

# NVML throttle / clock-event reason bits that indicate a slowed-down GPU
_THROTTLE_MASK = 0x4 | 0x8 | 0x20 | 0x40 | 0x80   # SwPowerCap, HwSlowdown, SwThermal, HwThermal, HwPowerBrake
_ACTIVE_WINDOW: Optional[str] = None
_SESSION: Optional["EnergySession"] = None


def _nan():
    return float("nan")


# ---------------------------------------------------------------------------
# NVML
# ---------------------------------------------------------------------------
class _NvmlGpu:
    def __init__(self, cuda_index: int = 0):
        self.ok = False
        self.reason = ""
        self.supports_total_energy = False
        try:
            import pynvml
        except Exception as e:  # noqa: BLE001
            self.reason = f"pynvml not importable ({e}); install nvidia-ml-py"
            warnings.warn(f"[energy] {self.reason}. GPU energy will be unavailable.")
            return
        self.nv = pynvml
        try:
            pynvml.nvmlInit()
            self.handle = self._handle_for_cuda_device(cuda_index)
            self.name = _s(pynvml.nvmlDeviceGetName(self.handle))
            self.driver = _s(pynvml.nvmlSystemGetDriverVersion())
            self.ok = True
        except Exception as e:  # noqa: BLE001
            self.reason = f"NVML init failed: {e}"
            warnings.warn(f"[energy] {self.reason}")
            return
        try:
            pynvml.nvmlDeviceGetTotalEnergyConsumption(self.handle)
            self.supports_total_energy = True
        except Exception:  # noqa: BLE001
            self.supports_total_energy = False

    def _handle_for_cuda_device(self, cuda_index: int):
        """CUDA ordinal != NVML index when CUDA_VISIBLE_DEVICES is set: map via UUID."""
        nv = self.nv
        try:
            import torch
            if torch.cuda.is_available():
                props = torch.cuda.get_device_properties(cuda_index)
                uuid = getattr(props, "uuid", None)
                if uuid is not None:
                    u = str(uuid)
                    u = u if u.startswith("GPU-") else f"GPU-{u}"
                    return nv.nvmlDeviceGetHandleByUUID(u)
        except Exception as e:  # noqa: BLE001
            warnings.warn(f"[energy] UUID mapping failed ({e}); falling back to NVML index")
        vis = os.environ.get("CUDA_VISIBLE_DEVICES")
        idx = int(vis.split(",")[cuda_index]) if vis and vis.split(",")[cuda_index].strip().isdigit() else cuda_index
        return nv.nvmlDeviceGetHandleByIndex(idx)

    def energy_mJ(self) -> float:
        return float(self.nv.nvmlDeviceGetTotalEnergyConsumption(self.handle))

    def power_W(self) -> float:
        return self.nv.nvmlDeviceGetPowerUsage(self.handle) / 1000.0

    def telemetry(self) -> Dict[str, float]:
        nv, h = self.nv, self.handle
        t = {}
        for key, fn in [
            ("sm_clock_MHz", lambda: nv.nvmlDeviceGetClockInfo(h, nv.NVML_CLOCK_SM)),
            ("mem_clock_MHz", lambda: nv.nvmlDeviceGetClockInfo(h, nv.NVML_CLOCK_MEM)),
            ("temp_C", lambda: nv.nvmlDeviceGetTemperature(h, nv.NVML_TEMPERATURE_GPU)),
            ("power_limit_W", lambda: nv.nvmlDeviceGetEnforcedPowerLimit(h) / 1000.0),
            ("power_W", lambda: nv.nvmlDeviceGetPowerUsage(h) / 1000.0),
        ]:
            try:
                t[key] = float(fn())
            except Exception:  # noqa: BLE001
                t[key] = _nan()
        try:
            u = nv.nvmlDeviceGetUtilizationRates(h)
            t["gpu_util_pct"], t["mem_bw_util_pct"] = float(u.gpu), float(u.memory)
        except Exception:  # noqa: BLE001
            t["gpu_util_pct"] = t["mem_bw_util_pct"] = _nan()
        reasons = None
        for fn_name in ("nvmlDeviceGetCurrentClocksEventReasons", "nvmlDeviceGetCurrentClocksThrottleReasons"):
            fn = getattr(nv, fn_name, None)
            if fn is not None:
                try:
                    reasons = int(fn(h))
                    break
                except Exception:  # noqa: BLE001
                    pass
        t["throttle_reasons"] = reasons if reasons is not None else -1
        t["throttled"] = float(reasons is not None and (reasons & _THROTTLE_MASK) != 0)
        return t

    def info(self) -> Dict[str, str]:
        if not self.ok:
            return {"gpu_name": "unavailable", "driver": "unavailable", "nvml_reason": self.reason}
        out = {"gpu_name": self.name, "driver": self.driver,
               "gpu_energy_method": "nvml_total_energy" if self.supports_total_energy
               else f"nvml_power_integration@{config.ENERGY['power_sample_hz']}Hz"}
        try:
            mode = self.nv.nvmlDeviceGetPersistenceMode(self.handle)
            out["persistence_mode"] = "on" if mode else "off"
        except Exception:  # noqa: BLE001
            pass
        return out


def _s(x):
    return x.decode() if isinstance(x, bytes) else str(x)


# ---------------------------------------------------------------------------
# RAPL
# ---------------------------------------------------------------------------
class _Rapl:
    """Accumulates package (+dram) energy from /sys/class/powercap with wrap handling."""

    def __init__(self):
        self.domains = []
        for d in sorted(glob.glob("/sys/class/powercap/intel-rapl:*")):
            name_f, e_f, r_f = os.path.join(d, "name"), os.path.join(d, "energy_uj"), os.path.join(d, "max_energy_range_uj")
            try:
                name = open(name_f).read().strip()
                if not (name.startswith("package") or name == "dram"):
                    continue
                int(open(e_f).read())
                rng = int(open(r_f).read()) if os.path.exists(r_f) else 2**32
                self.domains.append({"path": e_f, "name": f"{os.path.basename(d)}:{name}", "range": rng})
            except Exception:  # noqa: BLE001 - unreadable (often root-only since 2020)
                continue
        self.ok = bool(self.domains)
        self.reason = "" if self.ok else "RAPL not readable (/sys/class/powercap missing or root-only)"
        self._last = None
        self.total_uJ = 0.0

    def _read(self):
        return [int(open(d["path"]).read()) for d in self.domains]

    def reset(self):
        self._last = self._read() if self.ok else None
        self.total_uJ = 0.0

    def poll(self):
        if not self.ok or self._last is None:
            return
        cur = self._read()
        for i, (c, l) in enumerate(zip(cur, self._last)):
            self.total_uJ += (c - l) if c >= l else (c + self.domains[i]["range"] - l)
        self._last = cur


# ---------------------------------------------------------------------------
# Background sampler
# ---------------------------------------------------------------------------
class _Sampler(threading.Thread):
    def __init__(self, gpu: _NvmlGpu, rapl: _Rapl, integrate_power: bool):
        super().__init__(daemon=True)
        self.gpu, self.rapl, self.integrate = gpu, rapl, integrate_power
        self.stop_evt = threading.Event()
        self.samples: List[Dict[str, float]] = []
        self.energy_J = 0.0
        self.n_power = 0
        hz = config.ENERGY["power_sample_hz"] if integrate_power else config.ENERGY["telemetry_hz"]
        self.period = 1.0 / max(hz, 1e-3)
        self.tele_every = max(1, int(round(hz / config.ENERGY["telemetry_hz"])))

    def run(self):
        last_t, last_p = None, None
        tick = 0
        while not self.stop_evt.is_set():
            now = time.perf_counter()
            if self.integrate and self.gpu.ok:
                try:
                    p = self.gpu.power_W()
                    if last_t is not None:
                        self.energy_J += 0.5 * (p + last_p) * (now - last_t)
                    last_t, last_p = now, p
                    self.n_power += 1
                except Exception:  # noqa: BLE001
                    pass
            if tick % self.tele_every == 0:
                if self.gpu.ok:
                    self.samples.append(self.gpu.telemetry())
                self.rapl.poll()
            tick += 1
            self.stop_evt.wait(self.period)
        # final power sample to close the integral
        if self.integrate and self.gpu.ok and last_t is not None:
            now = time.perf_counter()
            p = self.gpu.power_W()
            self.energy_J += 0.5 * (p + last_p) * (now - last_t)


def _summarize_telemetry(samples: List[Dict[str, float]]) -> Dict[str, float]:
    if not samples:
        return {"telem_n": 0, "throttled": False, "throttled_frac": _nan()}
    out = {"telem_n": len(samples)}
    for k in ["sm_clock_MHz", "mem_clock_MHz", "temp_C", "power_limit_W", "gpu_util_pct", "mem_bw_util_pct", "power_W"]:
        vals = [s[k] for s in samples if not math.isnan(s.get(k, _nan()))]
        if vals:
            out[f"telem_{k}_mean"] = sum(vals) / len(vals)
            out[f"telem_{k}_min"] = min(vals)
            out[f"telem_{k}_max"] = max(vals)
    th = [s["throttled"] for s in samples]
    out["throttled_frac"] = sum(th) / len(th)
    out["throttled"] = bool(out["throttled_frac"] > 0)
    reasons = 0
    for s in samples:
        if s.get("throttle_reasons", -1) >= 0:
            reasons |= int(s["throttle_reasons"])
    out["throttle_reasons_or"] = hex(reasons)
    return out


# ---------------------------------------------------------------------------
# CodeCarbon (secondary)
# ---------------------------------------------------------------------------
class _CodeCarbon:
    def __init__(self, name: str):
        self.name, self.tracker, self.status = name, None, "disabled"
        if not config.ENERGY["codecarbon"]:
            return
        iso = config.ENERGY.get("codecarbon_country_iso")
        try:
            if iso:
                from codecarbon import OfflineEmissionsTracker as EmissionsTracker
            else:
                from codecarbon import EmissionsTracker
        except Exception as e:  # noqa: BLE001
            self.status = f"unavailable: {e}"
            warnings.warn(f"[energy] CodeCarbon unavailable ({e}); cc_* columns will be NaN with cc_status recorded")
            return
        kwargs = dict(project_name=name, measure_power_secs=config.ENERGY["codecarbon_measure_power_secs"],
                      save_to_file=False, log_level="error", tracking_mode="machine")
        if iso:
            kwargs["country_iso_code"] = iso
            if config.ENERGY.get("codecarbon_region"):
                kwargs["region"] = config.ENERGY["codecarbon_region"]
        params = inspect.signature(EmissionsTracker.__init__).parameters
        if "allow_multiple_runs" in params:
            kwargs["allow_multiple_runs"] = True   # we never nest; this avoids lock-file collisions with other processes
        kwargs = {k: v for k, v in kwargs.items() if k in params or k == "project_name"}
        try:
            logging.getLogger("codecarbon").setLevel(logging.ERROR)
            self.tracker = EmissionsTracker(**kwargs)
            self.tracker.start()
            self.status = "running"
        except Exception as e:  # noqa: BLE001
            self._fail(f"start failed: {e}")

    def _fail(self, msg):
        self.status = f"error: {msg}"
        self.tracker = None
        log.error("[energy] CodeCarbon %s (window %s)", msg, self.name)
        warnings.warn(f"[energy] CodeCarbon {msg} (window {self.name})")
        if config.ENERGY["codecarbon_required"]:
            raise RuntimeError(f"CodeCarbon failed: {msg}")

    def stop(self) -> Dict[str, object]:
        out = {"cc_status": self.status, "cc_energy_kWh": _nan(), "cc_emissions_kg": _nan(),
               "cc_carbon_intensity_g_per_kWh": _nan(), "cc_country": "", "cc_region": "", "cc_cpu_mode": ""}
        if self.tracker is None:
            return out
        try:
            self.tracker.stop()
        except Exception as e:  # noqa: BLE001
            self._fail(f"stop failed: {e}")
            out["cc_status"] = self.status
            return out
        data = getattr(self.tracker, "final_emissions_data", None)
        if data is None:
            self._fail("no final_emissions_data (tracker did not run - another instance or scheduler failure?)")
            out["cc_status"] = self.status
            return out
        e_kwh = float(getattr(data, "energy_consumed", _nan()))
        em = float(getattr(data, "emissions", _nan()))
        out.update({"cc_status": "ok", "cc_energy_kWh": e_kwh, "cc_emissions_kg": em,
                    "cc_carbon_intensity_g_per_kWh": (em / e_kwh * 1000.0) if e_kwh and e_kwh > 0 else _nan(),
                    "cc_country": str(getattr(data, "country_iso_code", "") or getattr(data, "country_name", "")),
                    "cc_region": str(getattr(data, "region", "") or ""),
                    "cc_cpu_mode": self._cpu_mode()})
        return out

    def _cpu_mode(self) -> str:
        try:
            for h in getattr(self.tracker, "_hardware", []):
                if type(h).__name__ == "CPU":
                    return str(getattr(h, "_mode", "unknown"))
        except Exception:  # noqa: BLE001
            pass
        return "unknown"


# ---------------------------------------------------------------------------
# Session (idle power) and windows
# ---------------------------------------------------------------------------
class EnergySession:
    def __init__(self, cuda_index: int = 0, idle_seconds: Optional[float] = None):
        self.gpu = _NvmlGpu(cuda_index)
        self.rapl = _Rapl()
        if not self.rapl.ok:
            warnings.warn(f"[energy] {self.rapl.reason}; CPU energy will be NaN (CodeCarbon still runs).")
        self.idle_gpu_W = _nan()
        self.idle_cpu_W = _nan()
        self.idle_seconds = config.ENERGY["idle_seconds"] if idle_seconds is None else idle_seconds
        self.idle_log: List[Dict[str, float]] = []
        self._idle_t: Optional[float] = None
        if self.idle_seconds > 0:
            self.measure_idle(self.idle_seconds)

    def measure_idle(self, seconds: float):
        """GPU must be idle (nothing else running in this process or on this GPU)."""
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.synchronize()
        except Exception:  # noqa: BLE001
            pass
        print(f"[energy] measuring idle power for {seconds:.0f} s ...", flush=True)
        w = EnergyWindow("idle", codecarbon=False, session=self, idle_subtract=False)
        with w:
            time.sleep(seconds)
        r = w.result
        self.idle_gpu_W = r["gpu_energy_J_raw"] / r["wall_s"] if r["wall_s"] > 0 else _nan()
        self.idle_cpu_W = r["cpu_energy_J_raw"] / r["wall_s"] if r["wall_s"] > 0 else _nan()
        self.idle_telemetry = {k: v for k, v in r.items() if k.startswith("telem_")}
        self.idle_log.append({"t_epoch": time.time(), "idle_gpu_W": self.idle_gpu_W, "idle_cpu_W": self.idle_cpu_W,
                              "idle_seconds": seconds, "temp_C": self.idle_telemetry.get("telem_temp_C_mean", _nan())})
        self._idle_t = time.perf_counter()
        print(f"[energy] idle GPU {self.idle_gpu_W:.1f} W, idle CPU {self.idle_cpu_W:.1f} W", flush=True)

    def maybe_refresh_idle(self, every_min: float, seconds: Optional[float] = None) -> bool:
        """Re-measure idle power if the last measurement is older than `every_min` minutes."""
        if self._idle_t is None or (time.perf_counter() - self._idle_t) / 60.0 < every_min:
            return False
        self.measure_idle(seconds or self.idle_seconds or 30)
        return True

    @property
    def idle_temp_C(self) -> float:
        return self.idle_log[0]["temp_C"] if self.idle_log else _nan()

    def gpu_temp_C(self) -> float:
        if not self.gpu.ok:
            return _nan()
        try:
            return float(self.gpu.nv.nvmlDeviceGetTemperature(self.gpu.handle, self.gpu.nv.NVML_TEMPERATURE_GPU))
        except Exception:  # noqa: BLE001
            return _nan()

    def cooldown(self, delta_C: float, cap_s: float) -> Dict[str, float]:
        """Wait until GPU temperature <= session-start idle temperature + delta_C (cap cap_s). Replaces fixed
        cooldown sleeps; returns the wait and temperatures (NaN target -> no wait)."""
        target, t0 = self.idle_temp_C + delta_C, time.perf_counter()
        temp = self.gpu_temp_C()
        while not math.isnan(target) and not math.isnan(temp) and temp > target and time.perf_counter() - t0 < cap_s:
            time.sleep(1.0)
            temp = self.gpu_temp_C()
        return {"cooldown_s": time.perf_counter() - t0, "cooldown_target_C": target, "temp_C_at_start": temp}

    def info(self) -> Dict[str, object]:
        d = dict(self.gpu.info())
        d.update({"idle_gpu_W": self.idle_gpu_W, "idle_cpu_W": self.idle_cpu_W, "idle_seconds": self.idle_seconds,
                  "cpu_energy_method": "rapl:" + ",".join(x["name"] for x in self.rapl.domains) if self.rapl.ok
                  else "unavailable"})
        return d


def _cuda_sync():
    try:
        import torch
        if torch.cuda.is_available() and torch.cuda.is_initialized():
            torch.cuda.synchronize()
    except Exception:  # noqa: BLE001
        pass


def init_session(cuda_index: int = 0, idle_seconds: Optional[float] = None, dry_run: bool = False) -> EnergySession:
    """Create the process-wide session (measures idle power). Call once, before any window."""
    global _SESSION
    if dry_run and idle_seconds is None:
        idle_seconds = config.DRY_RUN_IDLE_SECONDS
    _SESSION = EnergySession(cuda_index, idle_seconds)
    return _SESSION


def get_session() -> EnergySession:
    global _SESSION
    if _SESSION is None:
        warnings.warn("[energy] init_session() was not called; initializing now (idle power measured here)")
        _SESSION = EnergySession()
    return _SESSION


class EnergyWindow:
    """Context manager measuring one non-nested window. `.result` is filled on exit."""

    def __init__(self, name: str, codecarbon: bool = True, session: Optional["EnergySession"] = None,
                 idle_subtract: bool = True):
        self.name, self.codecarbon = name, codecarbon
        self._explicit_session, self.idle_subtract = session, idle_subtract
        self.result: Dict[str, object] = {}

    def __enter__(self):
        global _ACTIVE_WINDOW
        assert _ACTIVE_WINDOW is None, (
            f"EnergyWindow({self.name!r}) opened while {_ACTIVE_WINDOW!r} is active: windows must never be nested")
        _ACTIVE_WINDOW = self.name
        self._sess = self._explicit_session or get_session()
        self._cc = _CodeCarbon(self.name) if self.codecarbon else None
        self._integrate = self._sess.gpu.ok and not self._sess.gpu.supports_total_energy
        self._sampler = _Sampler(self._sess.gpu, self._sess.rapl, self._integrate)
        _cuda_sync()
        self._sess.rapl.reset()
        self._e0 = self._sess.gpu.energy_mJ() if (self._sess.gpu.ok and self._sess.gpu.supports_total_energy) else None
        self._sampler.start()
        self._t0 = time.perf_counter()
        return self

    def __exit__(self, exc_type, exc, tb):
        global _ACTIVE_WINDOW
        try:
            _cuda_sync()
            t1 = time.perf_counter()
            e1 = self._sess.gpu.energy_mJ() if self._e0 is not None else None
            self._sampler.stop_evt.set()
            self._sampler.join()
            self._sess.rapl.poll()
            wall = t1 - self._t0
            s = self._sess
            if self._e0 is not None:
                gpu_raw, method = (e1 - self._e0) / 1000.0, "nvml_total_energy"
            elif self._integrate:
                gpu_raw, method = self._sampler.energy_J, f"nvml_power_integration@{config.ENERGY['power_sample_hz']}Hz"
            else:
                gpu_raw, method = _nan(), "unavailable"
            cpu_raw = s.rapl.total_uJ / 1e6 if s.rapl.ok else _nan()
            gi = s.idle_gpu_W if self.idle_subtract else 0.0
            ci = s.idle_cpu_W if self.idle_subtract else 0.0
            r = {"window": self.name, "wall_s": wall,
                 "gpu_energy_J_raw": gpu_raw, "gpu_energy_J": gpu_raw - gi * wall,
                 "gpu_energy_method": method, "gpu_idle_W": s.idle_gpu_W,
                 "gpu_mean_power_W": gpu_raw / wall if wall > 0 else _nan(),
                 "cpu_energy_J_raw": cpu_raw, "cpu_energy_J": cpu_raw - ci * wall,
                 "cpu_idle_W": s.idle_cpu_W, "cpu_energy_method": "rapl" if s.rapl.ok else "unavailable"}
            r["energy_J"] = r["gpu_energy_J"]
            r["energy_J_raw"] = r["gpu_energy_J_raw"]
            r.update(_summarize_telemetry(self._sampler.samples))
            r.update(self._cc.stop() if self._cc is not None else {"cc_status": "not_requested"})
            r["completed"] = exc_type is None
            if r.get("throttled"):
                warnings.warn(f"[energy] window {self.name!r} was throttled ({r.get('throttle_reasons_or')})")
            self.result = r
        finally:
            _ACTIVE_WINDOW = None
        return False


class _NoRapl:
    ok = False

    def poll(self):
        pass


def _t975(df: int) -> float:
    try:
        from scipy import stats as _st
        return float(_st.t.ppf(0.975, df))
    except Exception:  # noqa: BLE001
        return 1.96 + 2.4 / max(df, 1)


def sliced_energy(step, images_per_step: int, *, domain: str = "gpu", min_s: float, step_s: float, max_s: float,
                  slice_s: float = 1.0, ci_rel: float = 0.02, fixed_s: Optional[float] = None,
                  codecarbon: bool = False, name: str = "sliced") -> Dict[str, object]:
    """Adaptive energy window. `step()` enqueues `images_per_step` images of work; it is called
    continuously, and at every `slice_s` boundary the device is synchronized and the energy counter read
    (NVML total-energy counter; power integration if unsupported; RAPL for domain='cpu').
    Stopping: run `min_s`, then extend in `step_s` steps until the 95% CI half-width of the per-slice
    idle-subtracted energy per image is <= ci_rel * mean, capped at `max_s`. `fixed_s` instead runs
    exactly that long (the full reference protocol). The pooled estimate is total energy / total images.
    Raw energy, wall time and the idle power used are returned so the analysis can re-subtract with the
    nearest idle measurement."""
    global _ACTIVE_WINDOW
    assert _ACTIVE_WINDOW is None, f"sliced_energy({name!r}) opened while {_ACTIVE_WINDOW!r} is active"
    _ACTIVE_WINDOW = name
    s = get_session()
    counter = s.gpu.ok and s.gpu.supports_total_energy
    integrate = s.gpu.ok and not counter
    sampler = _Sampler(s.gpu, _NoRapl(), integrate)
    cc = _CodeCarbon(name) if codecarbon else None
    idle = s.idle_cpu_W if domain == "cpu" else s.idle_gpu_W

    def read():
        if domain == "cpu":
            s.rapl.poll()
            return s.rapl.total_uJ / 1e6 if s.rapl.ok else _nan()
        if counter:
            return s.gpu.energy_mJ() / 1000.0
        return sampler.energy_J if integrate else _nan()

    slices, reason, ci = [], "", _nan()
    try:
        _cuda_sync()
        s.rapl.reset()
        sampler.start()
        t_start = t_prev = time.perf_counter()
        e_prev, target = read(), (fixed_s or min_s)
        while True:
            n = 0
            while time.perf_counter() - t_prev < slice_s:
                step()
                n += 1
            _cuda_sync()
            t, e = time.perf_counter(), read()
            slices.append((t - t_prev, e - e_prev, n * images_per_step))
            t_prev, e_prev = t, e
            el = t - t_start
            if el < target:
                continue
            per = [(de - (idle if not math.isnan(idle) else 0.0) * dt) / im for dt, de, im in slices]
            per = [v for v in per if not math.isnan(v)]
            if len(per) >= 2:
                mean = sum(per) / len(per)
                sd = math.sqrt(sum((v - mean) ** 2 for v in per) / (len(per) - 1))
                ci = _t975(len(per) - 1) * sd / math.sqrt(len(per)) / abs(mean) if mean else _nan()
            if fixed_s:
                reason = "fixed"
                break
            if math.isnan(ci):
                reason = "no_energy_counter"
                break
            if ci <= ci_rel:
                reason = "converged"
                break
            if el >= max_s:
                reason = "cap"
                break
            target = min(target + step_s, max_s)
    finally:
        sampler.stop_evt.set()
        sampler.join()
        cc_res = cc.stop() if cc is not None else {"cc_status": "not_requested"}
        _ACTIVE_WINDOW = None
    s.rapl.poll()
    wall = sum(x[0] for x in slices)
    raw = sum(x[1] for x in slices)
    imgs = sum(x[2] for x in slices)
    r = {"window_s": wall, "n_slices": len(slices), "images": imgs, "throughput_img_s": imgs / wall if wall else _nan(),
         "energy_domain": domain, "energy_J_raw": raw, "idle_W_used": idle,
         "energy_J": raw - (idle if not math.isnan(idle) else _nan()) * wall,
         "energy_ci_halfwidth_rel": ci, "energy_stop_reason": reason, "t_mid_epoch": time.time() - wall / 2,
         "energy_method": ("rapl" if s.rapl.ok else "unavailable") if domain == "cpu" else
         ("nvml_total_energy" if counter else (f"nvml_power_integration@{config.ENERGY['power_sample_hz']}Hz"
                                                if integrate else "unavailable")),
         "cpu_energy_J_raw_side": s.rapl.total_uJ / 1e6 if (s.rapl.ok and domain != "cpu") else _nan()}
    r["energy_per_image_J_raw"] = raw / imgs if imgs else _nan()
    r["energy_per_image_J"] = r["energy_J"] / imgs if imgs else _nan()
    r.update(_summarize_telemetry(sampler.samples))
    r.update(cc_res)
    return r


def active_window() -> Optional[str]:
    return _ACTIVE_WINDOW


# ---------------------------------------------------------------------------
# Summing sequential windows
# ---------------------------------------------------------------------------
_SUM_KEYS = ["energy_J", "energy_J_raw", "gpu_energy_J", "gpu_energy_J_raw", "cpu_energy_J", "cpu_energy_J_raw",
             "wall_s", "cc_energy_kWh", "cc_emissions_kg"]


class CompressionLedger:
    """Sum of sequential EnergyWindows that together make up one compression step/chain.

        ledger = CompressionLedger("prune0.5")
        for stage in stages:
            with ledger.step(f"prune_{stage}"):
                ...importance + prune + local calibration...
            evaluate(...)   # outside any window
    """

    def __init__(self, name: str):
        self.name = name
        self.steps: List[Dict[str, object]] = []

    @contextmanager
    def step(self, step_name: str, codecarbon: bool = True, domain: str = "gpu"):
        """domain='gpu' (default): energy_J = idle-subtracted GPU energy.
        domain='cpu' for CPU-only steps (e.g. CPU PTQ): energy_J = idle-subtracted RAPL energy."""
        w = EnergyWindow(f"{self.name}:{step_name}", codecarbon=codecarbon)
        with w:
            yield w
        r = dict(w.result)
        r["energy_domain"] = domain
        if domain == "cpu":
            r["energy_J"], r["energy_J_raw"] = r["cpu_energy_J"], r["cpu_energy_J_raw"]
        self.steps.append(r)

    def add(self, other: "CompressionLedger"):
        """Chain composition: compression energy of a chain is the sum of its steps."""
        self.steps.extend(other.steps)

    def totals(self) -> Dict[str, float]:
        # NaN propagates: a chain with any unmeasured window has unknown (not zero) energy.
        out = {k: 0.0 for k in _SUM_KEYS}
        for s in self.steps:
            for k in _SUM_KEYS:
                v = s.get(k, _nan())
                out[k] += float(v) if isinstance(v, (int, float)) else _nan()
        nan_cc = any(s.get("cc_status") not in ("ok",) for s in self.steps)
        out["n_windows"] = len(self.steps)
        out["any_throttled"] = any(bool(s.get("throttled")) for s in self.steps)
        out["gpu_energy_method"] = ",".join(sorted({str(s.get("gpu_energy_method")) for s in self.steps}))
        out["cc_status"] = "ok" if not nan_cc else "partial_or_error"
        return out

    def summary(self, prefix: str = "compression_") -> Dict[str, object]:
        t = self.totals()
        return {f"{prefix}energy_J": t["energy_J"], f"{prefix}energy_J_raw": t["energy_J_raw"],
                f"{prefix}cpu_energy_J": t["cpu_energy_J"], f"{prefix}wall_s": t["wall_s"],
                f"{prefix}cc_energy_kWh": t["cc_energy_kWh"], f"{prefix}cc_emissions_kg": t["cc_emissions_kg"],
                f"{prefix}n_windows": t["n_windows"], f"{prefix}any_throttled": t["any_throttled"],
                f"{prefix}gpu_energy_method": t["gpu_energy_method"], f"{prefix}cc_status": t["cc_status"]}
