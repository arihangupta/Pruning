"""Energy arithmetic with a MOCKED NVML counter. Shows the arithmetic is right, NOT that NVML works on a real GPU."""
import time

import pytest

from shared import energy


class FakeGpu:
    ok, supports_total_energy, name, driver, reason = True, True, "FAKE", "0", ""

    def __init__(self):
        self.watts, self.t, self.e = 50.0, time.perf_counter(), 0.0

    def energy_mJ(self):
        now = time.perf_counter()
        self.e += self.watts * (now - self.t) * 1000
        self.t = now
        return self.e

    def power_W(self):
        return self.watts

    def telemetry(self):
        return dict(sm_clock_MHz=1700.0, mem_clock_MHz=6000.0, temp_C=60.0, power_limit_W=300.0, power_W=self.watts, gpu_util_pct=95.0, mem_bw_util_pct=40.0,
                    throttle_reasons=0, throttled=0.0)

    def info(self):
        return {"gpu_name": self.name}


@pytest.fixture
def session(monkeypatch):
    s = energy.init_session(idle_seconds=0)
    s.gpu, s.idle_gpu_W = FakeGpu(), 50.0
    return s


def test_idle_power_is_subtracted(session):
    session.gpu.energy_mJ()
    session.gpu.watts = 250.0
    r = energy.sliced_energy(lambda: time.sleep(0.005), 10, min_s=0.6, step_s=0.2, max_s=1.2, slice_s=0.1, ci_rel=0.05)
    per_s = r["throughput_img_s"]
    assert r["energy_per_image_J_raw"] * per_s == pytest.approx(250, rel=0.03)
    assert r["energy_per_image_J"] * per_s == pytest.approx(200, rel=0.03)
    assert r["energy_stop_reason"] in ("converged", "cap")


def test_windows_cannot_be_nested(session):
    with pytest.raises(AssertionError, match="nested|active"):
        with energy.EnergyWindow("a", codecarbon=False):
            with energy.EnergyWindow("b", codecarbon=False):
                pass
    energy._ACTIVE_WINDOW = None
