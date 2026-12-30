"""Run the whole experiment: python run.py [--test]. Finished work is skipped, so to resume or retry just start it again."""
import functools
import json
import math
import random
import sys
import time
import traceback

import numpy as np
import pandas as pd
import torch

from config import (ARCHS, BENCH_SECONDS, DATASETS, EPOCHS, FT_EPOCHS, KD, PRECISIONS, RATIOS, REPEATS, ROOT, SEED, SINGLES,
                    VIDEO_FPS)
from data import DEV, MEAN, STD, batches, download
from engine import Engine, build as build_engine, memory
from models import Slim, build, prune, restore
from train import auc_acc, bootstrap, fit, measure, predict

failed = []


def plan():
    """name, architecture, width kept, model it starts from (None = ImageNet, or random if slim), teacher, epochs"""
    for a in ARCHS:
        yield a, a, 1, None, None, EPOCHS
        yield f"{a}-ft", a, 1, a, None, FT_EPOCHS  # control: the extra training of pruning, without pruning
        for r in RATIOS:
            yield f"{a}-prune{r}", a, 1 - r, a, None, FT_EPOCHS
            if a == "resnet50":
                yield f"{a}-prune{r}-kd", a, 1 - r, a, a, EPOCHS
                yield f"{a}-slim{r}-kd", a, 1 - r, None, a, EPOCHS
    for teacher, student in KD:
        yield f"{student}-kd-{teacher}", student, 1, None, teacher, EPOCHS


def attempt(label, fn, *args):
    """A failure is printed and remembered; the rest goes on."""
    t = time.time()
    print(f"{time.strftime('%d %b %H:%M')}  {label}", flush=True)
    try:
        fn(*args)
        print(f"    done in {(time.time() - t) / 60:.1f} min", flush=True)
    except Exception:
        traceback.print_exc()
        failed.append(label)
    torch.cuda.empty_cache()


def load(ds, name):
    return restore(name.split("-")[0], torch.load(ROOT / "models" / ds / name / "model.pt"))


def train(ds, name, arch, keep, start, teacher, epochs):
    d = ROOT / "models" / ds / name
    d.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(SEED)
    pruned = d / "pruned.pt"  # kept until the model is finished, so that a restart continues with the same channels
    if keep < 1 and start and not pruned.exists():
        nets = [load(ds, start)]
        _, joules = measure(lambda: nets.append(prune(arch, nets[0], ds, keep)))
        torch.save({"net": nets[1].state_dict(), "joules": joules}, d / "tmp.pt")
        (d / "tmp.pt").rename(pruned)
    steps = [torch.load(pruned)] if pruned.exists() else []
    if steps:
        net = restore(arch, steps[0].pop("net"))
    elif start:
        net = load(ds, start)
    else:
        net = build(arch, DATASETS[ds]) if keep == 1 else Slim([int(n * keep) for n in (64, 128, 256, 512)], DATASETS[ds])
    best, log = fit(net, ds, epochs, d / "checkpoint.pt", load(ds, teacher) if teacher else None)
    torch.save(best, d / "model.pt")
    (d / "log.json").write_text(json.dumps(steps + log))  # written last: marks the model as finished
    (d / "checkpoint.pt").unlink()
    pruned.unlink(missing_ok=True)


def convert(ds, name, precision):
    """Build the engine and evaluate it on the full test set."""
    d = ROOT / "models" / ds / name
    net = load(ds, name)
    (d / f"{precision}.engine").write_bytes(build_engine(net, ds, precision))
    engine, (x, _) = Engine(d / f"{precision}.engine"), next(batches(ds, "test", 128))
    with torch.inference_mode():
        want = net(x)
        error = ((torch.cat([engine(v) for v in x.split(1)]) - want).norm() / want.norm()).item()
    print(f"    difference from PyTorch: {error:.2%}")
    assert error < {"fp32": 0.001, "fp16": 0.05, "int8": math.inf}[precision], "the engine does not match PyTorch"
    z, y = predict(engine, ds, "test", 1)
    np.savez(d / "tmp.npz", score=auc_acc(z, y), boot=bootstrap(z, y))
    (d / "tmp.npz").rename(d / f"{precision}.npz")  # written last: marks the engine as finished


def bench(ds, name, precision, repeat, csv):
    """One image at a time, from the image in main memory to the answer: back to back, as live video, and with pauses."""
    net = Engine(ROOT / "models" / ds / name / f"{precision}.engine")
    image = torch.randint(0, 256, (1, 3, 224, 224), dtype=torch.uint8)

    def answer(due):
        """Milliseconds from the moment the image was due."""
        net((image.to(DEV).float() / 255 - MEAN) / STD).cpu()
        return 1000 * (time.perf_counter() - due)

    def back_to_back(seconds):
        n, end = 0, time.perf_counter() + seconds
        while time.perf_counter() < end:
            answer(0)
            n += 1
        return n

    def video():
        start = time.perf_counter() + 0.1
        for i in range(VIDEO_FPS * BENCH_SECONDS):
            time.sleep(max(0, start + i / VIDEO_FPS - time.perf_counter()))
            frames.append(answer(start + i / VIDEO_FPS))
    back_to_back(1)  # warm up
    n, frames, singles = [], [], []
    seconds, joules = measure(lambda: n.append(back_to_back(BENCH_SECONDS / 2)))
    video_seconds, video_joules = measure(video)
    for _ in range(SINGLES):
        time.sleep(1)
        singles.append(answer(time.perf_counter()))
    row = {"dataset": ds, "model": name, "precision": precision, "repeat": repeat, "single_ms": np.median(singles),
           "single_max_ms": max(singles), "video_ms": np.median(frames), "video_p99_ms": np.percentile(frames, 99),
           "video_late": np.mean(np.array(frames) > 1000 / VIDEO_FPS),  # share of frames not ready when the next one arrives
           "video_W": video_joules / video_seconds + measure.idle,  # total power of the GPU, idle power included
           "max_fps": n[0] / seconds, "J_img": joules / n[0]}
    pd.DataFrame([row]).to_csv(csv, mode="a", header=not csv.exists(), index=False)


def add_memory(ds, name, precision, csv):
    row = [ds, name, precision, *memory(ROOT / "models" / ds / name / f"{precision}.engine")]
    pd.DataFrame([row], columns=["dataset", "model", "precision", "gpu_MB_loaded", "gpu_MB"]).to_csv(
        csv, mode="a", header=not csv.exists(), index=False)


@functools.cache
def parameters(ds, name):
    return sum(v.numel() for v in load(ds, name).parameters()) / 1e6


def report(csv, mem):
    """results.csv: every model and precision against its own fp32 baseline (the unpruned model or the teacher)."""
    b = pd.read_csv(csv).groupby(["dataset", "model", "precision"]).median().drop(columns="repeat")
    b = b.join(pd.read_csv(mem).set_index(["dataset", "model", "precision"]))
    rows = []
    for ds in DATASETS:
        for name, arch, keep, start, teacher, _ in plan():
            for p in PRECISIONS:
                base, d = teacher or start or name, ROOT / "models" / ds / name
                if (ds, name, p) not in b.index or (ds, base, "fp32") not in b.index:
                    continue
                new, old = np.load(d / f"{p}.npz"), np.load(d.parent / base / "fp32.npz")
                speed, ref = b.loc[(ds, name, p)], b.loc[(ds, base, "fp32")]
                joules = sum(e["joules"] for e in json.loads((d / "log.json").read_text()))
                rows.append({"dataset": ds, "model": name, "precision": p, "auc": new["score"][0], "accuracy": new["score"][1],
                             **dict(zip(["auc_low", "auc_high"], np.percentile(new["boot"], [2.5, 97.5]))),
                             "auc_change": new["score"][0] - old["score"][0],
                             **dict(zip(["change_low", "change_high"], np.percentile(new["boot"] - old["boot"], [2.5, 97.5]))),
                             "params_M": parameters(ds, name), "engine_MB": (d / f"{p}.engine").stat().st_size / 1e6, **speed,
                             "speedup": speed["max_fps"] / ref["max_fps"], "energy_ratio": speed["J_img"] / ref["J_img"],
                             "training_kJ": joules / 1000,
                             # images after which the energy spent on compressing is paid back
                             "break_even_images": joules / (ref["J_img"] - speed["J_img"]) if name != base and speed["J_img"] < ref["J_img"] else None})
    pd.DataFrame(rows).to_csv(ROOT / "results.csv", index=False)


def main():
    csv, mem, out = ROOT / "bench.csv", ROOT / "memory.csv", ROOT / "models"
    ROOT.mkdir(parents=True, exist_ok=True)
    for ds in DATASETS:
        attempt(f"data {ds}", download, ds)
    jobs = [(ds, *p) for ds in DATASETS for p in plan()]
    for i, j in enumerate(jobs, 1):
        if not (out / j[0] / j[1] / "log.json").exists():
            attempt(f"train {i}/{len(jobs)}: {j[0]} {j[1]}", train, *j)
    todo = [(j[0], j[1], p) for j in jobs for p in PRECISIONS if (out / j[0] / j[1] / "log.json").exists()]
    for i, (ds, name, p) in enumerate(todo, 1):
        if not (out / ds / name / f"{p}.npz").exists():
            attempt(f"convert {i}/{len(todo)}: {ds} {name} {p}", convert, ds, name, p)
    done = set(map(tuple, pd.read_csv(csv)[["dataset", "model", "precision", "repeat"]].values)) if csv.exists() else set()
    todo = [(*t, r) for r in range(REPEATS) for t in todo if (out / t[0] / t[1] / f"{t[2]}.npz").exists()]
    random.Random(SEED).shuffle(todo)
    for i, t in enumerate(todo, 1):
        if t not in done:
            attempt(f"benchmark {i}/{len(todo)}: {' '.join(map(str, t))}", bench, *t, csv)
    done = set(map(tuple, pd.read_csv(mem)[["dataset", "model", "precision"]].values)) if mem.exists() else set()
    for t in sorted({t[:3] for t in todo} - done):
        attempt(f"memory: {' '.join(t)}", add_memory, *t, mem)
    attempt("report", report, csv, mem)
    print(f"\nFAILED ({len(failed)}): {failed}\nStart again to retry them." if failed else f"\nALL DONE: {ROOT / 'results.csv'}")
    sys.exit(bool(failed))


if __name__ == "__main__":
    main()
