"""Which code and which settings does each stage really use?

A stage's fingerprint covers only the functions it can reach from its scripts (followed through the shared
modules by name) and the config values those functions read. Comments, docstrings and formatting do not
count. So a fix in the benchmark, in the TensorRT loader or in a figure never marks training or pruning
as outdated, while a change to the KD loss marks exactly the KD-using stages.

CUT lists functions a stage can reach by name but whose behaviour cannot change that stage's result (e.g. a
training script evaluates its finished model through backends.load, which can also load TensorRT engines).
"""
from __future__ import annotations

import ast
import hashlib
import json
from functools import lru_cache
from pathlib import Path
from typing import Dict, Set, Tuple

from shared import config

SCRIPTS = Path(__file__).resolve().parents[1]

_REPORTING = {"shared.backends:load", "shared.backends:result_row", "shared.backends:evaluate_artifact", "shared.backends:build_variant",
              "shared.backends:available", "shared.backends:describe_available", "shared.quantize:make_variants",
              "shared.precision:torch_report", "shared.artifacts:merge_csv", "shared.artifacts:atomic_csv", "shared.artifacts:git_commit",
              "shared.config:as_dict"}
_LOADERS = {f"shared.backends:{f}" for f in ("load", "_TrtRunner", "_load_trt", "result_row", "evaluate_artifact")} | \
    {"shared.config:as_dict", "shared.artifacts:git_commit", "shared.artifacts:merge_csv"}

# stage -> (entry scripts, functions that do not count, family for per-family settings)
STAGES: Dict[int, Tuple[list, Set[str], str]] = {
    1: (["runner/preflight.py"], set(), ""),
    2: (["runner/gpu_check.py"], set(), ""),
    3: (["data_pipeline/build_datasets.py", "data_pipeline/build_caches.py", "data_pipeline/dataset_stats.py"], set(), ""),
    4: (["cnn_pipeline/CNN_train.py"], _REPORTING, "cnn"),
    5: (["ViT_pipeline/ViT_imgnet_train.py"], _REPORTING, "vit"),
    6: (["cnn_pipeline/CNN_pruning.py"], _REPORTING, "cnn"),
    7: (["ViT_pipeline/ViT_pruning.py"], _REPORTING, "vit"),
    8: (["quantize.py"], _LOADERS, ""),
    9: (["validate_protocol.py", "efficiency_bench.py"], {"efficiency_bench:analyze", "efficiency_bench:plan", "efficiency_bench:planned_table", "efficiency_bench:prepare",
                                                          "shared.backends:build_variant", "shared.config:as_dict"}, ""),
    10: (["efficiency_bench.py"], {"shared.backends:build_variant", "efficiency_bench:prepare", "efficiency_bench:plan", "shared.config:as_dict"}, ""),
    11: (["isolation_experiment.py"], {"shared.backends:build_variant", "efficiency_bench:prepare", "efficiency_bench:plan", "shared.config:as_dict"}, ""),
    12: (["bootstrap_eval.py"], {"shared.backends:build_variant", "shared.config:as_dict"}, ""),
    13: (["quantization_sweep.py"], {"shared.backends:build_variant", "shared.config:as_dict"}, ""),
    14: (["parity_analysis.py"], {"shared.config:as_dict"}, ""),
    15: (["impact_analysis.py"], {"shared.config:as_dict"}, ""),
    16: (["make_figures.py", "make_paper_tables.py"], {"shared.config:as_dict"}, ""),
}
FAMILY_KEYED = {"TRAIN", "KD_STUDENT_INIT", "EXTRA_FT", "WIDTH_MULTIPLE", "KD_LEGACY"}
# These define WHICH jobs exist or where files go, not what one job does.
IGNORED_CONFIG = {"DATASETS", "TRAIN_SEEDS", "PRUNE_RATIOS", "VIT_ARCHS", "VIT_KD_PAIRS", "DATASET_SOURCES", "SYNTHETIC_DATA", "SYNTHETIC_SIZES",
                  "TINY_MODELS", "DRY_RUN_BATCHES", "DRY_RUN_EPOCHS", "DRY_RUN_IDLE_SECONDS", "LEGACY_ROOTS", "LEGACY_DATASET_SOURCES"}


class _Module:
    def __init__(self, path: Path):
        self.path = path
        rel = path.relative_to(SCRIPTS).with_suffix("")
        self.name = ".".join(rel.parts)
        self.pkg = rel.parts[:-1]
        tree = ast.parse(path.read_text())
        self.symbols: Dict[str, list] = {"<module>": []}
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.ClassDef, ast.AsyncFunctionDef)):
                self.symbols.setdefault(node.name, []).append(node)
            elif isinstance(node, (ast.Assign, ast.AnnAssign)):
                for t in (node.targets if isinstance(node, ast.Assign) else [node.target]):
                    for n in ast.walk(t):
                        if isinstance(n, ast.Name):
                            self.symbols.setdefault(n.id, []).append(node)
            elif isinstance(node, (ast.Import, ast.ImportFrom)) or (isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant)):
                continue
            elif isinstance(node, ast.If) and "__main__" in ast.dump(node.test):
                self.symbols["<module>"].append(node)
            else:
                self.symbols["<module>"].append(node)
        self.imports = self._imports(tree.body)

    def _imports(self, nodes) -> Dict[str, Tuple[str, str]]:
        """alias -> (local module, symbol or '')"""
        out = {}
        for top in nodes:
            for n in ast.walk(top):
                if isinstance(n, ast.ImportFrom):
                    base = ".".join(self.pkg[:len(self.pkg) - n.level + 1]) if n.level else ""
                    mod = ".".join(x for x in (base, n.module or "") if x)
                    for a in n.names:
                        full = f"{mod}.{a.name}" if mod else a.name
                        if _file(full):
                            out[a.asname or a.name] = (full, "")
                        elif _file(mod):
                            out[a.asname or a.name] = (mod, a.name)
                elif isinstance(n, ast.Import):
                    for a in n.names:
                        if _file(a.name):
                            out[a.asname or a.name] = (a.name, "")
        return out


def _file(mod: str):
    p = SCRIPTS / (mod.replace(".", "/") + ".py")
    return p if mod and p.exists() else None


@lru_cache(maxsize=None)
def _module(name: str) -> _Module:
    return _Module(_file(name))


def _strip(node):
    """Drop docstrings, so that text changes do not count."""
    node = ast.parse(ast.unparse(node)) if hasattr(ast, "unparse") else node
    for n in ast.walk(node):
        b = getattr(n, "body", None)
        if isinstance(n, (ast.FunctionDef, ast.ClassDef, ast.AsyncFunctionDef)) and b and isinstance(b[0], ast.Expr) \
                and isinstance(b[0].value, ast.Constant) and isinstance(b[0].value.value, str):
            n.body = b[1:] or [ast.Pass()]
    return node


@lru_cache(maxsize=None)
def _symbol(mod: str, sym: str) -> Tuple[str, tuple]:
    """(hash of the symbol's code, everything it refers to)."""
    m = _module(mod)
    nodes = m.symbols.get(sym, [])
    refs = set()
    local = m._imports(nodes)
    for node in nodes:
        for n in ast.walk(node):
            if isinstance(n, ast.Name):
                imp = local.get(n.id) or m.imports.get(n.id)
                if imp and imp[1]:
                    refs.add(imp)
                elif not imp and n.id in m.symbols and n.id != sym:
                    refs.add((mod, n.id))
            elif isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name):
                imp = local.get(n.value.id) or m.imports.get(n.value.id)
                if imp and not imp[1]:
                    refs.add((imp[0], n.attr))
    code = "\n".join(ast.dump(_strip(n)) for n in nodes)
    return hashlib.sha1(code.encode()).hexdigest()[:12], tuple(sorted(refs))


def stage_symbols(stage: int) -> Dict[str, str]:
    """{'module:function' or 'config:NAME': hash} for everything the stage's result depends on."""
    entries, cut, family = STAGES[stage]
    todo = []
    for e in entries:
        mod = e[:-3].replace("/", ".")
        todo += [(mod, s) for s in _module(mod).symbols]
    seen, out = set(), {}
    while todo:
        mod, sym = todo.pop()
        if (mod, sym) in seen or f"{mod}:{sym}" in cut:
            continue
        seen.add((mod, sym))
        if sym not in _module(mod).symbols:
            continue
        if mod == "shared.config" and sym.isupper():
            v = getattr(config, sym, None)
            if sym in IGNORED_CONFIG or isinstance(v, Path) or sym.endswith("ROOT") or sym.startswith("LEGACY"):
                continue
            if sym in FAMILY_KEYED and family and isinstance(v, dict):
                v = v.get(family)
            blob = json.dumps(sorted(v) if isinstance(v, set) else v, sort_keys=True, default=str)
            out[f"config:{sym}"] = hashlib.sha1(blob.encode()).hexdigest()[:12]
            continue
        h, refs = _symbol(mod, sym)
        out[f"{mod}:{sym}"] = h
        todo += [r for r in refs if _file(r[0])]
        if mod != "shared.config":
            todo.append((mod, "<module>"))
    return out


def fingerprint(symbols: Dict[str, str], config_part: bool) -> str:
    part = {k: v for k, v in symbols.items() if k.startswith("config:") == config_part}
    return hashlib.sha1(json.dumps(part, sort_keys=True).encode()).hexdigest()[:12]


def diff(old: Dict[str, str], new: Dict[str, str]) -> list:
    return sorted(k for k in set(old) | set(new) if old.get(k) != new.get(k))


def reset_cache():
    _module.cache_clear()
    _symbol.cache_clear()
