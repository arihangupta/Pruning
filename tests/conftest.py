import os
import sys
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
for p in (SCRIPTS, SCRIPTS / "cnn_pipeline", SCRIPTS / "ViT_pipeline"):
    sys.path.insert(0, str(p))
os.environ.setdefault("MEDCOMP_SYNTHETIC", "1")
for k in ("MEDCOMP_TINY", "MEDCOMP_ROOT", "MEDCOMP_MODELS", "MEDCOMP_RESULTS", "MEDCOMP_SEEDS"):
    os.environ.pop(k, None)
