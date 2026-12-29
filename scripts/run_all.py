#!/usr/bin/env python3
"""Rebuild everything in order: database, checks, analysis, metadata, page data, README and paper."""
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).parent
for s in ("build_database.py", "validate.py", "analyse.py", "robustness.py", "analyse_joints.py", "build_metadata.py", "build_site.py", "build_texts.py"):
    print(f"--- {s}", flush=True)
    subprocess.run([sys.executable, str(HERE / s)], check=True)
