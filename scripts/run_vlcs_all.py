#!/usr/bin/env python
from __future__ import annotations

import runpy
import sys
from pathlib import Path


if "--dataset" not in sys.argv:
    sys.argv.extend(["--dataset", "VLCS"])

runpy.run_path(str(Path(__file__).with_name("run_dataset_all.py")), run_name="__main__")
