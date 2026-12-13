#!/usr/bin/env python3
"""The M9 backtrace programs (std; `RUST_BACKTRACE=1`, stderr compared without file:line lines): `run_m1.py --set m9`."""
import os, sys

here = os.path.dirname(os.path.abspath(__file__))
os.execvp(sys.executable, [sys.executable, os.path.join(here, "run_m1.py"), "--set", "m9"] + sys.argv[1:])
