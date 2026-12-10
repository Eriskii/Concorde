#!/usr/bin/env python3
"""The M3 programs (std: `println!` through `lang_start`, phase-1 panics exit 101): `run_m1.py --set m3`."""
import os, sys

here = os.path.dirname(os.path.abspath(__file__))
os.execvp(sys.executable, [sys.executable, os.path.join(here, "run_m1.py"), "--set", "m3"] + sys.argv[1:])
