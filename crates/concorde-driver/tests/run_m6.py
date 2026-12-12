#!/usr/bin/env python3
"""The M6 unwinding programs (std; stdout, stderr and exit status against rustc): `run_m1.py --set m6`."""
import os, sys

here = os.path.dirname(os.path.abspath(__file__))
os.execvp(sys.executable, [sys.executable, os.path.join(here, "run_m1.py"), "--set", "m6"] + sys.argv[1:])
