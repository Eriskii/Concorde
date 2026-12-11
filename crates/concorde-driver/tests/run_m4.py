#!/usr/bin/env python3
"""The M4 regression programs (std; one per root cause fixed from the tests/ui sweep): `run_m1.py --set m4`."""
import os, sys

here = os.path.dirname(os.path.abspath(__file__))
os.execvp(sys.executable, [sys.executable, os.path.join(here, "run_m1.py"), "--set", "m4"] + sys.argv[1:])
