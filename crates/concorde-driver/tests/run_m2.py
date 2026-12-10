#!/usr/bin/env python3
"""The M2 programs (`no_std`, real `core::panicking`, `core::fmt` into a fixed buffer): `run_m1.py --set m2`."""
import os, sys

here = os.path.dirname(os.path.abspath(__file__))
os.execvp(sys.executable, [sys.executable, os.path.join(here, "run_m1.py"), "--set", "m2"] + sys.argv[1:])
