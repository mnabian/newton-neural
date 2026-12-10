# Throwaway probe for the Windows / Python 3.11 illegal-instruction crash. Not part of the library.
"""Run the unit tests as ``python -m newton_neural.tests`` does, optionally with the fault handler of the probe."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import newton_neural.tests

if "--veh" in sys.argv:
    sys.argv.remove("--veh")
    from veh import install_veh

    install_veh()
tests = Path(newton_neural.tests.__file__).parent
top = tests.parent.parent
unittest.main(module=None, argv=[sys.argv[0], "discover", "-s", str(tests), "-t", str(top), *sys.argv[1:]])
