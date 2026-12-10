# Throwaway probe for the Windows / Python 3.11 illegal-instruction crash. Not part of the library.
"""Run each case in its own process and print one RESULT line per case."""

from __future__ import annotations

import argparse
import os
import platform
import subprocess
import sys
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--suffix", default="")
parser.add_argument("--only", default="")
args = parser.parse_args()

python = sys.executable
case = str(Path(__file__).with_name("bf16_case.py"))
CASES: list[tuple[str, list[str], dict[str, str]]] = [
    ("info", [python, case, "--info"], {}),
    ("test_alone", [python, "-m", "newton_neural.tests", "-v", "-k", "test_autocast_keeps_full_precision"], {}),
    ("torch_bf16", [python, case], {}),
    ("torch_bf16_veh", [python, case, "--veh"], {}),
    ("torch_bf16_verbose", [python, case], {"ONEDNN_VERBOSE": "2", "DNNL_VERBOSE": "2"}),
    (
        "torch_bf16_max_isa_avx512_core_bf16",
        [python, case],
        {"ONEDNN_MAX_CPU_ISA": "AVX512_CORE_BF16", "DNNL_MAX_CPU_ISA": "AVX512_CORE_BF16", "ONEDNN_VERBOSE": "1"},
    ),
    (
        "torch_bf16_max_isa_avx2",
        [python, case],
        {"ONEDNN_MAX_CPU_ISA": "AVX2", "DNNL_MAX_CPU_ISA": "AVX2", "ONEDNN_VERBOSE": "1"},
    ),
    ("torch_bf16_no_mkldnn", [python, case, "--no-mkldnn"], {}),
    ("torch_bf16_one_thread", [python, case, "--threads", "1"], {}),
    ("torch_bf16_no_numpy", [python, case, "--block-numpy"], {}),
    ("torch_bf16_numpy_first", [python, case, "--numpy-first"], {}),
]
only = {name for name in args.only.split(",") if name}
for name, command, extra in CASES:
    if only and name not in only:
        continue
    label = f"{name}{'_' + args.suffix if args.suffix else ''}"
    print(f"\n===== CASE {label}: {' '.join(command[1:])} {extra}", flush=True)
    environment = {**os.environ, "PYTHONFAULTHANDLER": "1", "PYTHONUNBUFFERED": "1", **extra}
    try:
        done = subprocess.run(
            command, env=environment, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=600, check=False
        )
        code = f"0x{done.returncode & 0xFFFFFFFF:08X}"
        text = done.stdout.decode("utf-8", "replace")
    except subprocess.TimeoutExpired as error:
        code = "TIMEOUT"
        text = (error.stdout or b"").decode("utf-8", "replace")
    lines = text.splitlines()
    limit = 400 if name == "info" else 120
    if len(lines) > limit:
        print(f"... {len(lines) - limit} lines cut ...")
    print("\n".join(lines[-limit:]))
    version = f"{sys.version_info.major}.{sys.version_info.minor}"
    print(f'RESULT python={version} cpu="{platform.processor()}" case={label} exit={code}', flush=True)
