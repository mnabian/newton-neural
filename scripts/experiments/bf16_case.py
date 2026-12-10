# Throwaway probe for the Windows / Python 3.11 illegal-instruction crash. Not part of the library.
"""One case of the probe: bfloat16 autocast on the CPU with PyTorch alone, with switches for the variations."""

from __future__ import annotations

import argparse
import ctypes
import os
import platform
import re
import sys

parser = argparse.ArgumentParser()
parser.add_argument("--info", action="store_true", help="print CPU, library and module facts and run no bfloat16 work")
parser.add_argument("--veh", action="store_true", help="report the address and bytes of a faulting instruction")
parser.add_argument("--no-mkldnn", action="store_true")
parser.add_argument("--threads", type=int, default=0)
parser.add_argument("--block-numpy", action="store_true")
parser.add_argument("--numpy-first", action="store_true")
parser.add_argument("--enable-amx", action="store_true")
args = parser.parse_args()


def mark(text: str) -> None:
    os.write(2, f"MARK {text}\n".encode())


from veh import install_veh  # noqa: E402


def modules() -> None:
    import ctypes.wintypes as wt

    k32 = ctypes.WinDLL("kernel32")
    psapi = ctypes.WinDLL("psapi")
    k32.GetCurrentProcess.restype = wt.HANDLE
    psapi.EnumProcessModules.argtypes = [wt.HANDLE, ctypes.POINTER(wt.HMODULE), wt.DWORD, ctypes.POINTER(wt.DWORD)]
    k32.GetModuleFileNameW.argtypes = [wt.HMODULE, wt.LPWSTR, wt.DWORD]
    handles = (wt.HMODULE * 4096)()
    needed = wt.DWORD(0)
    psapi.EnumProcessModules(k32.GetCurrentProcess(), handles, ctypes.sizeof(handles), ctypes.byref(needed))
    name = ctypes.create_unicode_buffer(1024)
    wanted = re.compile(r"omp|mkl|blas|dnnl|tbb|svml|torch|numpy|multiarray|vcomp|msvcp|vcruntime|python3|c10|shm|uv", re.I)
    for index in range(needed.value // ctypes.sizeof(wt.HMODULE)):
        if not handles[index]:
            continue
        k32.GetModuleFileNameW(wt.HMODULE(handles[index]), name, 1024)
        path = name.value
        if wanted.search(os.path.basename(path)):
            try:
                size = os.path.getsize(path)
            except OSError:
                size = -1
            print(f"MODULE {size:>11} {path}")


def xstate() -> None:
    k32 = ctypes.WinDLL("kernel32")
    k32.GetEnabledXStateFeatures.restype = ctypes.c_uint64
    mask = k32.GetEnabledXStateFeatures()
    print(f"INFO enabled_xstate_features=0x{mask:x} amx_tile_config={bool(mask >> 17 & 1)} amx_tile_data={bool(mask >> 18 & 1)}")


def cpuid_facts() -> None:
    """Read CPUID and XCR0 with two machine-code stubs, for the features that the hypervisor and the system expose."""
    import ctypes.wintypes as wt

    k32 = ctypes.WinDLL("kernel32")
    k32.VirtualAlloc.restype = ctypes.c_void_p
    k32.VirtualAlloc.argtypes = [ctypes.c_void_p, ctypes.c_size_t, wt.DWORD, wt.DWORD]
    cpuid_code = bytes.fromhex("5389c889d10fa2418900418958044189480841895 00c5bc3".replace(" ", ""))
    xgetbv_code = bytes.fromhex("31c90f01d048c1e2204809d0c3")
    memory = k32.VirtualAlloc(None, 4096, 0x3000, 0x40)
    ctypes.memmove(memory, cpuid_code, len(cpuid_code))
    ctypes.memmove(memory + 256, xgetbv_code, len(xgetbv_code))
    cpuid = ctypes.CFUNCTYPE(None, ctypes.c_uint32, ctypes.c_uint32, ctypes.POINTER(ctypes.c_uint32 * 4))(memory)
    xgetbv = ctypes.CFUNCTYPE(ctypes.c_uint64)(memory + 256)

    def leaf(number: int, sub: int = 0) -> tuple[int, int, int, int]:
        out = (ctypes.c_uint32 * 4)()
        cpuid(number, sub, ctypes.byref(out))
        return tuple(out)

    a1 = leaf(1)
    a70 = leaf(7, 0)
    a71 = leaf(7, 1)
    ad0 = leaf(0xD, 0)
    xcr0 = xgetbv() if a1[2] >> 27 & 1 else 0
    print(f"INFO cpuid leaf1={[hex(v) for v in a1]} leaf7.0={[hex(v) for v in a70]} leaf7.1={[hex(v) for v in a71]}")
    print(f"INFO cpuid leafD.0={[hex(v) for v in ad0]} xcr0=0x{xcr0:x}")
    flags = {
        "avx2": a70[1] >> 5 & 1,
        "avx512f": a70[1] >> 16 & 1,
        "avx512bw": a70[1] >> 30 & 1,
        "avx512vl": a70[1] >> 31 & 1,
        "avx512_vnni": a70[2] >> 11 & 1,
        "avx512_fp16": a70[3] >> 23 & 1,
        "amx_bf16": a70[3] >> 22 & 1,
        "amx_tile": a70[3] >> 24 & 1,
        "amx_int8": a70[3] >> 25 & 1,
        "avx_vnni": a71[0] >> 4 & 1,
        "avx512_bf16": a71[0] >> 5 & 1,
        "amx_fp16": a71[0] >> 21 & 1,
        "avx_ne_convert": a71[3] >> 5 & 1,
        "avx10": a71[3] >> 19 & 1,
        "xcr0_avx": xcr0 >> 2 & 1,
        "xcr0_avx512": int(xcr0 >> 5 & 7 == 7),
        "xcr0_amx": int(xcr0 >> 17 & 3 == 3),
    }
    print("INFO cpuid_flags " + " ".join(f"{name}={value}" for name, value in flags.items()))


def thread_xstate(label: str) -> None:
    try:
        k32 = ctypes.WinDLL("kernel32")
        k32.GetThreadEnabledXStateFeatures.restype = ctypes.c_uint64
        print(f"INFO thread_enabled_xstate_features {label} 0x{k32.GetThreadEnabledXStateFeatures():x}", flush=True)
    except Exception as error:  # noqa: BLE001
        print(f"INFO thread_enabled_xstate_features {label} error {error!r}", flush=True)


if args.veh:
    install_veh()
if args.enable_amx:
    import ctypes.wintypes as wt

    _k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    _k32.EnableProcessOptionalXStateFeatures.restype = wt.BOOL
    _k32.EnableProcessOptionalXStateFeatures.argtypes = [ctypes.c_uint64]
    _ok = _k32.EnableProcessOptionalXStateFeatures(1 << 18)
    print(f"INFO EnableProcessOptionalXStateFeatures(AMX_TILE_DATA) returned {_ok} last_error={ctypes.get_last_error()}", flush=True)
if args.block_numpy:
    sys.modules["numpy"] = None  # type: ignore[assignment]
if args.numpy_first:
    import numpy as np

    mark("numpy matmul")
    np.random.rand(256, 256).astype(np.float32) @ np.random.rand(256, 256).astype(np.float32)

mark("import torch")
import torch  # noqa: E402

if args.threads:
    torch.set_num_threads(args.threads)

if args.info:
    print("INFO python", sys.version)
    print("INFO processor", platform.processor())
    try:
        import winreg

        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
            print("INFO cpu_name", winreg.QueryValueEx(key, "ProcessorNameString")[0])
    except Exception as error:  # noqa: BLE001
        print("INFO cpu_name error", error)
    try:
        cpuid_facts()
    except Exception as error:  # noqa: BLE001
        print("INFO cpuid error", error)
    try:
        xstate()
    except Exception as error:  # noqa: BLE001
        print("INFO xstate error", error)
    print("INFO torch", torch.__version__, "threads", torch.get_num_threads())
    for feature in (
        "_is_avx2_supported",
        "_is_avx512_supported",
        "_is_avx512_bf16_supported",
        "_is_amx_tile_supported",
        "_is_amx_fp16_supported",
        "_is_vnni_supported",
    ):
        try:
            print(f"INFO torch.cpu.{feature} {getattr(torch.cpu, feature)()}")
        except Exception as error:  # noqa: BLE001
            print(f"INFO torch.cpu.{feature} error {error!r}")
    print("INFO mkldnn available", torch.backends.mkldnn.is_available(), "enabled", torch.backends.mkldnn.enabled)
    print(torch.__config__.show())
    print(torch.__config__.parallel_info())
    try:
        import numpy as np

        print("INFO numpy", np.__version__)
        np.show_runtime()
    except Exception as error:  # noqa: BLE001
        print("INFO numpy error", error)
    modules()
    sys.exit(0)

if args.no_mkldnn:
    torch.backends.mkldnn.enabled = False

torch.manual_seed(0)
x = torch.randn(8, 64, 30)
without_bias = torch.nn.Linear(30, 64, bias=False)
with_bias = torch.nn.Linear(64, 16)
with torch.no_grad():
    thread_xstate("before")
    mark("float32 linear")
    reference = with_bias(without_bias(x))
    mark("cast to bfloat16")
    half = x.to(torch.bfloat16)
    mark("bfloat16 elementwise")
    (half * half + half).float().sum().item()
    with torch.autocast("cpu", dtype=torch.bfloat16):
        mark("autocast linear 3d without bias")
        y = without_bias(x)
        mark("autocast linear 3d with bias")
        z = with_bias(y.float())
        mark("autocast linear 2d with bias")
        with_bias(y.float()[0])
        mark("autocast matmul")
        y @ y.transpose(-1, -2)
    mark("done")
    thread_xstate("after")
    print("OK dtype", y.dtype, "max error", (z.float() - reference).abs().max().item())
