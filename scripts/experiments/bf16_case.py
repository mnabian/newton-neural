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
args = parser.parse_args()


def mark(text: str) -> None:
    os.write(2, f"MARK {text}\n".encode())


_KEEP = []


def install_veh() -> None:
    import ctypes.wintypes as wt

    k32 = ctypes.WinDLL("kernel32", use_last_error=True)

    class ExceptionRecord(ctypes.Structure):
        _fields_ = [
            ("ExceptionCode", wt.DWORD),
            ("ExceptionFlags", wt.DWORD),
            ("ExceptionRecord", ctypes.c_void_p),
            ("ExceptionAddress", ctypes.c_void_p),
            ("NumberParameters", wt.DWORD),
            ("ExceptionInformation", ctypes.c_void_p * 15),
        ]

    class ExceptionPointers(ctypes.Structure):
        _fields_ = [("ExceptionRecord", ctypes.POINTER(ExceptionRecord)), ("ContextRecord", ctypes.c_void_p)]

    class MemoryBasicInformation(ctypes.Structure):
        _fields_ = [
            ("BaseAddress", ctypes.c_void_p),
            ("AllocationBase", ctypes.c_void_p),
            ("AllocationProtect", wt.DWORD),
            ("PartitionId", wt.WORD),
            ("RegionSize", ctypes.c_size_t),
            ("State", wt.DWORD),
            ("Protect", wt.DWORD),
            ("Type", wt.DWORD),
        ]

    handler_type = ctypes.WINFUNCTYPE(ctypes.c_long, ctypes.POINTER(ExceptionPointers))
    k32.AddVectoredExceptionHandler.restype = ctypes.c_void_p
    k32.AddVectoredExceptionHandler.argtypes = [wt.ULONG, handler_type]
    k32.GetModuleHandleExW.argtypes = [wt.DWORD, ctypes.c_void_p, ctypes.POINTER(wt.HMODULE)]
    k32.GetModuleFileNameW.argtypes = [wt.HMODULE, wt.LPWSTR, wt.DWORD]
    k32.GetCurrentProcess.restype = wt.HANDLE
    k32.ReadProcessMemory.argtypes = [wt.HANDLE, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p]
    k32.VirtualQuery.argtypes = [ctypes.c_void_p, ctypes.POINTER(MemoryBasicInformation), ctypes.c_size_t]
    k32.GetCurrentThreadId.restype = wt.DWORD
    hits = [0]

    def read(address: int, count: int) -> bytes:
        buffer = ctypes.create_string_buffer(count)
        done = ctypes.c_size_t(0)
        ok = k32.ReadProcessMemory(k32.GetCurrentProcess(), address, buffer, count, ctypes.byref(done))
        return buffer.raw[: done.value] if ok else b""

    def handler(pointers):  # noqa: ANN001, ANN202
        try:
            record = pointers.contents.ExceptionRecord.contents
            code = record.ExceptionCode & 0xFFFFFFFF
            if code not in (0xC000001D, 0xC0000005, 0xC0000096) or hits[0] >= 4:
                return 0
            hits[0] += 1
            address = record.ExceptionAddress or 0
            module = wt.HMODULE(0)
            where = "no module (JIT or heap code)"
            if k32.GetModuleHandleExW(0x4 | 0x2, address, ctypes.byref(module)) and module.value:
                name = ctypes.create_unicode_buffer(1024)
                k32.GetModuleFileNameW(module, name, 1024)
                where = f"{name.value} + 0x{address - module.value:x}"
            info = MemoryBasicInformation()
            region = ""
            if k32.VirtualQuery(address, ctypes.byref(info), ctypes.sizeof(info)):
                region = (
                    f" region_base=0x{info.AllocationBase or 0:x} size=0x{info.RegionSize:x}"
                    f" protect=0x{info.Protect:x} type=0x{info.Type:x}"
                )
            before = read(address - 48, 48).hex()
            after = read(address, 48).hex()
            os.write(
                2,
                (
                    f"VEH code=0x{code:08x} thread={k32.GetCurrentThreadId()} address=0x{address:x} in {where}{region}\n"
                    f"VEH bytes_before={before}\nVEH bytes_at={after}\n"
                ).encode(),
            )
        except BaseException as error:  # noqa: BLE001
            os.write(2, f"VEH handler error {error!r}\n".encode())
        return 0

    callback = handler_type(handler)
    _KEEP.append(callback)
    k32.AddVectoredExceptionHandler(1, callback)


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


if args.veh:
    install_veh()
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
    print("OK dtype", y.dtype, "max error", (z.float() - reference).abs().max().item())
