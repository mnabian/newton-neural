# Throwaway probe for the Windows / Python 3.11 illegal-instruction crash. Not part of the library.
"""A vectored exception handler that reports the address and bytes of a faulting instruction."""

from __future__ import annotations

import ctypes
import os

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
