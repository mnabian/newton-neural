# Throwaway probe for the Windows illegal-instruction crash. Not part of the library.
"""CPUID facts and a raw AMX test with the standard library alone: no PyTorch, no oneDNN.

``--precheck`` writes ``amx=1`` to ``GITHUB_OUTPUT`` when CPUID and XCR0 offer AMX tiles.
``--run`` executes ``ldtilecfg`` / ``tilezero tmm0`` / ``tilerelease``; ``--enable`` first asks Windows for the
AMX tile data with ``EnableProcessOptionalXStateFeatures``; ``--thread`` runs the instructions on a second thread.
"""

from __future__ import annotations

import ctypes
import ctypes.wintypes as wt
import os
import sys
import threading

k32 = ctypes.WinDLL("kernel32", use_last_error=True)
k32.VirtualAlloc.restype = ctypes.c_void_p
k32.VirtualAlloc.argtypes = [ctypes.c_void_p, ctypes.c_size_t, wt.DWORD, wt.DWORD]
CPUID = bytes.fromhex("5389c889d10fa24189004189580441894808418950 0c5bc3".replace(" ", ""))
XGETBV = bytes.fromhex("31c90f01d048c1e2204809d0c3")
# ldtilecfg [rcx]; tilezero tmm0; tilerelease; ret
TILES = bytes.fromhex("c4e2784901" "c4e27b49c0" "c4e27849c0" "c3")
memory = k32.VirtualAlloc(None, 4096, 0x3000, 0x40)
for offset, code in ((0, CPUID), (256, XGETBV), (512, TILES)):
    ctypes.memmove(memory + offset, code, len(code))
cpuid_stub = ctypes.CFUNCTYPE(None, ctypes.c_uint32, ctypes.c_uint32, ctypes.POINTER(ctypes.c_uint32 * 4))(memory)
xgetbv_stub = ctypes.CFUNCTYPE(ctypes.c_uint64)(memory + 256)
tiles_stub = ctypes.CFUNCTYPE(None, ctypes.c_void_p)(memory + 512)


def leaf(number: int, sub: int = 0) -> tuple[int, ...]:
    out = (ctypes.c_uint32 * 4)()
    cpuid_stub(number, sub, ctypes.byref(out))
    return tuple(out)


def say(text: str) -> None:
    os.write(1, (text + "\n").encode())


def thread_features(label: str) -> None:
    try:
        k32.GetThreadEnabledXStateFeatures.restype = ctypes.c_uint64
        say(f"INFO thread_enabled_xstate_features {label} 0x{k32.GetThreadEnabledXStateFeatures():x}")
    except Exception as error:  # noqa: BLE001
        say(f"INFO thread_enabled_xstate_features {label} error {error!r}")


def enable_amx() -> None:
    try:
        k32.EnableProcessOptionalXStateFeatures.restype = wt.BOOL
        k32.EnableProcessOptionalXStateFeatures.argtypes = [ctypes.c_uint64]
        ok = k32.EnableProcessOptionalXStateFeatures(1 << 18)
        say(f"INFO EnableProcessOptionalXStateFeatures(AMX_TILE_DATA) returned {ok} last_error={ctypes.get_last_error()}")
    except Exception as error:  # noqa: BLE001
        say(f"INFO EnableProcessOptionalXStateFeatures error {error!r}")


def facts() -> bool:
    a1, a70, a71 = leaf(1), leaf(7, 0), leaf(7, 1)
    xcr0 = xgetbv_stub() if a1[2] >> 27 & 1 else 0
    hypervisor = leaf(0x40000000)
    vendor = b"".join(value.to_bytes(4, "little") for value in hypervisor[1:]).decode("latin-1")
    say(f"INFO cpuid leaf1={[hex(v) for v in a1]} leaf7.0={[hex(v) for v in a70]} leaf7.1={[hex(v) for v in a71]}")
    say(f"INFO cpuid leafD.0={[hex(v) for v in leaf(0xD, 0)]} leafD.1={[hex(v) for v in leaf(0xD, 1)]}")
    say(f"INFO cpuid leafD.17={[hex(v) for v in leaf(0xD, 17)]} leafD.18={[hex(v) for v in leaf(0xD, 18)]}")
    say(
        f"INFO cpuid max_basic_leaf={leaf(0)[0]:#x} leaf1D.0={[hex(v) for v in leaf(0x1D, 0)]}"
        f" leaf1D.1={[hex(v) for v in leaf(0x1D, 1)]} leaf1E.0={[hex(v) for v in leaf(0x1E, 0)]}"
    )
    say(f"INFO hypervisor vendor={vendor!r} max_leaf={hypervisor[0]:#x} xcr0=0x{xcr0:x}")
    amx = bool(a70[3] >> 24 & 1) and (xcr0 >> 17 & 3) == 3
    say(
        f"INFO amx_tile={a70[3] >> 24 & 1} amx_bf16={a70[3] >> 22 & 1} amx_fp16={a71[0] >> 21 & 1}"
        f" avx512_bf16={a71[0] >> 5 & 1} xfd={leaf(0xD, 1)[0] >> 4 & 1} xcr0_amx={int((xcr0 >> 17 & 3) == 3)} usable={amx}"
    )
    k32.GetEnabledXStateFeatures.restype = ctypes.c_uint64
    say(f"INFO enabled_xstate_features=0x{k32.GetEnabledXStateFeatures():x} windows={sys.getwindowsversion()}")
    return amx


def run_tiles() -> None:
    config = (ctypes.c_ubyte * 64)()
    if "--palette0" not in sys.argv:
        config[0] = 1  # palette 1
        config[16] = 64  # tmm0: 64 bytes per row
        config[48] = 16  # tmm0: 16 rows
    say(f"INFO tile config palette_id={config[0]} colsb0={config[16]} rows0={config[48]}")
    thread_features("before tiles")
    say("MARK ldtilecfg, tilezero tmm0, tilerelease")
    tiles_stub(ctypes.addressof(config))
    say("MARK tiles done")
    thread_features("after tiles")


if __name__ == "__main__":
    usable = facts()
    if "--precheck" in sys.argv:
        with open(os.environ["GITHUB_OUTPUT"], "a") as out:
            out.write(f"amx={int(usable)}\n")
    if "--run" in sys.argv:
        from veh import install_veh

        install_veh()
        if "--enable" in sys.argv:
            enable_amx()
        if "--thread" in sys.argv:
            worker = threading.Thread(target=run_tiles)
            worker.start()
            worker.join()
        else:
            run_tiles()
        say("OK raw AMX")
