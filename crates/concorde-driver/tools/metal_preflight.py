#!/usr/bin/env python3
"""Preflight Metal device discovery for CI (physical Apple Silicon or Apple Paravirtual VM)."""

import ctypes
import os


def main() -> None:
    cf = ctypes.CDLL("/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation")
    objc = ctypes.CDLL("/usr/lib/libobjc.A.dylib")
    metal = ctypes.CDLL("/System/Library/Frameworks/Metal.framework/Metal")
    metal.MTLCopyAllDevices.restype = ctypes.c_void_p
    metal.MTLCreateSystemDefaultDevice.restype = ctypes.c_void_p
    cf.CFArrayGetCount.argtypes = [ctypes.c_void_p]
    cf.CFArrayGetCount.restype = ctypes.c_long
    cf.CFArrayGetValueAtIndex.argtypes = [ctypes.c_void_p, ctypes.c_long]
    cf.CFArrayGetValueAtIndex.restype = ctypes.c_void_p
    objc.sel_registerName.argtypes = [ctypes.c_char_p]
    objc.sel_registerName.restype = ctypes.c_void_p
    msg_ptr = ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p)(("objc_msgSend", objc))
    msg_cstr = ctypes.CFUNCTYPE(ctypes.c_char_p, ctypes.c_void_p, ctypes.c_void_p)(("objc_msgSend", objc))
    msg_bool = ctypes.CFUNCTYPE(ctypes.c_bool, ctypes.c_void_p, ctypes.c_void_p)(("objc_msgSend", objc))
    msg_bool_i = ctypes.CFUNCTYPE(ctypes.c_bool, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_long)(("objc_msgSend", objc))
    sel_name = objc.sel_registerName(b"name")
    sel_utf8 = objc.sel_registerName(b"UTF8String")
    sel_unified = objc.sel_registerName(b"hasUnifiedMemory")
    sel_family = objc.sel_registerName(b"supportsFamily:")

    def describe(dev: int) -> str:
        ns = msg_ptr(dev, sel_name)
        name = msg_cstr(ns, sel_utf8).decode("utf-8", errors="replace") if ns else "<unknown>"
        extra = []
        try:
            extra.append(f"unified={bool(msg_bool(dev, sel_unified))}")
            fams = [
                k
                for k, v in (("Mac2", 2002), ("Apple7", 1007), ("Apple8", 1008), ("Apple9", 1009), ("Apple10", 1010))
                if msg_bool_i(dev, sel_family, v)
            ]
            extra.append(f"families={fams}")
        except Exception:
            pass
        return f"{name} ({', '.join(extra)})" if extra else name

    devs = []
    arr = metal.MTLCopyAllDevices()
    if arr:
        for i in range(cf.CFArrayGetCount(arr)):
            devs.append(describe(cf.CFArrayGetValueAtIndex(arr, i)))
    if not devs:
        d = metal.MTLCreateSystemDefaultDevice()
        if d:
            devs.append(describe(d))
    has_metal = "true" if devs else "false"
    print(f"Detected Metal devices ({len(devs)}): {devs or ['NONE (0-GPU headless VM)']}")
    gh_out = os.environ.get("GITHUB_OUTPUT")
    if gh_out:
        with open(gh_out, "a", encoding="utf-8") as out:
            out.write(f"has_metal={has_metal}\n")


if __name__ == "__main__":
    main()
