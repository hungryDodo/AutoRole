#!/usr/bin/env python3
"""ESP-DL toolchain availability probe.

Detects whether esp_ppq, espdl, and ppq are importable.
Outputs JSON status without installing anything.
"""
import json
import sys


def probe():
    result = {
        "esp_ppq": "unavailable",
        "espdl": "unavailable",
        "ppq": "unavailable",
        "python_version": sys.version,
        "note": "Install with: pip install esp-ppq apache-tvm"
    }

    try:
        import esp_ppq
        result["esp_ppq"] = "available"
        result["esp_ppq_version"] = getattr(esp_ppq, "__version__", "unknown")
    except ImportError:
        pass

    try:
        import espdl
        result["espdl"] = "available"
        result["espdl_version"] = getattr(espdl, "__version__", "unknown")
    except ImportError:
        pass

    try:
        import ppq
        result["ppq"] = "available"
        result["ppq_version"] = getattr(ppq, "__version__", "unknown")
    except ImportError:
        pass

    # Determine overall status
    if result["esp_ppq"] == "available":
        result["status"] = "ready"
        result["note"] = "ESP-PPQ available. Can convert models to .espdl format."
    elif result["espdl"] == "available":
        result["status"] = "partial"
        result["note"] = "espdl available but esp_ppq not found. Install: pip install esp-ppq"
    elif result["ppq"] == "available":
        result["status"] = "partial"
        result["note"] = "ppq available but esp_ppq not found. Install: pip install esp-ppq"
    else:
        result["status"] = "missing"
        result["note"] = "ESP-DL toolchain not installed. To install: pip install esp-ppq apache-tvm. ESP-DL is a parallel feasibility route, not blocking TFLM mainline."

    return result


if __name__ == "__main__":
    result = probe()
    print(json.dumps(result, indent=2))