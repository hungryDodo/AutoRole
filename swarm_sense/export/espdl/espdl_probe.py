#!/usr/bin/env python3
"""ESP-DL toolchain availability probe.

Detects whether esp_ppq, espdl, and ppq are importable.
Outputs JSON status without installing anything.
"""
import json
import sys


def probe():
    result = {
        "espdl_available": False,
        "esp_ppq_available": False,
        "ppq_available": False,
        "idf_available": False,
        "esp_ppq": "unavailable",
        "espdl": "unavailable",
        "ppq": "unavailable",
        "probe_version": "4.9",
        "status": "checking",
        "missing": []
    }

    try:
        import esp_ppq
        result["esp_ppq"] = "available"
        result["esp_ppq_available"] = True
        result["esp_ppq_version"] = getattr(esp_ppq, "__version__", "unknown")
    except ImportError:
        result["missing"].append("esp_ppq")

    try:
        import espdl
        result["espdl"] = "available"
        result["espdl_available"] = True
        result["espdl_version"] = getattr(espdl, "__version__", "unknown")
    except ImportError:
        result["missing"].append("espdl")

    try:
        import ppq
        result["ppq"] = "available"
        result["ppq_available"] = True
        result["ppq_version"] = getattr(ppq, "__version__", "unknown")
    except ImportError:
        result["missing"].append("ppq")

    # Determine overall status
    if result["espdl_available"]:
        result["status"] = "espdl_ready"
        result["note"] = "ESP-DL available. Can convert models to .espdl format."
    elif result["esp_ppq_available"]:
        result["status"] = "espdl_ready"
        result["note"] = "ESP-PPQ available. Can convert models to .espdl format."
    elif result["ppq_available"]:
        result["status"] = "partial"
        result["note"] = "ppq available but esp_ppq not found. Install: pip install esp-ppq"
    elif result["missing"]:
        result["status"] = "unavailable"
        result["note"] = "ESP-DL toolchain not installed. To install: pip install esp-ppq apache-tvm. ESP-DL is a parallel feasibility route, not blocking TFLM mainline."
    else:
        result["status"] = "probe_failed"
        result["note"] = "Probe failed to run."

    return result


if __name__ == "__main__":
    result = probe()
    print(json.dumps(result, indent=2))