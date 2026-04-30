"""Python/C Equivalence Test for margin_router_v2.

Validates that the Python router and compiled C router produce
identical selected_node_id for randomized test cases.

Generates 10 random test cases: 2-4 nodes, random confidence values,
random margins. For each test case, runs Python router and C router
(via ctypes) and asserts they agree.
"""

from __future__ import annotations

import ctypes
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import List

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
ROUTER_C = ROOT / "swarm_sense" / "export" / "router" / "margin_router.c"
ROUTER_H = ROOT / "swarm_sense" / "export" / "router" / "margin_router.h"


# ---------------------------------------------------------------------------
# ctypes interface
# ---------------------------------------------------------------------------

class RouterMsg(ctypes.Structure):
    """ctypes mirror of router_msg_t."""
    _fields_ = [
        ("node_id", ctypes.c_uint8),
        ("predicted_label", ctypes.c_uint8),
        ("confidence_q", ctypes.c_int16),
        ("margin_q", ctypes.c_int16),
        ("seq_id", ctypes.c_uint16),
        ("timestamp_ms", ctypes.c_uint32),
    ]


class RouterConfig(ctypes.Structure):
    """ctypes mirror of router_config_t."""
    _fields_ = [
        ("threshold_q", ctypes.c_int16),
        ("num_nodes", ctypes.c_uint8),
        ("fallback_policy", ctypes.c_uint8),
    ]


# ---------------------------------------------------------------------------
# Python router helpers (same algorithm as routers.py margin_router_v2)
# ---------------------------------------------------------------------------

def _ensure_2d(arr: np.ndarray) -> np.ndarray:
    """Ensure array is 2D (N, num_classes), reshaping if necessary."""
    if arr.ndim == 1:
        return arr.reshape(1, -1)
    return arr


def softmax(logits: np.ndarray) -> np.ndarray:
    """Compute softmax per row."""
    logits_2d = _ensure_2d(logits)
    scaled = logits_2d - logits_2d.max(axis=1, keepdims=True)
    exp = np.exp(scaled)
    return exp / exp.sum(axis=1, keepdims=True)


def margin_from_logits(logits: np.ndarray) -> np.ndarray:
    """Margin = top1_prob - top2_prob per row."""
    probs = softmax(logits)
    # probs is (N, num_classes) with N>=1
    sorted_probs = np.sort(probs, axis=1)[:, ::-1]
    return sorted_probs[:, 0] - sorted_probs[:, 1]


def confidence_from_logits(logits: np.ndarray) -> np.ndarray:
    """Max softmax probability per row."""
    return softmax(logits).max(axis=1)


def python_margin_router_v2(
    node_logits: List[np.ndarray],
    threshold: float,
) -> np.ndarray:
    """Python implementation of margin_router_v2 (margin-based selection).

    Returns selected node index per sample as np.ndarray.
    """
    n_samples = node_logits[0].shape[0]

    margins = np.stack([margin_from_logits(lg) for lg in node_logits], axis=0)  # (n_nodes, n_samples)
    best_node_by_margin = np.argmax(margins, axis=0)  # (n_samples,)
    best_margin = margins[best_node_by_margin, np.arange(n_samples)]  # (n_samples,)

    max_confs = np.stack([confidence_from_logits(lg) for lg in node_logits], axis=0)  # (n_nodes, n_samples)
    fallback_node = np.argmax(max_confs, axis=0)  # (n_samples,)

    selected = np.where(best_margin >= threshold, best_node_by_margin, fallback_node)
    return selected


# ---------------------------------------------------------------------------
# Test
# ---------------------------------------------------------------------------

def test_gcc_available():
    """gcc must be available to compile the C router."""
    result = shutil.which("gcc")
    assert result is not None, "gcc not found in PATH"


def test_python_c_equivalence():
    """Run 10 random test cases and verify Python == C router output."""
    gcc_path = shutil.which("gcc")
    if gcc_path is None:
        pytest.skip("gcc not available")

    # Compile C router to a temp .so
    with tempfile.TemporaryDirectory() as tmpdir:
        so_path = Path(tmpdir) / "libmargin_router.so"
        compile_result = subprocess.run(
            [
                gcc_path, "-Wall", "-Wextra", "-std=c99",
                "-shared", "-fPIC",
                "-o", str(so_path),
                str(ROUTER_C),
            ],
            capture_output=True,
            text=True,
        )
        assert compile_result.returncode == 0, (
            f"C compilation failed:\nstdout: {compile_result.stdout}\nstderr: {compile_result.stderr}"
        )

        # Load shared library
        lib = ctypes.CDLL(str(so_path))

        # Get the C function
        lib.select_specialist_node.argtypes = [
            ctypes.POINTER(RouterMsg),
            ctypes.c_int,
            ctypes.POINTER(RouterConfig),
        ]
        lib.select_specialist_node.restype = ctypes.c_int

        # Run 10 random test cases
        rng = np.random.default_rng(seed=42)
        num_classes = 6  # fixed for this test

        for tc in range(10):
            # Random number of nodes: 2 or 3 (C router supports max 3 nodes)
            num_nodes = rng.integers(2, 4)

            # Random logits: each is (num_classes,) = 1 sample, 6 classes
            # Use 2D shape (1, num_classes) to make clear this is single-sample
            logits = [
                rng.standard_normal(num_classes).astype(np.float64).reshape(1, -1)
                for _ in range(num_nodes)
            ]

            # Random threshold in [0.05, 0.5]
            threshold = rng.uniform(0.05, 0.5)

            # --- Python router ---
            py_selected = python_margin_router_v2(logits, threshold)

            # --- C router ---
            # Convert logits to fixed-point messages
            scale = 1024
            threshold_q = int(threshold * scale)

            msgs = (RouterMsg * num_nodes)()
            for n in range(num_nodes):
                margin_val = margin_from_logits(logits[n])[0]  # scalar
                conf_val = confidence_from_logits(logits[n])[0]  # scalar

                # Map Python node index n to node_id n
                msgs[n].node_id = n
                msgs[n].predicted_label = int(np.argmax(logits[n]))
                msgs[n].confidence_q = int(conf_val * scale)
                msgs[n].margin_q = int(margin_val * scale)
                msgs[n].seq_id = 0
                msgs[n].timestamp_ms = 0

            cfg = RouterConfig()
            cfg.threshold_q = threshold_q
            cfg.num_nodes = num_nodes
            cfg.fallback_policy = 0  # FALLBACK_HIGHEST_CONFIDENCE

            c_selected = lib.select_specialist_node(msgs, num_nodes, cfg)

            # Assert equivalence
            assert c_selected == py_selected[0], (
                f"Test case {tc}: Python router selected node {py_selected[0]}, "
                f"C router selected node {c_selected}\n"
                f"  num_nodes={num_nodes}, threshold={threshold:.4f}, "
                f"threshold_q={threshold_q}\n"
                f"  margins= {[margin_from_logits(lg)[0] for lg in logits]}\n"
                f"  confs=   {[confidence_from_logits(lg)[0] for lg in logits]}"
            )


def test_python_c_equivalence_is_fast():
    """Equivalence test must complete in under 5 seconds."""
    import time
    start = time.time()
    # Run only the compilation + 1 test case for speed check
    gcc_path = shutil.which("gcc")
    if gcc_path is None:
        pytest.skip("gcc not available")

    with tempfile.TemporaryDirectory() as tmpdir:
        so_path = Path(tmpdir) / "libmargin_router.so"
        subprocess.run(
            [
                gcc_path, "-Wall", "-Wextra", "-std=c99",
                "-shared", "-fPIC", "-o", str(so_path), str(ROUTER_C),
            ],
            capture_output=True,
        )
        lib = ctypes.CDLL(str(so_path))
        lib.select_specialist_node.argtypes = [
            ctypes.POINTER(RouterMsg), ctypes.c_int, ctypes.POINTER(RouterConfig),
        ]
        lib.select_specialist_node.restype = ctypes.c_int

        rng = np.random.default_rng(seed=0)
        num_classes = 6
        num_nodes = 3
        logits = [rng.standard_normal(num_classes).astype(np.float64).reshape(1, -1) for _ in range(num_nodes)]
        threshold = 0.3

        scale = 1024
        threshold_q = int(threshold * scale)
        msgs = (RouterMsg * num_nodes)()
        for n in range(num_nodes):
            msgs[n].node_id = n
            msgs[n].predicted_label = int(np.argmax(logits[n]))
            msgs[n].confidence_q = int(confidence_from_logits(logits[n])[0] * scale)
            msgs[n].margin_q = int(margin_from_logits(logits[n])[0] * scale)
            msgs[n].seq_id = 0
            msgs[n].timestamp_ms = 0

        cfg = RouterConfig()
        cfg.threshold_q = threshold_q
        cfg.num_nodes = num_nodes
        cfg.fallback_policy = 0

        for _ in range(10):  # 10 iterations of the actual call
            lib.select_specialist_node(msgs, num_nodes, cfg)

    elapsed = time.time() - start
    assert elapsed < 5.0, f"Test took {elapsed:.2f}s, expected < 5s"