from __future__ import annotations

import numpy as np

from autorole.data.fog_star import FIT_SUBJECTS, NODE_NAMES
from autorole.train.fogstar_event_features import FEATURE_NAMES, ROUTER_FEATURE_NAMES, FogStarWindows


def _windows(*, steps: int = 8) -> FogStarWindows:
    rich_rows, low_rows = [], []
    labels, subjects, segments, positions = [], [], [], []
    zero_positive = {8, 6, 18}
    for subject in FIT_SUBJECTS:
        for step in range(steps):
            label = 0 if subject in zero_positive else int(step >= steps // 2)
            signal = 1.0 if label else -1.0
            rich = np.zeros((len(NODE_NAMES), len(FEATURE_NAMES)), dtype=np.float32)
            low = np.zeros(
                (len(NODE_NAMES), len(ROUTER_FEATURE_NAMES)), dtype=np.float32,
            )
            for node in range(len(NODE_NAMES)):
                offset = 0.07 * node + 0.015 * (subject % 4) + 0.004 * step
                rich[node, 0] = signal * (0.45 + 0.12 * node) + offset
                rich[node, 1] = offset
                low[node, 0] = signal * (0.35 + 0.08 * node) + offset
            rich_rows.append(rich)
            low_rows.append(low)
            labels.append(label)
            subjects.append(subject)
            segments.append(subject)
            positions.append(step)
    count = len(labels)
    return FogStarWindows(
        features=np.stack(rich_rows), router_features=np.stack(low_rows),
        labels=np.asarray(labels, dtype=np.int8),
        subjects=np.asarray(subjects, dtype=np.int16),
        sessions=np.ones(count, dtype=np.int16), tasks=np.ones(count, dtype=np.int8),
        segment_ids=np.asarray(segments, dtype=np.int32),
        window_in_segment=np.asarray(positions, dtype=np.int32),
        end_timestamps=np.asarray(positions, dtype=np.float64) * 0.5,
        activities=np.ones(count, dtype=np.int8),
        severity=np.asarray(labels, dtype=np.int8),
        available=np.ones((count, len(NODE_NAMES)), dtype=bool),
        history_complete_fraction=np.ones((count, len(NODE_NAMES)), dtype=np.float32),
        target_complete_fraction=np.ones((count, len(NODE_NAMES)), dtype=np.float32),
        discarded_short_segments=0,
    )
