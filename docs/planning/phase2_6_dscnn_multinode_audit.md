# Phase 2.6 DS-CNN Multi-Node Compatibility Audit

**Auditor:** dscnn-auditor  
**Date:** 2026-04-26  
**Files Audited:**
- `/home/appuser/projects/swarm_research/swarm_sense/models/dscnn.py`
- `/home/appuser/projects/swarm_research/swarm_sense/experiments/representation_rate_distortion/multinode.py`
- `/home/appuser/projects/swarm_research/swarm_sense/experiments/common/node_views.py`
- `/home/appuser/projects/swarm_research/swarm_sense/models/__init__.py`

---

## 1. DS-CNN in_channels Compatibility

**Verdict: PASS**

### Evidence

`DSCNNBaseline.__init__` accepts `in_channels` as a parameter (line 11):
```python
def __init__(self, in_channels: int, num_classes: int, hidden_channels: int = 64):
```

`DWConv1d` uses `groups=in_channels` (line 14):
```python
self.dwconv1 = nn.Conv1d(in_channels, in_channels, kernel_size=7, padding=3, groups=in_channels)
```

The `groups` parameter in `nn.Conv1d` requires that `in_channels` is divisible by `groups`. Since `groups=in_channels`, the depthwise convolution operates on each channel independently. This works correctly for any `in_channels >= 1`, including `in_channels=3`.

`build_dscnn` (line 70-71) passes `in_channels` directly through:
```python
def build_dscnn(in_channels: int, num_classes: int) -> DSCNNBaseline:
    return DSCNNBaseline(in_channels=in_channels, num_classes=num_classes)
```

**Conclusion:** DS-CNN is fully flexible with `in_channels=3` for 3-channel pseudo-node views.

---

## 2. build_model() Channel Handling

**Verdict: PASS**

### Evidence

`build_model()` (lines 83-91) correctly extracts per-node channel count dynamically:
```python
def build_model(model_name: str, in_channels: int, window_size: int, num_classes: int) -> nn.Module:
    if model_name == "mlp":
        return MLPBaseline(in_features=in_channels * window_size, num_classes=num_classes)
    elif model_name == "cnn1d":
        return CNN1DBaseline(in_channels=in_channels, num_classes=num_classes)
    elif model_name == "dscnn":
        return DSCNNBaseline(in_channels=in_channels, num_classes=num_classes)
    else:
        raise ValueError(f"Unknown model: {model_name}")
```

At line 152, `in_channels` is derived from the per-node data:
```python
model = build_model(model_name, in_channels=node_data.X.shape[2], window_size=window_size, num_classes=num_classes)
```

`split_into_node_views` in `node_views.py` creates 3 nodes each with 3 channels (lines 39-43):
```python
nodes = [
    NodeViewData(X=X[..., 0:3], y=y, node_id=0, channel_names=["total_acc_x", "total_acc_y", "total_acc_z"]),
    NodeViewData(X=X[..., 3:6], y=y, node_id=1, channel_names=["body_acc_x", "body_acc_y", "body_acc_z"]),
    NodeViewData(X=X[..., 6:9], y=y, node_id=2, channel_names=["body_gyro_x", "body_gyro_y", "body_gyro_z"]),
]
```

Each node gets `in_channels=3`, which DS-CNN handles correctly.

**Conclusion:** `build_model()` correctly passes variable `in_channels` to DS-CNN.

---

## 3. Hardcoded Channel Assumptions

**Verdict: NONE FOUND**

### Evidence

A search for `in_channels=9` or `9` in `multinode.py` yields no hardcoded assumptions about full 9-channel input.

The code at line 152 derives `in_channels` dynamically from `node_data.X.shape[2]`, not from any global channel count.

The `split_into_node_views` function with `layout="uci_har_9ch"` is the source of channel splitting, but it is transparent — each node correctly receives its subset of channels.

No place in `multinode.py` assumes or hardcodes `in_channels=9`.

**Conclusion:** No hardcoded 9-channel assumptions found.

---

## 4. embedding() Method

**Verdict: PASS**

### Evidence

`DSCNNBaseline` defines `embedding(x)` at lines 51-67:
```python
def embedding(self, x: torch.Tensor) -> torch.Tensor:
    x = x.permute(0, 2, 1)
    x = self.dwconv1(x)
    x = self.bn1(x)
    x = self.pwconv1(x)
    x = self.bn2(x)
    x = self.relu(x)
    x = self.pool(x)

    x = self.dwconv2(x)
    x = self.bn3(x)
    x = self.pwconv2(x)
    x = self.bn4(x)
    x = self.relu2(x)

    x = self.avgpool(x)
    return x.view(x.size(0), -1)
```

`extract_representations` (lines 102-112) safely checks for embedding availability:
```python
embeddings = model.embedding(X) if hasattr(model, "embedding") else None
```

`hasattr(model, "embedding")` returns `True` for `DSCNNBaseline` instances, so embeddings are extracted correctly.

`get_extractor` is called with both `logits` and `embeddings`, so fusion strategies relying on embeddings will work.

**Conclusion:** `embedding()` method exists and is safely called.

---

## 5. Model Registry

**Verdict: PASS (with note)**

### Evidence

`models/__init__.py` (line 12) registers DS-CNN:
```python
register_model("dscnn", DSCNNBaseline, num_params=0, macs=0, input_channels=["accel", "gyro"])
```

`get_model_info('dscnn')` will return this registration.

However, the registry does not track `in_channels` — it only stores `input_channels=["accel", "gyro"]` as a string list. This is not a bug, but it means `in_channels` flexibility is not reflected in the registry metadata.

The actual `in_channels` handling is done at model instantiation time in `build_model()`, not at the registry level.

**Conclusion:** Registry works for `get_model_info('dscnn')`. `in_channels` is not tracked in registry but this is not required for multi-node operation.

---

## Overall Audit Result

**PASS**

DS-CNN is fully compatible with 3-channel pseudo-node views from UCI_HAR. All components handle variable `in_channels` correctly:

- `DSCNNBaseline` accepts `in_channels=3` natively
- `DWConv1d` with `groups=in_channels` works for any channel count >= 1
- `build_model()` dynamically passes per-node channel counts
- No hardcoded 9-channel assumptions exist
- `embedding()` method is present and safely called
- Model registry supports `dscnn`

**No code changes are required before running DS-CNN multi-node experiments.**

---

## Required Changes

**None.** DS-CNN multi-node is ready to run as-is.
