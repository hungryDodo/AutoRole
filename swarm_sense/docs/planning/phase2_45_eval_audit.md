# Phase 2.45: Evaluation Audit

## How Phase 2.4 Accuracy Was Computed

The code path is: `run.py` lines 143-157.

1. **Model training** (lines 130-141): A single model (`MLPBaseline`, `CNN1DBaseline`, or `DSCNNBaseline`) is trained on all data at one node.

2. **Representation extraction** (line 144):
   ```python
   rep_results = extract_representations(model, X_test, representations, top_k)
   ```
   This calls `extract_representations()` at lines 62-72. For each representation, it invokes `get_extractor()` and calls `extractor.extract(logits, embeddings)`.

3. **Single-node evaluation** (lines 155-157):
   ```python
   for rep in representations:
       rep_data = rep_results[rep]
       metrics = evaluate_representation(rep, rep_data, y_test.numpy(), num_classes, top_k)
   ```
   `evaluate_representation()` at lines 76-99 computes predictions via `argmax` and compares to ground truth — all on the same single model.

## The Tautology Problem

The evaluation computes `argmax(model(x))` regardless of representation choice. This is confirmed by tracing each representation path:

**`label_only`** (`extractor.py` line 34-35):
```python
def extract(self, logits: torch.Tensor, embedding=None) -> np.ndarray:
    return logits.argmax(dim=1).cpu().numpy()
```
Already returns the predicted class index. When `evaluate_representation()` processes it (line 78):
```python
if rep_name == "label_only":
    y_pred = rep_data
```
It uses the data directly — no recomputation needed.

**`full_logits`** (`extractor.py` line 44-45):
```python
def extract(self, logits: torch.Tensor, embedding=None) -> np.ndarray:
    return logits.cpu().numpy()
```
Returns raw logits. When `evaluate_representation()` processes it (line 79-80):
```python
elif rep_name == "full_logits":
    y_pred = np.argmax(rep_data, axis=1)
```
It recomputes `argmax` — which is identical to what `LabelOnly.extract()` already returned.

**Result**: Both `label_only` and `full_logits` produce identical accuracy because they are both `argmax(model(x))` evaluated at evaluation time. The "representation" is a no-op — no fusion, no communication, no multi-node processing.

The same applies to `topk_logits`: `evaluate_representation()` at lines 82-91 reconstructs a full logits approximation and then recomputes `argmax(logits_approx, axis=1)` — again, `argmax(model(x))`.

## Phase 2.4 Conclusions — Validity Assessment

### Retained (still valid)

- **"UCI_HAR pipeline works"** — VALID. The training pipeline (data loading, model initialization, training loop, evaluation harness) is a real system. Single-node accuracy on UCI-HAR confirms the pipeline is functional.

- **"DS-CNN strong under F1/param view"** — VALID. Architecture comparison at lines 192 (`num_params`) and 98 (`f1_score_macro_np`) compares model families on actual trained performance. This is a legitimate single-node finding.

### Demoted (single-node sanity only)

- **"label_only sufficient for group comms"** — DEMOTED. This was tested by comparing `label_only` vs `full_logits` accuracy within a single trained model. Since both paths compute `argmax(model(x))`, the accuracy comparison only confirms the tautology, not that label-only representation survives multi-node fusion. No multi-node communication was simulated.

- **"no accuracy-vs-bits tradeoff"** — DEMOTED. The bits estimation at `extractor.py` lines 37-38 (label_only) vs 47-48 (full_logits) was used to claim "low-bit representation has no accuracy cost." But since the accuracy measurement is a single-node tautology, any apparent lack of tradeoff only confirms that `argmax(model(x))` is self-consistent — not that communication with limited bits preserves decision quality across nodes.

- **"DS-CNN hardware-optimal"** — DEMOTED. Hardware constraints (energy per bit, compute per node, memory footprint under fusion) were not modeled or measured in Phase 2.4. The conclusion was extrapolated from model-size counts, not from hardware-aware evaluation.

## What Correct RD Evaluation Needs

The current evaluation tests one node's accuracy on its own output. Correct rate-distortion evaluation for swarm communication requires a **multi-node fusion architecture**:

```
[Node A] ──rep_A──>  [Fusion Node]  <──rep_B── [Node B]
                     evaluate
                     accuracy
```

**Required stages**:

1. **Per-node training**: Train separate models at each node (Node A, Node B) on that node's local data. Each node produces its own trained classifier — not a shared global model.

2. **Representation extraction at each node**: After local training, each node extracts its representation from its own local model:
   - `rep_A = extractor_A.extract(logits_A, embedding_A)`
   - `rep_B = extractor_B.extract(logits_B, embedding_B)`

3. **Communication**: Representations are transmitted under a bit budget (the "R" in rate-distortion). This is the compression constraint being evaluated.

4. **Fusion at central node**: A fusion node receives the compressed representations and combines them to produce a final prediction:
   ```python
   fused = fusion_module(rep_A, rep_B)   # e.g., averaging logits, voting, learned fusion
   y_pred = argmax(fused)
   ```

5. **Evaluate fusion accuracy**: Compare `y_pred` against ground-truth labels to measure accuracy under the bit budget.

**Current code does none of this** — `run.py` trains one model on all data and evaluates its self-accuracy. The representation extraction is a post-hoc transformation of that single model's output, not a communication primitive between nodes.

**Key difference**: In correct RD evaluation, representation choice directly affects fusion quality. Label-only representation would now carry real information loss (nodes can only send class indices, not full evidence), and the bit budget genuinely constrains what the fusion node receives.