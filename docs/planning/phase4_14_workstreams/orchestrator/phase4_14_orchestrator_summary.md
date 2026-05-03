# Phase 4.14 Orchestrator

Experiment orchestration infrastructure for large-scale Phase 4.14 experiment execution.

## Components

### 1. Result Schema (`swarm_sense/experiments/result_schema.py`)

The `ExperimentResult` dataclass captures all metrics and metadata for each experiment run.

**Fields:**
- `experiment_id` - Unique experiment identifier
- `candidate_id` - Candidate model identifier
- `family` - Model family (cnn1d, dscnn, nas)
- `dataset` - Dataset name (default: pamap2)
- `split_protocol` - Data split protocol (default: subject_disjoint)
- `fold`, `seed`, `epochs` - Experiment parameters
- `input_timesteps`, `input_channels` - Input dimensions
- `params`, `macs_est`, `peak_bytes_est`, `arena_kb_est` - Model size metrics
- `latency_us_known`, `latency_us_est` - Timing estimates
- `train_f1`, `val_f1`, `test_f1`, `macro_f1`, `accuracy` - Performance metrics
- `per_class_f1_json` - Per-class F1 scores as JSON string
- `status` - Experiment status (pending, running, completed, error)
- `error` - Error message if status is error
- `runtime_sec` - Execution time in seconds

**Methods:**
- `to_dict()` - Convert to dictionary
- `from_dict(d)` - Create from dictionary
- `to_csv_row()` - Convert to CSV row dict
- `csv_fieldnames()` - Static method returning CSV column names

### 2. Job Matrix (`swarm_sense/experiments/job_matrix.py`)

Generates experiment jobs from candidate list CSV.

**Features:**
- Load candidates from CSV (candidate_id, family, model_config_json, ...)
- Generate experiment jobs with all required parameters
- Support dry-run mode (print jobs without running)
- Support max-jobs limit
- Support resume (skip completed jobs if results CSV exists)
- Fail-soft (continue on error, don't crash entire batch)

**CLI:**
```bash
python -m swarm_sense.experiments.job_matrix \
  --candidate-list docs/planning/phase4_14_workstreams/orchestrator/example_job_matrix.csv \
  --seeds 1 \
  --epochs 5 \
  --max-jobs 40 \
  --dry-run
```

### 3. Experiment Runner (`swarm_sense/experiments/experiment_runner.py`)

Main CLI interface for running candidate experiments at scale.

**CLI Interface:**
```bash
/opt/conda/bin/python -m swarm_sense.experiments.experiment_runner \
  --candidate-list docs/planning/phase4_14_workstreams/design_space/phase4_14_proxy_train_candidates.csv \
  --dataset-config swarm_sense/experiments/configs/phase4_12_pamap2_subject_disjoint.yaml \
  --split-protocol subject_disjoint \
  --epochs 5 \
  --seeds 1 \
  --max-jobs 40 \
  --parallel 2 \
  --out docs/planning/phase4_14_workstreams/orchestrator/phase4_14_proxy_results.csv \
  --dry-run
```

**Key Functions:**
- `run_experiment(candidate_id, family, model_config, epochs, seed)` - Run single experiment, returns ExperimentResult
- `load_candidates(path)` - Load candidate list from CSV
- `run_batch(candidates, max_jobs, parallel, ...)` - Run batch of experiments

**Features:**
- Parallel execution via ThreadPoolExecutor
- Incremental CSV result writing
- Error capture and graceful handling
- Resume support (skip already-completed jobs)
- Dry-run mode for validation

## Example Usage

### Dry Run (validate job matrix)
```bash
/opt/conda/bin/python -m swarm_sense.experiments.experiment_runner \
  --candidate-list docs/planning/phase4_14_workstreams/orchestrator/example_job_matrix.csv \
  --dataset-config swarm_sense/experiments/configs/phase4_12_pamap2_subject_disjoint.yaml \
  --epochs 5 \
  --seeds 1 \
  --max-jobs 5 \
  --out /tmp/test_results.csv \
  --dry-run
```

### Run Sequential
```bash
/opt/conda/bin/python -m swarm_sense.experiments.experiment_runner \
  --candidate-list docs/planning/phase4_14_workstreams/orchestrator/example_job_matrix.csv \
  --dataset-config swarm_sense/experiments/configs/phase4_12_pamap2_subject_disjoint.yaml \
  --epochs 5 \
  --seeds 1 \
  --max-jobs 10 \
  --parallel 1 \
  --out docs/planning/phase4_14_workstreams/orchestrator/phase4_14_proxy_results.csv
```

### Run Parallel with Resume
```bash
/opt/conda/bin/python -m swarm_sense.experiments.experiment_runner \
  --candidate-list docs/planning/phase4_14_workstreams/design_space/phase4_14_proxy_train_candidates.csv \
  --dataset-config swarm_sense/experiments/configs/phase4_12_pamap2_subject_disjoint.yaml \
  --epochs 5 \
  --seeds 1,2,3 \
  --max-jobs 40 \
  --parallel 4 \
  --out docs/planning/phase4_14_workstreams/orchestrator/phase4_14_proxy_results.csv \
  --resume-from docs/planning/phase4_14_workstreams/orchestrator/phase4_14_proxy_results.csv
```

## Job Matrix Generation Only

To just generate and inspect the job matrix without running:
```bash
/opt/conda/bin/python -m swarm_sense.experiments.job_matrix \
  --candidate-list docs/planning/phase4_14_workstreams/orchestrator/example_job_matrix.csv \
  --seeds 1,2,3 \
  --epochs 5 \
  --max-jobs 40 \
  --out /tmp/job_matrix.csv \
  --dry-run
```

## Output Format

Results are written incrementally to CSV with the following columns:
```
experiment_id,candidate_id,family,dataset,split_protocol,fold,seed,epochs,
input_timesteps,input_channels,params,macs_est,peak_bytes_est,arena_kb_est,
latency_us_known,latency_us_est,train_f1,val_f1,test_f1,macro_f1,accuracy,
per_class_f1_json,status,error,runtime_sec
```