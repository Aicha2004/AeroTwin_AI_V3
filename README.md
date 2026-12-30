# AeroTwin AI — Predictive Maintenance Research Prototype
**CodeByAisha · Computer vision & AI engineering portfolio**

A local, evidence-based predictive maintenance simulator for turbofan engines. It estimates remaining useful life (RUL) using a trained GRU and replays historical multivariate sensor trajectories from NASA C-MAPSS FD001. The application combines model evaluation, uncertainty, perturbation-based sensitivity, a local Qwen 2.5 evidence selector and MLOps audit instrumentation.

> Research prototype based on simulated engines. Not an operational digital twin or certified aircraft maintenance system. Do not use for real maintenance scheduling, safety decisions or diagnosis.

## Highlights
- Four candidate models trained and compared: HistGradientBoosting, LSTM, GRU and Transformer.
- Engine-disjoint training, validation, calibration and official test cohorts; normalization fitted on training engines.
- Causal 30-cycle windows with left padding, using 18 retained features.
- Validation-selected GRU with CPU PyTorch inference; 100 independent test-engine endpoints.
- Fleet overview, sensor replay, RUL estimates, reference intervals and CSV export.
- Model perturbation sensitivity and descriptive sensor z-score indicators.
- Evidence-first AI Copilot with optional local Ollama/Qwen; model-derived fact IDs are checked against an allowlist. The application, not the language model, renders numerical statements.
- Persistent SQLite request audit, checkpoint SHA-256, elapsed-time statistics and telemetry shift summaries.
- Automated API, data validation, causal-window, fallback and evidence-selection tests.

## Experimental results

All errors are in cycles; lower is better.

| Model | Validation RMSE | Independent test RMSE | Test MAE |
|---|---:|---:|---:|
| GRU (deployed) | 24.31 | 28.18 | 20.74 |
| LSTM | 28.17 | 24.19 | 17.38 |
| HistGradientBoosting | 30.98 | 27.70 | 20.08 |
| Transformer | 33.37 | 26.39 | 19.81 |

The GRU was selected using validation RMSE, not test performance. LSTM had better held-out test RMSE, but the test set was not used to choose the deployed model.

Cohort: 70 training, 15 validation, 15 calibration and 100 official test engines. Uncapped RUL targets. A nominal 90% split-conformal endpoint interval achieved 100/100 observed test coverage, with mean interval width 168.03 cycles. Wide intervals and small calibration size limit usefulness; intermediate-cycle coverage was not established.

## Architecture

```mermaid
flowchart LR
    A[C-MAPSS FD001 telemetry] --> B[Validation and training-fitted scaling]
    B --> C[Causal 30-cycle windows]
    C --> D[GRU inference]
    D --> E[RUL and reference interval]
    D --> F[Feature perturbation]
    B --> G[Sensor deviation summary]
    E --> H[Deterministic evidence]
    F --> H
    G --> H
    H --> I[Optional Qwen evidence selection]
    I --> J[Allowlisted fact rendering]
    H --> K[FastAPI dashboard]
    J --> K
    D --> L[SQLite inference audit]
    L --> K
```

## Run locally

Python, CPU-compatible PyTorch, FastAPI, Uvicorn and NumPy are required. Ollama is optional.

```powershell
python -m pip install -r requirements.txt
python -m uvicorn main:app --host 127.0.0.1 --port 8002
```

Open http://127.0.0.1:8002. The private application bundle includes the trained GRU weights. If cloning a public source-only repository, reproduce the training notebook and place the generated GRU checkpoint at `artifacts/GRU.pt` before running replay.

### Telemetry and model
The raw data are not bundled. Obtain the original `test_FD001.txt` from the NASA C-MAPSS dataset:
https://data.nasa.gov/dataset/cmapss-jet-engine-simulated-data

In the original Colab session:
```python
from google.colab import files
files.download("/content/AeroTwin/data/test_FD001.txt")
```

Upload the text file in **Sensor replay**. Choose an engine, run replay and select a cycle. The parser accepts 26 numeric whitespace-separated columns and validates engine IDs and contiguous cycles. Use FD001 only.

Check reproducibility against the original exported predictions:
```powershell
python verify_checkpoint.py "C:\path\to\test_FD001.txt"
```

### Local AI highlights
Open **AI copilot**, select a report focus and optionally enable **Ollama highlights**. The default local model is `qwen2.5:3b`. Use `ollama list` to confirm the model is installed. The optional selector chooses from approved evidence entries only. Invalid responses or unavailable Ollama produce the deterministic report instead. The language model cannot introduce new numbers through the rendered highlights, although it may select less useful evidence. No autonomous decisions are made.

### Model monitoring
Run replay and refresh the monitoring page. SQLite records request status, UTC timestamps, whole-replay latency, engine/cycle identifiers, model identity and selected summaries. It does not persist raw telemetry. Mean z-score, standard deviation and proportion exceeding |z| > 3 are descriptive shift indicators, not calibrated drift alarms. No online accuracy, retraining or production deployment is claimed. During local V3 verification, the dashboard showed nine recorded requests and nine completed; this is a small smoke test, not a reliability or latency benchmark.

## Tests

```powershell
python -m pip install -r requirements-dev.txt
python -m unittest discover -s tests -v
```

Tests include invalid file handling, causal padding, original result consistency, checkpoint smoke test when PyTorch is available, replay and copilot API behavior with mocked inference, SQLite and shift monitoring, offline fallback, and rejection of fabricated fact IDs or additional model prose. In the app development environment, the PyTorch-dependent test is skipped if PyTorch is unavailable. V3 inference and Ollama were demonstrated on Windows; the constrained-selection final update needs a local rerun.

## Project structure

- `engine.py`: parsing, scaling, causal GRU inference and perturbations
- `main.py`: FastAPI routes
- `copilot.py`: deterministic reports, optional validated evidence selection
- `monitoring.py`: local audit and descriptive shift metrics
- `static/`: dashboard
- `artifacts/`: exported evaluation results and scaler/model configuration
- `notebooks/`: reproducible training experiment
- `tests/`: regression tests

## Limitations and responsible use

FD001 is simulated; no validation on real aircraft or other operating subsets. RUL priority labels are illustrative. Perturbation scores are not causal or diagnostic; standardized deviations may reflect degradation or normal variation. Endpoint uncertainty is conservative and not verified during replay. Localhost-only prototype, not hardened for multi-user public deployment. Review dataset and checkpoint redistribution terms before sharing; exclude raw data, checkpoints, runtime SQLite records, backups and secrets from the public repository.
