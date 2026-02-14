<p align="center">
  <h1 align="center">🩺 Lifeline Orchestrator</h1>
  <p align="center">
    <strong>Multi-Modal AI System for Fetal Heart Rate (CTG) Risk Classification</strong>
  </p>
  <p align="center">
    <a href="#quickstart">Quickstart</a> · <a href="#architecture">Architecture</a> · <a href="#agents">Agents</a> · <a href="#results">Results</a> · <a href="#dashboard">Dashboard</a>
  </p>
</p>

---

## Overview

**Lifeline Orchestrator** is an end-to-end multi-modal machine learning system that classifies fetal health risk from Cardiotocography (CTG) recordings. It fuses predictions from three independent AI agents — **tabular**, **vision**, and **audio** — through a learned stacking meta-classifier and provides clinically actionable triage recommendations via a reinforcement learning escalation policy.

The system classifies each CTG record into one of three classes:

| Class | Label | Description |
|:-----:|:-----:|:------------|
| 0 | **Normal** | Healthy fetal heart rate pattern |
| 1 | **Suspect** | Requires monitoring and potential review |
| 2 | **Pathologic** | High-risk — immediate clinical attention needed |

> **Why multi-modal?** A single model can be fooled. By converting the same tabular data into three fundamentally different representations (numeric features, strip images, audio waveforms) and fusing their predictions, the system achieves higher accuracy and calibrated uncertainty — critical for patient safety.

---

## Key Features

- **Three independent classification agents** operating on numeric, visual, and audio representations of CTG data
- **Synthetic data augmentation** with domain-aware jittering for the minority pathologic class
- **Dual fusion strategies** — weighted averaging (baseline) and learned stacking meta-classifier
- **Calibrated probabilities** via isotonic regression and sigmoid calibration
- **RL-based triage** with configurable escalation profiles (conservative, original, aggressive)
- **Interactive Streamlit dashboard** for non-technical users with metric explanations, confusion matrices, and per-case inspection
- **Quality control pipeline** with outlier capping, imputation, and schema validation

---

## Tech Stack

| Layer | Technologies |
|:------|:-------------|
| **Tabular ML** | LightGBM, XGBoost, scikit-learn, imbalanced-learn (SMOTE-Tomek) |
| **Vision CNN** | PyTorch (custom `ImprovedCTGNet` with attention mechanism) |
| **Audio CNN** | PyTorch (1D CNN + feature fusion `AdvancedAudioNet`) |
| **Fusion** | Logistic Regression CV with calibration (scikit-learn) |
| **RL** | Custom Q-learning with epsilon-greedy exploration |
| **Dashboard** | Streamlit |
| **Data** | pandas, NumPy, openpyxl, SciPy |

---

<a id="quickstart"></a>
## Quickstart

### 1. Clone and set up

```bash
git clone https://github.com/<your-username>/lifeline-orchestrator.git
cd lifeline-orchestrator

python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS/Linux
source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Obtain the dataset

The system uses the [UCI Cardiotocography dataset](https://archive.ics.uci.edu/dataset/193/cardiotocography). You can download it automatically:

```bash
python make_ctg_excel.py
```

This places `ctg.xlsx` in the `data/` directory.

### 3. Run the CLI pipeline

```bash
# Default (standard mode, original RL profile)
python main.py

# High-performance mode (slower, more accurate)
python main.py --vision-mode high --audio-mode high --numerics-mode high

# Conservative RL (fewer false alarms)
python main.py --rl-profile conservative

# Aggressive RL (maximise pathologic recall)
python main.py --rl-profile aggressive
```

### 4. Launch the interactive dashboard

```bash
streamlit run interface/app.py
```

Opens a browser at `http://localhost:8501` with full controls for model modes, data sampling, fusion comparison, and per-case inspection.

---

<a id="architecture"></a>
## System Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                    CTG Excel Dataset                        │
│                  (UCI Cardiotocography)                      │
└────────────────────────┬────────────────────────────────────┘
                         │
                         ▼
              ┌─────────────────────┐
              │  Ingestion & QC     │
              │  Agent              │
              │  ─────────────────  │
              │  • Schema validation│
              │  • Outlier capping  │
              │  • Median imputation│
              │  • Label remapping  │
              └────────┬────────────┘
                       │
          ┌────────────┼────────────┐
          ▼            ▼            ▼
   ┌────────────┐┌────────────┐┌────────────┐
   │  Numerics  ││   Vision   ││   Audio    │
   │   Agent    ││   Agent    ││   Agent    │
   │ ────────── ││ ────────── ││ ────────── │
   │ LightGBM + ││ CTG strip  ││ FHR audio  │
   │ XGBoost    ││ images →   ││ waveforms →│
   │ ensemble   ││ CNN+Attn   ││ 1D CNN +   │
   │ + SMOTE    ││            ││ features   │
   └─────┬──────┘└─────┬──────┘└─────┬──────┘
         │             │             │
         ▼             ▼             ▼
   ┌──────────────────────────────────────┐
   │        Fusion Arbiter                │
   │  ──────────────────────────────────  │
   │  Weighted avg (baseline)             │
   │  Stacking meta-classifier (learned)  │
   │  + Calibration + Uncertainty         │
   └──────────────────┬───────────────────┘
                      │
                      ▼
         ┌─────────────────────────┐
         │   RL Escalation Agent   │
         │  ─────────────────────  │
         │  Q-learning policy      │
         │  → OBSERVE / REVIEW /   │
         │    ESCALATE             │
         └─────────────────────────┘
```

---

<a id="agents"></a>
## Agent Details

### Numerics Agent (`agents/numerics.py`)

The tabular classifier blends **LightGBM** and **XGBoost** gradient boosting models:

- **Synthetic augmentation**: Generates realistic pathologic cases by jittering decelerations, variability, and baseline heart rate
- **Class balancing**: SMOTE-Tomek resampling to address the severe class imbalance (~78% Normal, 14% Suspect, 8% Pathologic)
- **Calibration**: Isotonic regression on blended predictions for well-formed probabilities
- **Two modes**: `standard` (200 LightGBM rounds, 300 XGBoost estimators) and `high` (400/500 respectively with deeper trees)

### Vision Agent (`agents/vision.py`)

Converts each CTG record into a **3-channel strip image** (128×256 pixels):

| Channel | Content |
|:-------:|:--------|
| 0 (Red) | Fetal heart rate trace |
| 1 (Green) | Uterine contraction trace |
| 2 (Blue) | Deceleration zone mask |

The image is classified by `ImprovedCTGNet`, a custom CNN with:
- 3 convolutional blocks with batch normalization
- **Squeeze-and-excitation attention** mechanism to focus on pathological regions
- Adaptive pooling → fully-connected classifier
- Data augmentation: noise injection + horizontal shifts for pathologic cases
- Cosine annealing learning rate schedule

### Audio Agent (`agents/audio.py`)

Synthesises a physiologically realistic **FHR audio waveform** per record:

- **Lub-dub heartbeat** (S1 at 50 Hz, S2 at 70 Hz with exponential decay)
- **Variability modulation** creating slight rhythmic irregularity (healthy indicator)
- **Deceleration patterns** as amplitude drops with frequency-swept swoosh artifacts
- **18 extracted features**: spectral centroid, bandwidth, zero-crossing rate, RMS energy, rhythm regularity, and 13 pseudo-MFCCs

Classification uses `AdvancedAudioNet`, a **hybrid 1D CNN + feature fusion** network that processes raw audio and engineered features in parallel branches before combining them.

### Fusion Arbiter (`agents/fusion.py`)

Two fusion strategies are compared:

| Strategy | Method | Strengths |
|:---------|:-------|:----------|
| **Weighted** | Performance-proportional averaging of agent probabilities | Simple, interpretable |
| **Stacking** | `LogisticRegressionCV` meta-classifier on concatenated probabilities + entropy + disagreement features | Learns optimal agent combinations; calibrated via sigmoid CV |

Both strategies produce **uncertainty** (normalised entropy) and **disagreement** (fraction of agents not agreeing on argmax) scores per prediction.

### RL Escalation Agent (`agents/rl.py`)

A tabular **Q-learning** agent that maps `(risk_class, confidence, uncertainty_bin)` states to one of three actions:

| Action | Meaning |
|:-------|:--------|
| `OBSERVE` | Continue routine monitoring |
| `REVIEW` | Flag for senior clinician review |
| `ESCALATE` | Immediate clinical intervention |

Three reward profiles shape behaviour:

| Profile | Missed pathologic penalty | False alarm penalty | Character |
|:--------|:-------------------------:|:-------------------:|:----------|
| **Aggressive** | −20 | −3 | Catches more pathologic cases |
| **Original** | −15 | −5 | Balanced trade-off |
| **Conservative** | −10 | −10 | Fewer unnecessary escalations |

The Q-table is persisted to `outputs/rl_q_table.npy` and improves over successive runs.

---

<a id="results"></a>
## Results

Typical performance on the UCI CTG dataset (2,126 records, 500-row training subset in standard mode):

| Metric | Numerics | Vision | Audio | Stacking Fusion |
|:-------|:--------:|:------:|:-----:|:---------------:|
| Balanced Accuracy | ~0.88 | ~0.55 | ~0.50 | ~0.89 |
| Macro F1 | ~0.85 | ~0.45 | ~0.42 | ~0.86 |
| Pathologic Recall | ~0.82 | ~0.40 | ~0.35 | ~0.82 |

> **Note**: Vision and Audio agents operate on *synthesised* representations (not real clinical images/audio), so their standalone accuracy is lower. The fusion layer learns when to trust each agent, and multi-modal disagreement provides a valuable uncertainty signal even when individual agents are weaker.

---

<a id="dashboard"></a>
## Dashboard

The Streamlit dashboard provides:

- **Sidebar controls** — model mode selection, RL profile, data sampling slider
- **Agent metrics** — per-agent balanced accuracy, macro F1, pathologic recall
- **Fusion comparison table** — stacking vs. weighted vs. best single agent
- **Confusion matrix** — true vs. predicted class breakdown
- **RL recommendations** — triage actions for sample cases
- **Single case inspector** — probability bar chart, uncertainty, disagreement, and RL decision for any test record
- **Metric definitions** — expandable explanations for non-technical stakeholders

---

## Project Structure

```
lifeline-orchestrator/
├── main.py                 # CLI entry point for full pipeline
├── make_ctg_excel.py       # Download UCI CTG dataset
├── requirements.txt        # Python dependencies
├── __init__.py             # Top-level package exports
│
├── agents/                 # AI agent modules
│   ├── __init__.py
│   ├── ingestion_qc.py     # Data loading, validation, QC
│   ├── numerics.py         # LightGBM + XGBoost tabular classifier
│   ├── vision.py           # CTG strip image CNN with attention
│   ├── audio.py            # FHR audio 1D CNN + feature fusion
│   ├── fusion.py           # Weighted + stacking fusion arbiters
│   └── rl.py               # Q-learning escalation agent
│
├── utils/                  # Shared utilities
│   ├── __init__.py
│   ├── datasets.py         # Dataset I/O helpers
│   └── metrics.py          # Evaluation metrics + JSON export
│
├── interface/              # User interface
│   ├── __init__.py
│   └── app.py              # Streamlit dashboard
│
├── data/                   # Dataset directory
│   └── ctg.xlsx            # UCI CTG dataset (Raw Data sheet)
│
├── outputs/                # Runtime artifacts (gitignored)
├── reports/                # Generated metric reports (gitignored)
└── models/                 # Saved model checkpoints (gitignored)
```

---

## Key Technical Decisions

| Decision | Rationale |
|:---------|:----------|
| Blend LightGBM + XGBoost | Histogram-based vs. exact splitting reduces variance |
| Synthesise images/audio from tabular data | Demonstrates multi-modal architecture without requiring clinical recordings |
| SMOTE-Tomek over plain oversampling | Cleans decision boundary by removing Tomek links after oversampling |
| Isotonic calibration | Non-parametric; fits well to gradient-boosted outputs |
| Stacking with LogisticRegressionCV | Learns per-agent trust; regularisation prevents overfitting on small validation sets |
| Adaptive CV folds | `min(n_splits, min_class_count)` avoids crashes on small/imbalanced splits |
| Q-learning with discrete states | Tabular RL is interpretable and auditable — essential for clinical decision support |
| OneCycleLR with guarded stepping | Prevents `Tried to step N+1 times; total is N` runtime errors |

---

## Debugging Notes

Two runtime bugs were encountered and resolved during development:

1. **Broadcasting error in vision strip generation** — Random `start + duration` could exceed array bounds. Fixed via `_safe_add_segment()` which clips to valid indices.

2. **OneCycleLR scheduler overstep** — `drop_last=False` in DataLoader caused variable batch counts, triggering scheduler crashes. Fixed by adding `drop_last=True` and a guarded step function.

---

## Future Roadmap

- **Real clinical data**: Train on actual CTG strip printouts and Doppler audio recordings
- **Explainability**: SHAP feature attribution + Grad-CAM visual saliency maps
- **Transformer models**: Replace CNNs with Vision Transformers for strip classification
- **Continuous learning**: Online model updates as new labeled data arrives
- **Production deployment**: FastAPI + Docker serving with MLflow model versioning
- **Federated learning**: Multi-hospital training without sharing patient data

---

## Usage Examples

```bash
# Quick sanity check — data loading
python -c "from agents.ingestion_qc import IngestionQCAgent; \
df, q = IngestionQCAgent().process('data/ctg.xlsx'); \
print(f'Rows: {len(df)}, Quality: {q}')"

# Train a single agent
python -c "from agents.numerics import CTGNumericsAgent; \
from agents.ingestion_qc import IngestionQCAgent; \
df, _ = IngestionQCAgent().process('data/ctg.xlsx'); \
print(CTGNumericsAgent().train(df.head(200)))"

# Full pipeline (all modes high)
python main.py --vision-mode high --audio-mode high --numerics-mode high --rl-profile aggressive
```

---

## License

This project was developed for the Datathon 2025 competition.

## Author

**Dev Sirbhaiya** — Team TM-204
