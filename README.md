# German Legal AI-Text Detection

Character-level and transformer-based detection of AI-generated German legal text. Trained on 2.2M sentences from federal statutes, court decisions, and parliamentary records across 7 human sources, with AI text from 6 LLMs (Qwen, Gemma, Mistral, Phi-4). Logistic Regression (char n-grams) achieves **0.9962 AUROC** and **99.5% precision at 0.4% FPR** — outperforming all transformers. A cascading ensemble (LR + GBERT) achieves **97.1% recall**. Full paper [docs/theory.md](docs/theory.md).

---

## Quick Start

```bash
# Install
git clone https://github.com/siddhantdalvi3/german-legal-ai-detection.git
cd german-legal-ai-detection
uv sync
uv run python -m spacy download de_core_news_sm

# Train & evaluate (LR + RF — skip GBERT, needs CUDA)
uv run python src/main.py --preprocess --fobbe --legal-commons --rii
uv run python src/main.py --train --lr --rf
uv run python src/main.py --evaluate

# Predict
uv run python src/main.py --predict --text "Die Deutsche Bundesbank wird ermächtigt..."
```

---

## Table of Contents

- [Project Structure](#project-structure)
- [Pipeline Overview](#pipeline-overview)
- [Setup](#setup)
- [Usage](#usage)
  - [Data Mining](#1-data-mining)
  - [AI Generation](#2-ai-generation)
  - [Preprocessing](#3-preprocessing)
  - [Training](#4-training)
  - [Evaluation](#5-evaluation)
  - [Inference](#6-inference)
- [Results](#results)
- [Hardware Notes](#hardware-notes)
- [Configuration](#configuration)
- [Development](#development)
- [Docs](#docs)

---

## Project Structure

```
├── pyproject.toml                   # Dependencies (uv)
├── src/
│   ├── main.py                      # Pipeline orchestrator + CLI entry point
│   ├── cli.py                       # Argparse + dispatch
│   ├── config.py                    # Central configuration
│   ├── data/
│   │   ├── mine/                    # Human text source miners
│   │   │   ├── gesetze.py           #   Gesetze-im-Internet
│   │   │   ├── fobbe.py             #   Fobbe corpus (Zenodo)
│   │   │   ├── legal_commons.py     #   Legal Commons (HF)
│   │   │   ├── openlegaldata.py     #   OpenLegalData (HF)
│   │   │   ├── rii.py               #   RII (government API)
│   │   │   ├── dip_bundestag.py     #   DIP Bundestag (API)
│   │   │   ├── gesp.py              #   GESP state courts
│   │   │   └── report_sources.py    #   Data source report
│   │   ├── generate/                # AI text generation
│   │   │   └── generate.py          #   Ollama/MLX/vLLM generation
│   │   └── process/                 # Data processing
│   │       ├── preprocess.py        #   Clean, segment, deduplicate (with sentence cache)
│   │       ├── presplit_cache.py    #   spaCy pre-split for large sources
│   │       ├── extract_topics.py    #   Topic extraction for AI prompts
│   │       └── build_hard_set.py    #   Build hard test set (Wikipedia)
│   ├── models/                      # Model definitions
│   │   ├── features.py              #   TF-IDF + statistical features
│   │   ├── baseline.py              #   Logistic Regression + RF
│   │   ├── transformer.py           #   GBERT + multi-transformer LoRA (AutoModel)
│   │   └── oneclass.py              #   OneClassSVM + IsolationForest
│   ├── train/                       # Training + evaluation
│   │   ├── train.py                 #   Training orchestrator
│   │   └── evaluate.py              #   Metrics computation + MLflow
│   ├── infer/                       # Inference + serving
│   │   ├── predict.py               #   CLI inference pipeline
│   │   └── serve.py                 #   FastAPI server
│   └── utils/                       # Shared utilities
│       ├── env.py                   #   Environment setup + stage decorator
│       ├── metrics.py               #   Shared binary/calibrated metrics
│       ├── mining.py                #   Download/cache helpers
│       └── nlp_utils.py             #   XML parsing, sentence split
├── data/                            # Raw + processed data (gitignored)
│   ├── gesetze_im_internet/         # Raw XML laws
│   ├── openlegaldata/               # HF dataset cache
│   ├── fobbe/                       # Fobbe corpus cache
│   ├── legal_commons/               # Legal Commons cache
│   ├── rii/                         # RII judgements
│   ├── dip_bundestag/               # DIP Bundestag cache
│   ├── gesp/                        # GESP state court cache
│   ├── ai_generated/                # AI-generated texts per model×temp
│   └── processed/                   # train.jsonl + test.jsonl (final dataset)
├── paper/                           # LaTeX paper + bibliography (local only)
├── docs/                            # Detailed documentation (local only)
├── checkpoints/                     # Model checkpoints (local only)
├── models/                          # Saved models (local only)
└── mlflow.db                        # MLflow experiment database (local only)
```

---

## Pipeline Overview

```
┌─────────────────┐     ┌────────────────┐     ┌───────────────┐
│  Data Mining    │ ──→ │ Preprocessing  │ ──→ │   Training    │
│  (7 sources)    │     │ (spaCy + dedup)│     │ (LR, RF, BERT)│
└─────────────────┘     └────────────────┘     └───────┬───────┘
       ↓                                               ↓
  17 GB raw text                              mlflow.db (metrics)
       ↓                                               ↓
┌─────────────────┐                          ┌───────────────┐
 │  AI Generation  │                          │  Evaluation   │
 │  (6 models)     │                          │ (threshold    │
 │  ~346K texts    │                          │  sweep, ROC)  │
└─────────────────┘                          └───────┬───────┘
                                                     ↓
                                              ┌──────────────┐
                                              │  Inference   │
                                              │  CLI + API   │
                                              └──────────────┘
```

Each step is idempotent — re-running skips already-completed stages.

See `docs/architecture.md` (local only) for detailed data flow and design decisions.

---

## Setup

### Prerequisites

- **Python 3.12+** (tested on 3.14)
- **uv** (package manager) — `pip install uv` or `brew install uv`
- **~55 GB free disk** for full dataset
- **GPU recommended** for AI generation

### Install

```bash
git clone https://github.com/siddhantdalvi3/german-legal-ai-detection.git
cd german-legal-ai-detection
uv sync
uv run python -m spacy download de_core_news_sm
```

### Environment Variables

| Variable | Default | Description |
|---|---|---|
| `HF_TOKEN` | — | HuggingFace token for OpenLegalData (required for `--openlegaldata`) |

---

## Usage

### 1. Data Mining

Download human German legal text from 7 public sources:

```bash
# All sources (recommended)
uv run python src/main.py --mine --fobbe --legal-commons --rii --dip --gesp

# OpenLegalData (requires HF login + terms acceptance)
uv run python src/main.py --mine --openlegaldata

# Selective: just laws + courts
uv run python src/main.py --mine --fobbe --legal-commons --rii

# Selective: specific Fobbe datasets (bverwg, bpatg, bgh_strafsachen)
uv run python src/main.py --mine --fobbe bverwg bpatg
```

Each source is cached locally — re-running skips completed downloads.

Sources:
| Source | Type | License | Size |
|---|---|---|---|
| Gesetze-im-Internet | Federal laws | Public domain | 6,119 XMLs |
| OpenLegalData | Court decisions | ODbL | 423,941 docs |
| Fobbe Corpus | Court decisions | CC0 | 94,583 paragraphs |
| └ `bverwg` | Bundesverwaltungsgericht | CC0 | ~27,200 decisions |
| └ `bpatg` | Bundespatentgericht | CC0 | ~30,700 decisions |
| └ `bgh_strafsachen` | BGH criminal (1950–1999) | CC0 | ~36,000+ decisions |
| Legal Commons | Court decisions | CC0/ODbL | 445,572 paragraphs |
| RII | Court decisions | Public domain | 4,989 judgements |
| DIP Bundestag | Parliamentary docs | Public domain | ~8,880 docs |
| GESP | State court decisions | Public domain | All 16 states |

Use `--gesp-all` to download all files from all states (no per-state cap).

### 2. AI Generation

Generate AI German legal text using vLLM (recommended for GPUs) or Ollama (CPU fallback):

```bash
# Generate with specific models
uv run python src/main.py --generate --models qwen2.5 --temps 0.3 0.7
uv run python src/main.py --generate --models mistral --temps 0.3 0.7
uv run python src/main.py --generate --models gemma4 --temps 0.3
uv run python src/main.py --generate --models gemma4 --temps 0.7

# List available models
uv run python src/main.py --list-models
```

**Generation is checkpointed** — each model×temperature combination saves to `data/ai_generated/{model}__temp_{temp}.jsonl`. Re-running a combination skips completed files.

**Current corpus:** ~346K texts across 6 models (Gemma 3 12B, Gemma 4 12B, Qwen 2.5 14B, Qwen 2.5 7B, Mistral 7B, Phi-4 14B) at temperatures 0.3 and 0.7. Generated on a Runpod H100 GPU (80 GB) using vLLM.

> **Generation evolution:** The pipeline evolved through 5 stages as we addressed hardware constraints:
> 1. **Mac (Ollama)** — CPU/MPS too slow for production; only viable for prototyping
> 2. **Mac (MLX + Ollama)** — MLX gave 2–3× speedup for Mistral, but limited model coverage and 18 GB shared memory still constrained us
> 3. **RTX 4080 (Ollama)** — CUDA made inference 5–10× faster than MPS, but 16 GB VRAM required multi-night scheduling (one model at a time)
> 4. **Runpod H100 (Ollama)** — 80 GB VRAM unlocked all models concurrently; Ollama left throughput on the table (no PagedAttention, no continuous batching)
> 5. **Runpod H100 (vLLM)** — vLLM's PagedAttention and continuous batching gave 2–5× more tokens/sec than Ollama on the same hardware; final and most efficient setup

See `docs/setup_cuda_systems.md` (local only).

### 3. Preprocessing

Build the train/test dataset from mined human and AI texts:

```bash
uv run python src/main.py --preprocess --fobbe --legal-commons --rii
```

Specify `--openlegaldata`, `--dip`, `--gesp` to include additional sources. Use `--force-rebuild` to skip the sentence cache and regenerate from scratch.

**Pipeline:**
1. Load all sources (paragraph-level)
2. Downsample majority class to 1:1 ratio
3. Deduplicate (exact + near-duplicate)
4. Sentence-split with spaCy `de_core_news_sm` sentencizer
5. Shuffle and split 90/10 → `train.jsonl` / `test.jsonl`

**Output:** ~2.2M train sentences + ~248K test sentences in `data/processed/`.

**Sentence cache:** After the first run, `data/processed/sentences_cache.jsonl` saves the sentence-split result. Subsequent `--preprocess` runs load from cache and skip extraction/dedup/splitting. Use `--force-rebuild` to regenerate from scratch.

### 4. Training

```bash
# Train all models (LR + RF + GBERT)
uv run python src/main.py --train

# Train specific models
uv run python src/main.py --train --lr                  # Logistic Regression only
uv run python src/main.py --train --rf                  # Random Forest only
uv run python src/main.py --train --gbert               # GBERT-LoRA (default transformer)
uv run python src/main.py --train --lr --rf             # LR + RF, skip GBERT
uv run python src/main.py --train --gbert --model-name xlm-roberta    # XLM-RoBERTa
uv run python src/main.py --train --gbert --model-name german-bert   # German BERT
uv run python src/main.py --train --gbert --resume                    # Resume from checkpoint
uv run python src/main.py --train --gbert --subsample 50000          # Train on 50K sentences
```

Models:
| Model | Features | Training Time | Notes |
|---|---|---|---|
| Logistic Regression | TF-IDF char n-grams (2-5) | ~5 min | Best accuracy |
| Random Forest | TF-IDF char n-grams (2-5) | ~3 h | Lower FPR, lower recall |
| GBERT-LoRA | `deepset/gbert-base` + LoRA | ~5h (A40) | SOTA comparison |
| XLM-RoBERTa | `xlm-roberta-base` + LoRA | ~6h (A40) | Multilingual baseline |
| German BERT | `dbmdz/bert-base-german-cased` + LoRA | ~5h (A40) | German-only baseline |

**Transformer models** require a CUDA GPU (NVIDIA). Training on MPS is ~100× slower.

Default transformer model is GBERT. Use `--model-name` to switch between models: `gbert`, `german-bert`, `xlm-roberta` (registered in `AVAILABLE_TRANSFORMER_MODELS` in `config.py`).

Also includes **one-class anomaly detection** models (One-Class SVM, Isolation Forest) trained on human texts only, with AI texts used for validation. Run with `--one-class` flag. These were not used in the paper results.

All experiments logged to `mlflow.db` (SQLite). View with `sqlite3 mlflow.db "SELECT * FROM metrics;"`.

### 5. Evaluation

```bash
# Evaluate all trained models on test set
uv run python src/main.py --evaluate

# Leave-one-family-out cross-validation
uv run python src/main.py --cross-validate
```

Logs to MLflow: AUROC, precision/recall/F1/FPR at thresholds [0.5, 0.7, 0.8, 0.9, 0.95], calibrated precision at ≤1% FPR.

### 6. Inference

```bash
# Single text prediction
uv run python src/main.py --predict --text "Die Deutsche Bundesbank wird ermächtigt..."

# Interactive mode (type text, get prediction)
uv run python src/main.py --predict

# Batch prediction from file
uv run python src/main.py --predict --file input.txt

# Specify model
uv run python src/main.py --predict --model lr --text "..."

# Start API server
uv run python src/main.py --serve
```

---

## Results

### Test Set (248K held-out sentences)

| Model | AUROC | Recall@0.9 | FPR@0.9 | Precision@0.9 |
|-------|-------|------------|---------|---------------|
| **LR (n-grams)** | **0.9962** | 88.47% | **0.41%** | **99.53%** |
| GBERT-LoRA | 0.9920 | 90.74% | 1.57% | 98.27% |
| German BERT-LoRA | 0.9895 | 92.11% | 2.74% | 97.07% |
| XLM-R-LoRA | 0.9287 | 52.58% | 1.90% | 96.45% |

### LR Performance at Different Thresholds

| Threshold | Precision | Recall | F1 | FPR |
|---|---|---|---|---|
| 0.5 | 0.9701 | 0.9707 | 0.9704 | 0.0294 |
| 0.7 | 0.9842 | 0.9484 | 0.9660 | 0.0149 |
| 0.8 | 0.9901 | 0.9281 | 0.9581 | 0.0091 |
| **0.9** | **0.9953** | 0.8847 | 0.9367 | **0.0041** |
| 0.95 | 0.9978 | 0.8311 | 0.9068 | 0.0018 |

**Logistic Regression** is the top overall model — **0.9962 AUROC** with **99.53% precision at 0.41% FPR**. It trains in 5 minutes on CPU and beats all three transformers.

**GBERT-LoRA** (0.992 AUROC) is the best transformer, with marginally higher recall (90.7% vs 88.5%) at a higher FPR cost (1.57% vs 0.41%).

**Ensemble (LR + GBERT)** cascades both: at thresholds LR≥0.6 / GBERT≥0.95, it achieves **97.1% recall** at 2.65% FPR — recovering +6.4pp over GBERT alone.

### Per-Source False Positive Rate (LR @ 0.9)

FPR varies by legal text type. Short, formulaic texts (statutes) are flagged more often than discursive court decisions:

| Source | Type | FPR |
|---|---|---|
| GESP | State court decisions | 0.1% |
| RII | Court judgements | 0.2% |
| DIP Bundestag | Parliamentary documents | 0.4% |
| OpenLegalData | Court decisions | 0.6% |
| Legal Commons + Fobbe | Court decisions | 0.8% |
| Gesetze-im-Internet | Federal statutes | 1.5% |

Gesetze-im-Internet (statutes) has the highest FPR — their short, self-contained, definitional style resembles AI-generated text.

### Per-Model Recall (LR @ 0.9)

Detection reliability varies substantially across AI models:

| Source | Model | Recall |
|---|---|---|
| `ai_gemma4` | Gemma 4 (12B) | 98.0% |
| `ai_qwen2.5` | Qwen 2.5 (14B) | 94.7% |
| `ai_qwen2.5_7b` | Qwen 2.5 (7B, newer run) | 91.4% |
| `ai_qwen2.5-7b` | Qwen 2.5 (7B, older run) | 84.0% |
| `ai_gemma3_12b` | Gemma 3 (12B) | 70.7% |
| `ai_mistral` | Mistral | 68.1% |
| `ai_phi4` | Phi-4 (14B) | 50.8% |

Larger / newer models produce text more similar to human legal writing, evading detection more frequently. The 47-point gap between Gemma 4 (98.0%) and Phi-4 (50.8%) highlights strong cross-model variation.

---

## Hardware Notes

| Task | Recommended Hardware | Training Time |
|---|---|---|---|
| AI Generation | NVIDIA GPU 16 GB+ VRAM | ~3 days (RTX 4080) / ~6 h (H100 vLLM) |
| Preprocessing | Any (CPU) | ~10 min (cached) / ~45 min (fresh) |
| LR Training | Any (CPU) | ~5 min |
| RF Training | Any (CPU) | ~3 h |
| GBERT / XLM-R / German BERT Training | **NVIDIA GPU 16 GB+** (A40 tested) | ~5-6 h per model |
| Inference | Any | <100 ms |

- **MPS (Apple Silicon):** 5-10× slower than CUDA for GBERT. LR/RF are CPU-only.
- **CPU-only system:** Everything works except generation (requires GPU) and GBERT (impractical).

---

## Configuration

All configurable parameters in `config.py`:

| Parameter | Default | Description |
|---|---|---|
| `SPACY_MODEL` | `de_core_news_sm` | spaCy model for sentence splitting |
| `BERT_MODEL` | `deepset/gbert-base` | Default transformer model for GBERT |
| `AVAILABLE_TRANSFORMER_MODELS` | gbert, german-bert, xlm-roberta | Transformer model registry (see `config.py`) |
| `CLASSIFIER_THRESHOLDS` | [0.5, 0.7, 0.8, 0.9, 0.95] | Evaluation thresholds |
| `DEFAULT_THRESHOLD` | 0.9 | Inference threshold |
| `MAX_DATE` | 2021-12-31 | All human data must predate this |
| `TEST_SPLIT` | 0.1 | Fraction held out for testing |
| `RANDOM_SEED` | 42 | Reproducibility seed |
| `TEMPERATURES` | [0.3, 0.7] | Generation temperatures |
| `SENTENCES_PER_COMBINATION` | 10,000 | Target per model×temp |

---

## Development

```bash
# Run tests
uv run pytest tests/

# Verify imports
uv run python -c "from src.train.train import train_all; print('OK')"

# Lint
uv run ruff check .

# Type check
uv run mypy .
```

### Adding a New Source

1. Create `src/data/mine/<name>.py` with a function that writes JSONL to `data/<name>/`
2. Add config in `src/config.py` (`<NAME>_DIR = DATA_DIR / "<name>"`)
3. Add extraction function in `src/data/process/preprocess.py`
4. Register in `src/main.py` (`--<name>` argument)

### Adding a New Model

1. Add training function in `src/models/<name>.py`
2. Register in `src/train/train.py` `train_all()`
3. Add inference in `src/infer/predict.py`
4. Add CLI flag in `src/cli.py`

For transformer models specifically:
1. Add to `AVAILABLE_TRANSFORMER_MODELS` dict in `src/config.py`
2. The `--model-name` CLI arg will automatically pick it up (no code change needed)

### Experiment Tracking

All runs are logged to `mlflow.db` (SQLite backend). Query directly:

```bash
# List runs
sqlite3 mlflow.db "SELECT run_uuid, experiment_id, status FROM runs ORDER BY start_time DESC LIMIT 5;"

# Show metrics for latest run
sqlite3 mlflow.db "SELECT key, value FROM metrics WHERE run_uuid = (SELECT run_uuid FROM runs ORDER BY start_time DESC LIMIT 1);"

# Compare LR vs RF AUROC
sqlite3 mlflow.db "
SELECT e.name, m.key, m.value
FROM metrics m
JOIN runs r ON m.run_uuid = r.run_uuid
JOIN experiments e ON r.experiment_id = e.experiment_id
WHERE m.key = 'test_test_auroc'
ORDER BY m.value DESC;
"
```

---

## Troubleshooting

| Problem | Solution |
|---|---|
| `ModuleNotFoundError: spacy` | Run `uv run python -m spacy download de_core_news_sm` |
| DIP API access denied | API key is bundled in `src/data/mine/dip_bundestag.py`. If it expires, get a new one at [dip.bundestag.de](https://dip.bundestag.de) |
| `OpenLegalData` access denied | Accept terms at [huggingface.co/datasets/openlegaldata](https://huggingface.co/datasets/openlegaldata), run `huggingface-cli login` |
| `mlflow.db is locked` | Close other processes / kill stale SQLite locks: `killall sqlite3` |
| GBERT training stuck / very slow | GBERT needs CUDA (NVIDIA). Use `--lr --rf` on Mac. See [Hardware Notes](#hardware-notes). |
| `uv sync` fails | Ensure Python 3.12+ is installed (`python3 --version`). Try `uv sync --reinstall`. |
| Generation produces 0 texts | Check vLLM / Ollama server is running and model names match `--list-models` |
| Out of disk space | Dataset is ~55 GB. `rm -rf data/raw/*.jsonl` after preprocessing. |

## Docs

| Document | Description |
|---|---|---|
| `docs/architecture.md` (local) | Detailed pipeline architecture and data flow |
| `docs/dataset.md` (local) | Full source details, schemas, and composition |
| `docs/evaluation.md` (local) | Complete evaluation results and analysis |
| `docs/setup_cuda_systems.md` (local) | CUDA generation setup |
| `docs/theory.md` (local) | Extended experiment theory and design decisions |

---

## License

Code: MIT. Data: see individual source licenses (CC0, ODbL, public domain).
