# 🛰️ VisionEO
### Multimodal Edge AI for ISRO Earth Observation Imagery
**INNOVENT-27 | Tata Technologies 4th Edition Hackathon**

> Upload a satellite image. Ask a question in plain English. Get an answer — on-device or on Colab.

---

## Table of Contents

- [What It Does](#what-it-does)
- [How It Works](#how-it-works)
- [Architecture Overview](#architecture-overview)
- [Quick Start](#quick-start)
- [Running on Google Colab (Recommended)](#running-on-google-colab-recommended)
- [Local Installation](#local-installation)
- [Configuration](#configuration)
- [Running the Application](#running-the-application)
- [Using the UI](#using-the-ui)
- [API Reference](#api-reference)
- [Project Structure](#project-structure)
- [Models](#models)
- [Fine-Tuning on ISRO Data](#fine-tuning-on-isro-data)
- [Running Tests](#running-tests)
- [Docker Deployment](#docker-deployment)
- [AWS IoT Greengrass Integration](#aws-iot-greengrass-integration)
- [Tech Stack](#tech-stack)
- [Hardware Requirements](#hardware-requirements)
- [Datasets](#datasets)
- [Troubleshooting](#troubleshooting)
- [Team](#team)
- [License](#license)

---

## What It Does

VisionEO enables non-technical users — disaster managers, agricultural officers, urban planners, and field operatives — to query ISRO satellite imagery using plain English, without needing GIS expertise, cloud connectivity, or data scientists on-call.

The inference pipeline — image encoding, language model reasoning, and answer generation — runs **fully on-device** (local) or on **Google Colab** (T4 GPU, free). No data ever leaves the machine during inference.

**Example queries:**
- *"Which districts appear to be flooded?"*
- *"What percentage of farmland shows drought stress?"*
- *"Is there visible urban expansion in the eastern region?"*
- *"Are there signs of deforestation in the northern forest patches?"*
- *"Describe the water bodies present and estimate their coverage."*
- *"What type of land use is dominant in this image?"*

---

## How It Works

1. **User uploads** a satellite image (TIFF, PNG, or JPG) via the Gradio web UI.
2. **Image is validated** — format and size checks, multi-band TIFF handling.
3. **Image is converted** to a base64 PNG data URI for multimodal input.
4. **Phi-3.5 Vision LLM** (loaded via llama-cpp-python with mmproj) processes the image and question natively in a single multimodal inference pass.
5. **Answer is returned** as plain English, displayed in the chat panel.
6. **Session context** is retained — follow-up questions reference the same image and prior answers.
7. **Alert detection** runs in the background — if the answer contains keywords like `flood`, `drought`, or `fire`, an alert payload is queued for optional AWS IoT Greengrass sync.

---

## Architecture Overview

```
┌──────────────────────────────────────────────────────────────────────┐
│                   EDGE DEVICE / COLAB (Local)                        │
│                                                                      │
│   Browser                                                            │
│   └─▶ Gradio UI (:7860)                                              │
│           │  HTTP POST multipart/form-data                           │
│           ▼                                                          │
│       FastAPI REST Server (:8000)                                    │
│           │                                                          │
│           ├─▶ Input Validation (format, size, question)              │
│           ├─▶ Image Preprocessing (TIFF→RGB, resize, base64 URI)     │
│           ├─▶ Session Manager (conversation history lookup)          │
│           │                                                          │
│           └─▶ VisionEO Pipeline                                      │
│                   │                                                  │
│                   └─▶ LLM Engine (llama-cpp-python)                  │
│                           │  Phi-3.5 Vision GGUF Q8_0 (3.8GB)       │
│                           │  + mmproj F16 (622MB)                    │
│                           │  Multimodal: image URI + text            │
│                           ▼                                          │
│                       Natural Language Answer                        │
│                           │                                          │
│                           ├─▶ Session Manager (store turn)           │
│                           └─▶ Gradio UI (display answer)             │
│                                                                      │
│   Background Thread:                                                 │
│   └─▶ Greengrass Alert Publisher (non-blocking, optional)            │
└──────────────────────────────────────────────────────────────────────┘
                               │
                   (Optional — only when online)
                               │
                               ▼
┌──────────────────────────────────────────────────────────────────────┐
│                        AWS CLOUD (Optional)                          │
│   IoT Core ◀── Greengrass IPC ── Alert Publisher                    │
│   Topic: visioneo/alerts/{device_id}                                 │
│   S3 Bucket: visioneo-alerts (alert archive)                         │
└──────────────────────────────────────────────────────────────────────┘
```

See [docs/architecture/ARCHITECTURE.md](docs/architecture/ARCHITECTURE.md) for the full component-level breakdown.

---

## Quick Start

### Option A — Google Colab (Recommended, Free T4 GPU)

**~5 second inference, no local RAM issues, no setup.**

See [Running on Google Colab](#running-on-google-colab-recommended) below.

### Option B — Local (requires 8GB+ free RAM)

```bash
git clone https://github.com/[team]/VisionEO
cd VisionEO
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
python scripts/setup.py      # downloads models (~4.4GB)
python scripts/start.py
```

Open **http://localhost:7860**

> **RAM Warning:** The Q8_0 model needs ~5GB RAM. If your system has less than 8GB free, use Colab instead.

---

## Running on Google Colab (Recommended)

Google Colab provides a free T4 GPU (16GB VRAM) — inference takes ~5 seconds vs ~60 seconds on CPU.

### Step 1 — Open Colab
Go to [colab.research.google.com](https://colab.research.google.com)

### Step 2 — Upload the Notebook
- Click **File → Upload notebook**
- Upload `VisionEO_Colab.ipynb` from the project root

### Step 3 — Enable GPU ← Critical
- Click **Runtime → Change runtime type**
- Set Hardware accelerator to **T4 GPU**
- Click **Save**

### Step 4 — Add Your ngrok Token
In Cell 6, paste your token from [dashboard.ngrok.com/get-started/your-authtoken](https://dashboard.ngrok.com/get-started/your-authtoken):
```python
NGROK_TOKEN = "your_token_here"
```
ngrok provides a stable public URL. Without it, Gradio's built-in share link disconnects during inference.

### Step 5 — Run All Cells
Click **Runtime → Run all**

| Cell | What it does | Time |
|------|-------------|------|
| Cell 1 | Check GPU | ~5s |
| Cell 2 | Install dependencies | ~2 min |
| Cell 3 | Download models from HuggingFace (~4.4GB) | ~1-2 min |
| Cell 4 | Load core utilities | ~5s |
| Cell 5 | Load model into GPU | ~10s |
| Cell 6 | Launch Gradio + ngrok tunnel | ~5s |

### Step 6 — Get Your Link
At the bottom of Cell 6:
```
🚀 VisionEO is live at: https://xxxx.ngrok-free.app
```
Open that link. Click **"Visit Site"** on the ngrok warning page.

### Performance on Colab T4

| Metric | Local CPU (Ryzen 7 4800HS, 8GB RAM) | Colab T4 GPU |
|--------|--------------------------------------|--------------|
| Model load | ~10s (+ swap if RAM tight) | ~10s |
| Inference | 5–10 min (RAM constrained) | ~5–8 sec |
| RAM available | 3GB free (7.2GB total) | ~12GB free |

### Keeping Colab Alive
The Colab session stays active as long as the browser tab is open. If it disconnects, re-run only Cell 5 and Cell 6 (model stays cached).

---

## Local Installation

### Prerequisites
- Python 3.11 or 3.13
- **8 GB free RAM minimum** (16 GB recommended)
- 10 GB free disk space
- Linux, macOS, or Windows (WSL2)

### 1. Clone & Virtual Environment
```bash
git clone https://github.com/[team]/VisionEO
cd VisionEO
python -m venv venv
source venv/bin/activate        # Linux / macOS
# venv\Scripts\activate         # Windows WSL2
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

> **CPU-only systems (no NVIDIA CUDA):**
> The default `llama-cpp-python` wheel may be built with CUDA. If you get `libcudart.so.12: cannot open shared object file` or exit code 132:
> ```bash
> pip install scikit-build-core cmake ninja
> CMAKE_ARGS="-DGGML_CUDA=OFF -DGGML_METAL=OFF" pip install llama-cpp-python==0.3.28 --no-cache-dir
> ```

### 3. Download Models
```bash
python scripts/setup.py
```
Downloads into `models/`:
- `Phi-3.5-3.8B-vision-instruct-Q8_0.gguf` (~3.8 GB)
- `Phi-3.5-3.8B-vision-instruct-mmproj-F16.gguf` (~622 MB)

### 4. Configure Environment
```bash
cp configs/.env.example configs/.env
# Edit configs/.env as needed
```

### 5. Run
```bash
python scripts/start.py
```

---

## Configuration

All settings are in `configs/.env`:

```env
# ── Model Settings ──────────────────────────────────────────
MODEL_PATH=models/Phi-3.5-3.8B-vision-instruct-Q8_0.gguf
MMPROJ_PATH=models/Phi-3.5-3.8B-vision-instruct-mmproj-F16.gguf
N_GPU_LAYERS=0          # Set to 20+ if you have an NVIDIA GPU
MAX_TOKENS=512
TEMPERATURE=0.2
CONTEXT_WINDOW=4096

# ── Server Settings ─────────────────────────────────────────
API_HOST=0.0.0.0
API_PORT=8000
UI_PORT=7860

# ── Session Settings ─────────────────────────────────────────
SESSION_TTL_MINUTES=30
MAX_TURNS_PER_SESSION=10

# ── AWS Settings (optional) ──────────────────────────────────
AWS_REGION=ap-south-1
AWS_S3_BUCKET=visioneo-alerts
GREENGRASS_DEVICE_ID=visioneo-edge-001
ENABLE_CLOUD_SYNC=false

# ── Logging ──────────────────────────────────────────────────
LOG_LEVEL=INFO
LOG_FILE=logs/visioneo.log
```

**Key settings:**
- `N_GPU_LAYERS` — `0` for CPU-only. `20`–`35` for GPU with 8GB VRAM.
- `TEMPERATURE` — `0.1`–`0.2` for factual analysis. `0.5`+ for descriptive.
- `CONTEXT_WINDOW` — Capped at 4096 for fast edge inference. Increase for longer histories (uses more RAM).

---

## Running the Application

### Standard Start (local)
```bash
source venv/bin/activate
python scripts/start.py
```

`start.py` launches FastAPI on port 8000, waits for model load, then launches Gradio on port 7860.

### API Only
```bash
uvicorn src.backend.main:app --host 0.0.0.0 --port 8000
```

### UI Only (if API already running)
```bash
python src/frontend/app.py
```

### Health Check
```bash
curl http://localhost:8000/health
# {"status":"ok","model_loaded":true}
```

---

## Using the UI

1. Open **http://localhost:7860** (local) or your **ngrok URL** (Colab)
2. Upload a satellite image — TIFF, PNG, JPG up to 50MB
3. Type your question
4. Click **🔍 Analyse** or press Enter
5. Answer appears in ~5 seconds (Colab) or ~30–60 seconds (local CPU)
6. Ask follow-up questions — session retains context for up to 10 turns
7. Click **🗑️ New Session** to start fresh

### Tips for Better Results
- Be specific: *"How much of the agricultural land in the lower-left quadrant shows yellowing?"* works better than *"What's wrong with the crops?"*
- The model understands ISRO sensor terminology — you can mention Resourcesat, LISS-III, Cartosat, RISAT
- Multi-turn works best when you ask progressively deeper questions about the same image

---

## API Reference

### POST /query

**Request** — `multipart/form-data`

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `image` | file | Yes | Satellite image (TIFF/PNG/JPG, max 50MB) |
| `question` | string | Yes | Natural language question |
| `session_id` | string | No | Session ID for multi-turn. Auto-generated if empty. |
| `stream` | bool | No | Stream tokens as `text/plain`. Default: false. |

**Response:**
```json
{
  "session_id": "3f7a1c2e-...",
  "answer": "The image shows significant water inundation..."
}
```

**curl:**
```bash
curl -X POST http://localhost:8000/query \
  -F "image=@satellite.tiff" \
  -F "question=Which areas appear to be flooded?"
```

### GET /health
```json
{"status": "ok", "model_loaded": true}
```

### GET /history/{session_id}
Returns all conversation turns for a session.

### DELETE /history/{session_id}
Clears a session's conversation history.

---

## Project Structure

```
VisionEO/
├── src/
│   ├── model/
│   │   ├── image_processor.py   # TIFF/PNG/JPG loading, validation, RGB conversion
│   │   ├── vision_encoder.py    # SigLIP so400m encoder (optional standalone path)
│   │   ├── llm_engine.py        # Phi-3.5 Vision GGUF inference via llama-cpp
│   │   ├── pipeline.py          # Orchestrates image→URI→LLM→answer
│   │   └── session_manager.py   # In-memory session store, TTL, turn trimming
│   ├── backend/
│   │   └── main.py              # FastAPI app: /query /health /history
│   ├── frontend/
│   │   └── app.py               # Gradio 6.x UI
│   └── edge/
│       └── greengrass_publisher.py  # Alert detection, IoT publish
├── scripts/
│   ├── setup.py                 # Download GGUF models
│   ├── start.py                 # Launch API + UI in parallel
│   └── finetune.py              # QLoRA fine-tuning
├── models/                      # GGUF weights (~4.4GB, gitignored)
├── configs/
│   ├── .env                     # Active config (gitignored)
│   └── .env.example             # Template
├── docs/
│   ├── architecture/ARCHITECTURE.md
│   ├── srs/SRS.md
│   └── workflows/WORKFLOWS.md
├── tests/
│   └── test_core.py             # 8 unit tests
├── VisionEO_Colab.ipynb         # Google Colab notebook (all-in-one)
├── docker-compose.yml
├── Dockerfile
└── requirements.txt
```

---

## Models

### Phi-3.5 Vision GGUF (Primary LLM)
- **Source:** `abetlen/Phi-3.5-vision-instruct-gguf` on HuggingFace Hub
- **File:** `Phi-3.5-3.8B-vision-instruct-Q8_0.gguf` (~3.8 GB)
- **Base model:** `microsoft/Phi-3.5-vision-128k-instruct` (3.8B parameters)
- **Runtime:** llama-cpp-python with `Llava15ChatHandler`
- **Note:** Only Q8_0 and F16 quantizations are available in this repo. No Q4_K_M available.

### Multimodal Projector (mmproj)
- **File:** `Phi-3.5-3.8B-vision-instruct-mmproj-F16.gguf` (~622 MB)
- **Role:** Projects image patch features into the LLM token embedding space

### SigLIP Encoder (Optional)
- **Source:** `google/siglip-so400m-patch14-384`
- **Note:** Available in `vision_encoder.py` for standalone embeddings. Not used in the main pipeline.

---

## Fine-Tuning on ISRO Data

Fine-tune Phi-3 Vision on domain-specific ISRO satellite image-QA pairs.

### 1. Collect Dataset
- [ISRO Bhoonidhi Portal](https://bhoonidhi.nrsc.gov.in) — Resourcesat LISS-III/IV, Cartosat
- [ISRO MOSDAC](https://mosdac.gov.in) — ocean and weather imagery
- [NASA EarthData](https://earthdata.nasa.gov) — flood and vegetation datasets
- [UC Merced Land Use](http://weegee.vision.ucmerced.edu/datasets/landuse.html) — 21-class aerial dataset

### 2. Label the Dataset
```json
{
  "image_id": "RESOURCESAT_20240615_001",
  "image_path": "data/raw/resourcesat_20240615_001.tiff",
  "source": "ISRO Bhoonidhi",
  "category": "flood_inundation",
  "qa_pairs": [
    {
      "question": "Which districts appear to be flooded?",
      "answer": "The image shows significant water inundation..."
    }
  ]
}
```

### 3. Run Fine-Tuning
```bash
python scripts/finetune.py --dataset data/processed/qa_dataset.json --epochs 3
```

Requires a **16GB GPU** (e.g., Google Colab A100). Uses QLoRA (4-bit + LoRA r=16).

### 4. Quantize to GGUF
```bash
python llama.cpp/convert_hf_to_gguf.py models/phi3-vision-isro-finetuned/merged \
  --outfile models/phi3-vision-isro-finetuned-Q4_K_M.gguf \
  --outtype q4_k_m
```

---

## Running Tests

```bash
source venv/bin/activate
pytest tests/ -v
```

All 8 tests pass on Python 3.13:
- `test_validate_image_bytes_valid_png`
- `test_validate_image_bytes_too_large`
- `test_validate_image_bytes_invalid`
- `test_load_image_from_bytes`
- `test_session_create_and_history`
- `test_session_max_turns_trimming`
- `test_session_clear`
- `test_unknown_session_returns_empty`

---

## Docker Deployment

```bash
docker-compose up --build
```

Two containers:
- `visioneo-api` — FastAPI + model inference on port 8000
- `visioneo-ui` — Gradio web UI on port 7860

**Important:** Pre-download models into `models/` before running Docker — they are mounted as a volume, not baked into the image.

---

## AWS IoT Greengrass Integration

Optional background alert publisher. Syncs high-severity results to AWS IoT Core when internet is available.

### Alert Keywords
`flood`, `inundation`, `drought`, `fire`, `deforestation`, `cyclone`

### Alert Payload
```json
{
  "alert_id": "3f7a1c2e-1717999999",
  "device_id": "visioneo-edge-001",
  "timestamp": "2026-06-10T14:52:57+00:00",
  "image_id": "satellite.tiff",
  "question": "Are there signs of flooding?",
  "answer": "Yes, significant flood inundation is visible...",
  "alert_level": "HIGH"
}
```

### Setup
```env
ENABLE_CLOUD_SYNC=true
GREENGRASS_DEVICE_ID=your-device-id
AWS_REGION=ap-south-1
```

---

## Tech Stack

| Component | Technology | Version |
|-----------|-----------|---------|
| LLM | Microsoft Phi-3.5 Vision | 3.8B params, GGUF Q8_0 |
| Vision Integration | llama-cpp mmproj | F16 |
| Vision Encoder (optional) | Google SigLIP so400m-patch14-384 | — |
| LLM Runtime | llama-cpp-python | 0.3.28 |
| Fine-tuning | QLoRA via HuggingFace PEFT | 0.13.2 |
| Backend | FastAPI + Uvicorn | ≥0.111.0 |
| Frontend | Gradio | 6.x |
| Image I/O | rasterio + Pillow | ≥1.3.0 |
| Edge Cloud | AWS IoT Greengrass v2 | — |
| Colab Tunnel | pyngrok | latest |
| Logging | loguru | ≥0.7.0 |

---

## Hardware Requirements

| | Minimum | Recommended |
|-|---------|-------------|
| RAM | **8 GB free** | 16 GB | 
| CPU | 4-core | 8-core (AMD/Intel) |
| Storage | 10 GB free | 20 GB free |
| GPU | Not required (use Colab) | NVIDIA 8 GB VRAM |
| OS | Ubuntu 20.04 / macOS 12 / WSL2 | Ubuntu 22.04 |

> **RAM note:** The Q8_0 model loads ~5GB into RAM. On systems with less than 8GB free, the OS will swap heavily, making inference take 5–10 minutes. Use Google Colab in that case.

### Inference Speed

| Environment | Model Load | First Response |
|-------------|-----------|---------------|
| Colab T4 GPU | ~10s | ~5–8s |
| Ryzen 7 4800HS, 16GB free RAM | ~10s | ~30–60s |
| Ryzen 7 4800HS, 3GB free RAM | ~10s (swaps) | 5–10 min |

---

## Datasets

| Dataset | URL | Use |
|---------|-----|-----|
| ISRO Bhoonidhi | [bhoonidhi.nrsc.gov.in](https://bhoonidhi.nrsc.gov.in) | Primary ISRO EO imagery |
| ISRO MOSDAC | [mosdac.gov.in](https://mosdac.gov.in) | Weather, ocean, cyclone |
| NASA EarthData | [earthdata.nasa.gov](https://earthdata.nasa.gov) | Flood, crop health |
| UC Merced Land Use | [vision.ucmerced.edu](http://weegee.vision.ucmerced.edu/datasets/landuse.html) | 21-class aerial fine-tuning |
| Sentinel-2 (ESA) | [Copernicus Hub](https://scihub.copernicus.eu) | High-res multispectral |

---

## Troubleshooting

### Gradio "Broken Connection" on Colab
Gradio's built-in `share=True` tunnel times out during inference. **Fix:** Use ngrok — see [Running on Google Colab](#running-on-google-colab-recommended). Set `NGROK_TOKEN` in Cell 6.

### Very Slow Inference (Local)
The model needs ~5GB RAM. If your system has less than 8GB free, it swaps to disk. **Fix:** Close other applications to free RAM, or use Colab.

### `libcudart.so.12: cannot open shared object file`
CUDA build of llama-cpp-python on a CPU system. **Fix:**
```bash
pip install scikit-build-core cmake ninja
CMAKE_ARGS="-DGGML_CUDA=OFF -DGGML_METAL=OFF" pip install llama-cpp-python==0.3.28 --no-cache-dir
```

### `Illegal instruction` (exit code 132)
Same cause as above. Follow the CPU reinstall above.

### `GGUF model not found`
Run `python scripts/setup.py` to download model files.

### API returns 503 immediately after start
Model is still loading. Wait for `LLM engine ready.` in terminal before sending queries.

### Port already in use
```bash
# Kill processes on ports 8000 and 7860:
fuser -k 8000/tcp 7860/tcp
```

---

## Team

Built for **INNOVENT-27** — Tata Technologies 4th Edition Hackathon
Theme: **AI at the Edge** | Category: **Aerospace**

---

## License

MIT License — open-source, free to use, modify, and extend.
