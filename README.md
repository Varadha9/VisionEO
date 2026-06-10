# 🛰️ VisionEO
### Multimodal Edge AI for ISRO Earth Observation Imagery
**INNOVENT-27 | Tata Technologies 4th Edition Hackathon**

> Upload a satellite image. Ask a question in plain English. Get an answer — entirely offline, on-device.

---

## Table of Contents

- [What It Does](#what-it-does)
- [How It Works](#how-it-works)
- [Architecture Overview](#architecture-overview)
- [Quick Start](#quick-start)
- [Installation Details](#installation-details)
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

The entire inference pipeline — image encoding, language model reasoning, and answer generation — runs **fully on-device**. No data ever leaves the machine during inference.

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
5. **Answer is returned** as plain English, streamed token by token or returned as a complete response.
6. **Session context** is retained — follow-up questions reference the same image and prior answers.
7. **Alert detection** runs in the background — if the answer contains keywords like `flood`, `drought`, or `fire`, an alert payload is queued for optional AWS IoT Greengrass sync.

---

## Architecture Overview

```
┌──────────────────────────────────────────────────────────────────────┐
│                         EDGE DEVICE (Local)                          │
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

### Prerequisites
- Python 3.11 or 3.13
- 8 GB RAM minimum (16 GB recommended)
- 10 GB free disk space
- Linux, macOS, or Windows (WSL2)
- No GPU required — runs fully on CPU

### 1. Clone & Create Virtual Environment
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

> **Important — CPU-only systems (no NVIDIA CUDA):**
> The default `llama-cpp-python` wheel on PyPI may be built with CUDA support.
> If you get `libcudart.so.12: cannot open shared object file` or `Illegal instruction`,
> reinstall the CPU build:
> ```bash
> pip install scikit-build-core cmake ninja
> CMAKE_ARGS="-DGGML_CUDA=OFF -DGGML_METAL=OFF" pip install llama-cpp-python==0.3.28 --no-cache-dir
> ```

### 3. Download Models
```bash
python scripts/setup.py
```
This downloads two files into `models/`:
- `Phi-3.5-3.8B-vision-instruct-Q8_0.gguf` (~3.8 GB) — the quantized LLM
- `Phi-3.5-3.8B-vision-instruct-mmproj-F16.gguf` (~622 MB) — the multimodal projector

Download takes 10–30 minutes depending on your connection. Files are from HuggingFace Hub repo `abetlen/Phi-3.5-vision-instruct-gguf`.

### 4. Configure Environment
```bash
cp configs/.env.example configs/.env
# Edit configs/.env as needed (defaults work out of the box)
```

### 5. Run
```bash
python scripts/start.py
```

Open **http://localhost:7860** in your browser.

---

## Installation Details

### Python Version
Tested on Python 3.11 and 3.13. Python 3.10 should work but is untested.

### Key Dependencies

| Package | Version | Purpose |
|---------|---------|---------|
| `llama-cpp-python` | 0.3.28 | Phi-3.5 Vision GGUF inference engine |
| `transformers` | 4.47.1 | SigLIP encoder (optional separate encoder path) |
| `fastapi` | ≥0.111.0 | REST API backend |
| `gradio` | 6.x | Web UI frontend |
| `rasterio` | ≥1.3.0 | Multi-band TIFF satellite image loading |
| `torch` | ≥2.6.0 | Tensor operations for image preprocessing |
| `python-dotenv` | ≥1.0.0 | Environment variable loading |
| `httpx` | ≥0.27.0 | HTTP client for Gradio → API calls |
| `loguru` | ≥0.7.0 | Structured logging |

### CUDA / GPU (Optional)
To enable GPU acceleration with an NVIDIA GPU:
```bash
# Install CUDA-enabled torch first
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124

# Install CUDA-enabled llama-cpp-python
pip install llama-cpp-python[cuda] --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cu124
```
Then set `N_GPU_LAYERS=35` (or higher) in `configs/.env`.

---

## Configuration

All settings are in `configs/.env`. Copy from `configs/.env.example`:

```env
# ── Model Settings ──────────────────────────────────────────
MODEL_PATH=models/Phi-3.5-3.8B-vision-instruct-Q8_0.gguf
MMPROJ_PATH=models/Phi-3.5-3.8B-vision-instruct-mmproj-F16.gguf
N_GPU_LAYERS=0          # Set to 20+ if you have an NVIDIA GPU
MAX_TOKENS=512          # Max tokens per response
TEMPERATURE=0.2         # Lower = more factual, higher = more creative
CONTEXT_WINDOW=4096     # Token context window (model supports 128k, capped for edge)

# ── Server Settings ─────────────────────────────────────────
API_HOST=0.0.0.0
API_PORT=8000
UI_PORT=7860

# ── Session Settings ─────────────────────────────────────────
SESSION_TTL_MINUTES=30      # Session expires after 30 min inactivity
MAX_TURNS_PER_SESSION=10    # Max conversation turns retained per session

# ── AWS Settings (optional, for alert sync) ──────────────────
AWS_REGION=ap-south-1
AWS_S3_BUCKET=visioneo-alerts
GREENGRASS_DEVICE_ID=visioneo-edge-001
ENABLE_CLOUD_SYNC=false     # Set to true to enable Greengrass alert publishing

# ── Logging ──────────────────────────────────────────────────
LOG_LEVEL=INFO
LOG_FILE=logs/visioneo.log
```

### Key Settings Explained

- **N_GPU_LAYERS** — Number of model layers to offload to GPU. Set to `0` for CPU-only. Set to `20`–`35` for partial GPU offload on a GPU with 8GB VRAM.
- **TEMPERATURE** — Controls response randomness. `0.1`–`0.2` is recommended for factual satellite analysis. Increase to `0.5`+ for more descriptive/creative responses.
- **CONTEXT_WINDOW** — The model was trained with 128k context but is capped at 4096 for fast edge inference. Increase if you need longer conversation histories (uses more RAM).
- **ENABLE_CLOUD_SYNC** — When `true`, answers containing alert keywords (flood, drought, fire, cyclone, deforestation, inundation) are queued and published to AWS IoT Core via Greengrass IPC when internet is available.

---

## Running the Application

### Standard Start
```bash
source venv/bin/activate
python scripts/start.py
```

`start.py` does the following:
1. Launches the FastAPI server via `uvicorn` on port 8000
2. Polls `GET /health` every 2 seconds until the API responds (model load takes ~10s)
3. Launches the Gradio UI on port 7860
4. Logs both service URLs and waits — `Ctrl+C` shuts both down cleanly

### Run API Only (headless / server use)
```bash
source venv/bin/activate
uvicorn src.backend.main:app --host 0.0.0.0 --port 8000
```

### Run UI Only (if API is already running)
```bash
source venv/bin/activate
python src/frontend/app.py
```

### Check Health
```bash
curl http://localhost:8000/health
# {"status":"ok","model_loaded":true}
```

---

## Using the UI

1. Open **http://localhost:7860**
2. Upload a satellite image (drag & drop or click) — supports TIFF, PNG, JPG up to 50MB
3. Type your question in the text box (or click an example query)
4. Click **Analyse** or press Enter
5. The answer appears in the chat panel — wait 20–40 seconds for first response on CPU
6. Ask follow-up questions — the session retains context for up to 10 turns
7. Click **🗑️ New Session** to start fresh with a new image or topic

### Tips for Better Results
- Be specific: *"How much of the agricultural land in the lower-left quadrant shows yellowing?"* works better than *"What's wrong with the crops?"*
- For flood images: ask about extent, direction, and affected infrastructure separately
- The model understands ISRO sensor terminology — you can mention Resourcesat, LISS-III, Cartosat, RISAT
- Multi-turn works best when you ask progressively deeper questions about the same image

---

## API Reference

### POST /query
Submit a satellite image and question, get a natural language answer.

**Request** — `multipart/form-data`

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `image` | file | Yes | Satellite image file (TIFF/PNG/JPG, max 50MB) |
| `question` | string | Yes | Natural language question about the image |
| `session_id` | string | No | Session ID for multi-turn context. Auto-generated if empty. |
| `stream` | bool | No | If `true`, streams tokens as `text/plain`. Default: `false`. |

**Response** — `application/json`
```json
{
  "session_id": "3f7a1c2e-...",
  "answer": "The image shows significant water inundation in the central and eastern regions..."
}
```

**Example with curl:**
```bash
curl -X POST http://localhost:8000/query \
  -F "image=@/path/to/satellite.tiff" \
  -F "question=Which areas appear to be flooded?" \
  -F "session_id=my-session-001"
```

**Example with Python:**
```python
import httpx

with open("satellite.tiff", "rb") as f:
    response = httpx.post(
        "http://localhost:8000/query",
        files={"image": ("satellite.tiff", f)},
        data={"question": "Which areas appear to be flooded?"},
        timeout=120.0,
    )
print(response.json()["answer"])
```

---

### GET /health
Check API status and model load state.

**Response:**
```json
{"status": "ok", "model_loaded": true}
```

---

### GET /history/{session_id}
Retrieve all conversation turns for a session.

**Response:**
```json
{
  "session_id": "3f7a1c2e-...",
  "turns": [
    {"role": "user", "content": "Which areas are flooded?"},
    {"role": "assistant", "content": "The central and eastern portions..."}
  ]
}
```

---

### DELETE /history/{session_id}
Clear a session's conversation history.

**Response:**
```json
{"message": "Session 3f7a1c2e-... cleared."}
```

---

## Project Structure

```
VisionEO/
│
├── src/                            # All application source code
│   ├── __init__.py
│   ├── model/                      # Core ML pipeline
│   │   ├── __init__.py
│   │   ├── image_processor.py      # TIFF/PNG/JPG loading, multi-band handling,
│   │   │                           #   resize, normalize, validate
│   │   ├── vision_encoder.py       # SigLIP so400m encoder (optional standalone path)
│   │   ├── llm_engine.py           # Phi-3.5 Vision GGUF inference via llama-cpp,
│   │   │                           #   builds OpenAI-style messages, generate + stream
│   │   ├── pipeline.py             # Orchestrates image→URI→LLM→answer, session update
│   │   └── session_manager.py      # In-memory session store, TTL expiry, turn trimming
│   ├── backend/
│   │   ├── __init__.py
│   │   └── main.py                 # FastAPI app, lifespan, /query /health /history
│   ├── frontend/
│   │   ├── __init__.py
│   │   └── app.py                  # Gradio 6.x UI, image upload, chatbot, session state
│   └── edge/
│       ├── __init__.py
│       └── greengrass_publisher.py # Alert detection, Greengrass IPC publish, flush thread
│
├── scripts/
│   ├── setup.py                    # Download GGUF models, create directories, copy .env
│   ├── start.py                    # Launch API + UI in parallel, health-wait, clean shutdown
│   └── finetune.py                 # QLoRA fine-tuning on ISRO image-QA dataset
│
├── data/
│   ├── raw/                        # Raw downloaded ISRO imagery (gitignored)
│   ├── processed/                  # Preprocessed images + qa_dataset.json
│   └── labels/                     # Image-QA JSON annotations
│
├── models/                         # GGUF model weights (gitignored, ~4.4GB total)
│   ├── Phi-3.5-3.8B-vision-instruct-Q8_0.gguf        # Main LLM (3.8GB)
│   └── Phi-3.5-3.8B-vision-instruct-mmproj-F16.gguf  # Multimodal projector (622MB)
│
├── docs/
│   ├── architecture/ARCHITECTURE.md   # Full component-level architecture
│   ├── srs/SRS.md                     # Software Requirements Specification
│   └── workflows/WORKFLOWS.md         # Step-by-step operational workflows
│
├── tests/
│   ├── __init__.py
│   └── test_core.py                # Unit tests: image processor, session manager
│
├── configs/
│   ├── .env                        # Active config (gitignored)
│   └── .env.example                # Template with all configurable variables
│
├── .gitignore
├── docker-compose.yml              # Two-service compose: visioneo-api + visioneo-ui
├── Dockerfile                      # Python 3.11-slim, GDAL, rasterio, llama-cpp
├── requirements.txt                # All Python dependencies with pinned versions
└── README.md
```

---

## Models

### Phi-3.5 Vision GGUF (Primary LLM)
- **Source:** `abetlen/Phi-3.5-vision-instruct-gguf` on HuggingFace Hub
- **File:** `Phi-3.5-3.8B-vision-instruct-Q8_0.gguf`
- **Size:** ~3.8 GB (Q8_0 quantization — high quality, runs on CPU)
- **Base model:** `microsoft/Phi-3.5-vision-128k-instruct` (3.8B parameters)
- **Capability:** Native multimodal — processes both image and text in a single pass via the mmproj projector
- **Context:** 128k tokens (capped at 4096 in edge config)
- **Runtime:** llama-cpp-python with `Llava15ChatHandler` for vision

### Multimodal Projector (mmproj)
- **File:** `Phi-3.5-3.8B-vision-instruct-mmproj-F16.gguf`
- **Size:** ~622 MB (F16 — full precision projector)
- **Role:** Projects image patch features into the LLM token embedding space, enabling the text model to "see" the image

### SigLIP Encoder (Optional Standalone Path)
- **Source:** `google/siglip-so400m-patch14-384` on HuggingFace Hub
- **Role:** Available in `vision_encoder.py` for producing standalone image embeddings (e.g., for similarity search, caching, or a separate retrieval pipeline)
- **Note:** The main inference pipeline uses the Phi-3.5 mmproj for vision — SigLIP is a separate optional component

---

## Fine-Tuning on ISRO Data

Fine-tune Phi-3 Vision on domain-specific ISRO satellite image-QA pairs to improve accuracy on Indian subcontinent imagery.

### 1. Collect Dataset
Download satellite images from:
- [ISRO Bhoonidhi Portal](https://bhoonidhi.nrsc.gov.in) — Resourcesat LISS-III/IV, Cartosat
- [ISRO MOSDAC](https://mosdac.gov.in) — ocean and weather imagery
- [NASA EarthData](https://earthdata.nasa.gov) — flood and vegetation datasets
- [UC Merced Land Use](http://weegee.vision.ucmerced.edu/datasets/landuse.html) — 21-class aerial dataset for general fine-tuning

### 2. Label the Dataset
Follow the JSON schema defined in [docs/srs/SRS.md](docs/srs/SRS.md#61-training-dataset-schema):
```json
{
  "image_id": "RESOURCESAT_20240615_001",
  "image_path": "data/raw/resourcesat_20240615_001.tiff",
  "source": "ISRO Bhoonidhi",
  "category": "flood_inundation",
  "qa_pairs": [
    {
      "question": "Which districts appear to be flooded in this image?",
      "answer": "The image shows significant water inundation over the low-lying regions in the central and eastern portions, consistent with flood conditions across approximately 3 districts."
    }
  ]
}
```

Target at least 500 labelled image-QA pairs across all 5 categories (flood, crop, urban, forest, water).

### 3. Save Dataset
```bash
# Single JSON array of all records
data/processed/qa_dataset.json
```

### 4. Run Fine-Tuning
```bash
python scripts/finetune.py --dataset data/processed/qa_dataset.json --epochs 3
```

Fine-tuning requires a **16GB GPU** (e.g., Google Colab A100). It uses QLoRA (4-bit BitsAndBytes + LoRA adapters, r=16, alpha=32) via HuggingFace PEFT.

### 5. Quantize to GGUF
After fine-tuning, merge the LoRA adapter and convert to GGUF:
```bash
# Merge adapter into base model (HuggingFace format)
# Then convert using llama.cpp tools:
python llama.cpp/convert_hf_to_gguf.py models/phi3-vision-isro-finetuned/merged \
  --outfile models/phi3-vision-isro-finetuned-Q4_K_M.gguf \
  --outtype q4_k_m
```

Update `MODEL_PATH` in `configs/.env` to point to the new GGUF file.

---

## Running Tests

```bash
source venv/bin/activate
pytest tests/ -v
```

Current test coverage:
- `test_validate_image_bytes_valid_png` — valid PNG passes validation
- `test_validate_image_bytes_too_large` — files over 50MB rejected
- `test_validate_image_bytes_invalid` — corrupt/non-image bytes rejected
- `test_load_image_from_bytes` — PNG bytes load as RGB PIL image
- `test_session_create_and_history` — session creation and turn retrieval
- `test_session_max_turns_trimming` — conversation trimmed at max_turns boundary
- `test_session_clear` — session cleared and returns empty history
- `test_unknown_session_returns_empty` — unknown session ID returns `[]`

All 8 tests pass on Python 3.13.

---

## Docker Deployment

### Build & Run
```bash
docker-compose up --build
```

This starts two containers:
- `visioneo-api` — FastAPI + model inference on port 8000
- `visioneo-ui` — Gradio web UI on port 7860

### Important: Model Weights
Model files are mounted as a volume, not baked into the image (they're 4.4 GB). Ensure `models/` directory contains both GGUF files before running Docker.

### docker-compose.yml Summary
```yaml
services:
  visioneo-api:
    ports: ["8000:8000"]
    volumes:
      - ./models:/app/models      # Mount pre-downloaded GGUF files
      - ./configs:/app/configs    # Mount .env config
      - ./logs:/app/logs          # Persist logs
      - ./data:/app/data          # Mount data directory
    env_file: configs/.env
    command: uvicorn src.backend.main:app --host 0.0.0.0 --port 8000

  visioneo-ui:
    ports: ["7860:7860"]
    depends_on: [visioneo-api]
    command: python src/frontend/app.py
```

### CPU in Docker
The Dockerfile installs CPU-only llama-cpp-python. If you need GPU in Docker, modify the Dockerfile to use an NVIDIA CUDA base image and install the CUDA wheel of llama-cpp-python.

---

## AWS IoT Greengrass Integration

VisionEO includes an optional background alert publisher that syncs high-severity analysis results to AWS IoT Core when internet connectivity is available.

### How It Works
1. After each inference, the pipeline checks if the answer contains alert keywords: `flood`, `inundation`, `drought`, `fire`, `deforestation`, `cyclone`
2. If detected, the alert payload is added to an in-memory queue
3. A background thread (runs every 30 seconds) checks for internet connectivity
4. When online, it connects via Greengrass IPC and publishes to the IoT topic

### Alert Payload Format
```json
{
  "alert_id": "3f7a1c2e-1717999999",
  "device_id": "visioneo-edge-001",
  "timestamp": "2026-06-10T14:52:57+00:00",
  "image_id": "upload_filename.tiff",
  "question": "Are there signs of flooding?",
  "answer": "Yes, significant flood inundation is visible...",
  "alert_level": "HIGH"
}
```

### Setup
1. Install and configure AWS IoT Greengrass v2 on the edge device
2. Set the following in `configs/.env`:
```env
ENABLE_CLOUD_SYNC=true
GREENGRASS_DEVICE_ID=your-device-id
AWS_REGION=ap-south-1
AWS_S3_BUCKET=your-alert-bucket
```
3. Cloud sync runs silently in the background — it never blocks or slows inference

---

## Tech Stack

| Component | Technology | Version | Notes |
|-----------|-----------|---------|-------|
| LLM | Microsoft Phi-3.5 Vision | 3.8B params | GGUF Q8_0, native multimodal |
| Vision Integration | llama-cpp mmproj | F16 | Projects image into LLM token space |
| Vision Encoder (optional) | Google SigLIP so400m-patch14-384 | — | Standalone embeddings |
| LLM Runtime | llama-cpp-python | 0.3.28 | CPU inference, AVX2 optimised |
| Fine-tuning | QLoRA via HuggingFace PEFT | 0.13.2 | LoRA r=16, 4-bit BnB |
| Backend | FastAPI + Uvicorn | ≥0.111.0 | Async REST, multipart upload |
| Frontend | Gradio | 6.x | Chat UI, image upload, session state |
| Image I/O | rasterio + Pillow | ≥1.3.0 | Multi-band TIFF, RGB conversion |
| Edge Cloud | AWS IoT Greengrass v2 | — | Non-blocking alert sync |
| Containerization | Docker + Compose | — | Reproducible deployment |
| Logging | loguru | ≥0.7.0 | Structured, file + console |

---

## Hardware Requirements

| | Minimum | Recommended | Notes |
|-|---------|-------------|-------|
| RAM | 8 GB | 16 GB | Model loads ~5 GB into RAM |
| CPU | 4-core | 8-core (AMD/Intel) | More cores = faster inference |
| Storage | 10 GB free | 20 GB free | Models take 4.4 GB |
| GPU | Not required | NVIDIA 8 GB VRAM | Optional: set N_GPU_LAYERS=20+ |
| OS | Ubuntu 20.04 / macOS 12 / WSL2 | Ubuntu 22.04 | Tested on Kali Linux (Ryzen 4800HS) |

### Inference Speed (CPU-only, Ryzen 7 4800HS, 15 threads)
- Model load time: ~10 seconds
- First token latency: ~15–20 seconds
- Full response (512 tokens): ~30–60 seconds

---

## Datasets

| Dataset | URL | License | Use in VisionEO |
|---------|-----|---------|-----------------|
| ISRO Bhoonidhi | [bhoonidhi.nrsc.gov.in](https://bhoonidhi.nrsc.gov.in) | ISRO Open Data | Primary ISRO EO imagery — Resourcesat, Cartosat |
| ISRO MOSDAC | [mosdac.gov.in](https://mosdac.gov.in) | ISRO Open Data | Weather, ocean, cyclone imagery |
| NASA EarthData | [earthdata.nasa.gov](https://earthdata.nasa.gov) | NASA Open | Flood extent, crop health datasets |
| UC Merced Land Use | [vision.ucmerced.edu](http://weegee.vision.ucmerced.edu/datasets/landuse.html) | Free for research | 21-class aerial images for fine-tuning base |
| Sentinel-2 (ESA) | [Copernicus Open Access Hub](https://scihub.copernicus.eu) | CC BY-SA 3.0 | High-res multispectral, useful augmentation |

---

## Troubleshooting

### `libcudart.so.12: cannot open shared object file`
The installed llama-cpp-python was built with CUDA support but CUDA runtime is not installed. Reinstall as CPU-only:
```bash
pip install scikit-build-core cmake ninja
CMAKE_ARGS="-DGGML_CUDA=OFF -DGGML_METAL=OFF" pip install llama-cpp-python==0.3.28 --no-cache-dir
```
Also set `N_GPU_LAYERS=0` in `configs/.env`.

### `Illegal instruction` (exit code 132)
Same root cause as above — CUDA build running without CUDA libraries. Follow the CPU reinstall above.

### `GGUF model not found` on startup
Run `python scripts/setup.py` to download the model files. Or manually place files in `models/` and verify paths in `configs/.env`.

### Gradio `bubble_full_width` or `theme` error
Ensure you're using the version from this repo — these Gradio 6 compatibility fixes are already applied.

### API returns 503 immediately after start
The model is still loading. The `/health` endpoint returns `model_loaded: false` during startup. Wait for `LLM engine ready.` in the terminal before sending queries.

### Very slow inference
- Ensure you're running with the venv activated (uses optimised numpy/torch)
- Check thread count in logs — should be `threads=N-1` where N is your CPU core count
- Q8_0 is a high-quality but large quant. For faster inference, switch to Q4_K_M (~2.2 GB) when a GGUF for that quant level is available from the source repo.

---

## Team

Built for **INNOVENT-27** — Tata Technologies 4th Edition Hackathon
Theme: **AI at the Edge** | Category: **Aerospace**

---

## License

MIT License — open-source, free to use, modify, and extend.
