# Software Requirements Specification (SRS)
## VisionEO — Multimodal Edge AI for ISRO Earth Observation
**Version:** 2.1
**Date:** June 2026
**Hackathon:** INNOVENT-27 | Tata Technologies 4th Edition
**Status:** Implemented & Tested

---

## Table of Contents

- [1. Introduction](#1-introduction)
- [2. Overall Description](#2-overall-description)
- [3. Functional Requirements](#3-functional-requirements)
- [4. Non-Functional Requirements](#4-non-functional-requirements)
- [5. System Interfaces](#5-system-interfaces)
- [6. Data Requirements](#6-data-requirements)
- [7. Assumptions & Dependencies](#7-assumptions--dependencies)
- [8. Implementation Status](#8-implementation-status)

---

## 1. Introduction

### 1.1 Purpose
This SRS defines the functional and non-functional requirements for VisionEO — an edge-deployable, multimodal AI system that enables natural language querying of ISRO satellite imagery without cloud dependency. It also supports deployment on Google Colab (T4 GPU) for environments with insufficient local RAM.

### 1.2 Scope
VisionEO accepts ISRO Earth Observation satellite images as input, processes them through a Phi-3.5 Vision LLM pipeline, and returns plain-English answers. Inference runs on-device (local) or on Google Colab. An optional background component syncs alerts to AWS IoT Core when connectivity is available.

### 1.3 Intended Audience
- Hackathon judges evaluating the system
- Developers extending or fine-tuning the pipeline
- System administrators deploying VisionEO on edge hardware
- Domain users (disaster managers, agricultural officers, urban planners)

### 1.4 Definitions

| Term | Definition |
|------|------------|
| EO | Earth Observation — satellite-based remote sensing imagery |
| LLM | Large Language Model |
| VQA | Visual Question Answering |
| Edge AI | AI inference on local hardware without cloud connectivity |
| GGUF | GPT-Generated Unified Format — quantized model file format for llama.cpp |
| mmproj | Multimodal Projector — maps visual patch embeddings into LLM token space |
| QLoRA | Quantized Low-Rank Adaptation — memory-efficient fine-tuning |
| AVX2 | Advanced Vector Extensions 2 — x86 SIMD used by llama.cpp CPU path |
| GeoTIFF | TIFF with embedded geospatial metadata |
| Session | Stateful conversation context identified by UUID4 |
| TTL | Time To Live — inactivity period before session expiry |
| ngrok | Secure tunnel service providing a stable public URL for Colab-hosted Gradio |

### 1.5 References
- ISRO Bhoonidhi Portal: [bhoonidhi.nrsc.gov.in](https://bhoonidhi.nrsc.gov.in)
- Microsoft Phi-3.5 Vision: [huggingface.co/microsoft/Phi-3.5-vision-128k-instruct](https://huggingface.co/microsoft/Phi-3.5-vision-128k-instruct)
- GGUF Source: [huggingface.co/abetlen/Phi-3.5-vision-instruct-gguf](https://huggingface.co/abetlen/Phi-3.5-vision-instruct-gguf)
- llama-cpp-python: [github.com/abetlen/llama-cpp-python](https://github.com/abetlen/llama-cpp-python)
- ngrok: [ngrok.com](https://ngrok.com)
- AWS IoT Greengrass v2: [docs.aws.amazon.com/greengrass](https://docs.aws.amazon.com/greengrass/v2/developerguide/what-is-iot-greengrass.html)

---

## 2. Overall Description

### 2.1 Product Perspective
VisionEO is a standalone edge AI application. It operates on local hardware without internet connectivity during inference. It can also run on Google Colab with a T4 GPU for environments where local RAM is insufficient (< 8GB free).

### 2.2 Product Functions

| ID | Function | Status |
|----|----------|--------|
| F-01 | Accept satellite image upload (TIFF, PNG, JPG) | ✅ Implemented |
| F-02 | Validate image format, size, integrity | ✅ Implemented |
| F-03 | Handle multi-band GeoTIFF with band extraction | ✅ Implemented |
| F-04 | Accept natural language query | ✅ Implemented |
| F-05 | Convert image to base64 data URI for LLM input | ✅ Implemented |
| F-06 | Run Phi-3.5 Vision multimodal inference | ✅ Implemented |
| F-07 | Return natural language answer | ✅ Implemented |
| F-08 | Support multi-turn conversation with context | ✅ Implemented |
| F-09 | Expire idle sessions after configurable TTL | ✅ Implemented |
| F-10 | Stream tokens progressively | ✅ Implemented |
| F-11 | Run fully offline on local hardware | ✅ Implemented |
| F-12 | Expose REST API on :8000 | ✅ Implemented |
| F-13 | Serve Gradio web UI on :7860 | ✅ Implemented |
| F-14 | Deploy on Google Colab with T4 GPU | ✅ Implemented |
| F-15 | Stable public URL via ngrok on Colab | ✅ Implemented |
| F-16 | Optionally sync alerts to AWS IoT Core | ✅ Implemented (optional) |
| F-17 | Standalone image embeddings via SigLIP | ✅ Implemented (optional) |

### 2.3 User Classes

| User Class | Description | Interface |
|------------|-------------|-----------|
| Frontline Official | Disaster manager, agricultural officer — non-technical | Gradio UI (:7860 or ngrok URL) |
| Data Scientist | Queries API directly, extends pipeline | REST API (:8000) + Python |
| System Administrator | Deploys edge hardware, manages config | Shell + configs/.env |
| Hackathon Evaluator | Reviews capabilities, tests inference | All interfaces |

### 2.4 Constraints

| Constraint | Value | Rationale |
|-----------|-------|-----------|
| Minimum free RAM (local) | 8 GB | Phi-3.5 Q8_0 loads ~5GB; OS + Python ~2GB. Use Colab if below this. |
| Only Q8_0 quantization available | ~3.8 GB | Source repo has no Q4_K_M; must self-quantize if smaller model needed |
| No external calls during inference | Strict | Data sovereignty — satellite imagery may be classified |
| Supported Python | 3.11, 3.13 | Tested; 3.10 likely works but untested |
| Supported OS | Linux, macOS 12+, WSL2, Colab | Developer + field targets |

---

## 3. Functional Requirements

### 3.1 Image Ingestion (FR-01)

- **FR-01.1** Accept TIFF, TIF, PNG, JPG, JPEG via Gradio UI and REST API.
- **FR-01.2** Reject images > 50MB with HTTP 400.
- **FR-01.3** Reject corrupt or non-image files with HTTP 400.
- **FR-01.4** Accept multi-band GeoTIFF; extract RGB bands via `ColorInterp`; fall back to bands 1/2/3.
- **FR-01.5** Normalise each band to 0–255 uint8 before processing.
- **FR-01.6** Convert all inputs to RGB PIL images before pipeline.

### 3.2 Query Processing (FR-02)

- **FR-02.1** Accept free-form English questions of arbitrary length.
- **FR-02.2** Reject empty/whitespace questions with HTTP 400.
- **FR-02.3** Retain context across turns up to `MAX_TURNS_PER_SESSION` (default: 10).
- **FR-02.4** Trim oldest turns when limit exceeded.
- **FR-02.5** Auto-generate UUID4 session ID if none provided.
- **FR-02.6** Return session ID in every `/query` response.

### 3.3 Multimodal Inference (FR-03)

- **FR-03.1** Use `Phi-3.5-3.8B-vision-instruct-Q8_0.gguf` as primary model.
- **FR-03.2** Use `Phi-3.5-3.8B-vision-instruct-mmproj-F16.gguf` for image projection.
- **FR-03.3** Pass image as base64 PNG data URI in `image_url` content block.
- **FR-03.4** Include ISRO domain-specific system prompt.
- **FR-03.5** Include prior conversation turns (text only) for multi-turn coherence.
- **FR-03.6** Cap output at `MAX_TOKENS` (default: 512).
- **FR-03.7** Use configurable temperature (default: 0.2).
- **FR-03.8** Stop at `<|end|>` and `<|user|>` tokens.
- **FR-03.9** Support token streaming when `stream=True`.
- **FR-03.10** On Colab, offload all 35 layers to T4 GPU (`n_gpu_layers=35`).

### 3.4 Session Management (FR-04)

- **FR-04.1** In-memory session store keyed by UUID4.
- **FR-04.2** Each session stores ordered `Turn` objects with `role`, `content`, `timestamp`.
- **FR-04.3** Expire sessions inactive for > `SESSION_TTL_MINUTES` (default: 30).
- **FR-04.4** Lazy expiry on `get_history()` — no background thread needed.
- **FR-04.5** Allow explicit clear via `DELETE /history/{session_id}`.
- **FR-04.6** Return `[]` for unknown/expired sessions — no error.

### 3.5 REST API (FR-05)

- **FR-05.1** `POST /query` — `multipart/form-data` with `image`, `question`, `session_id`, `stream`.
- **FR-05.2** `GET /health` — returns `{status, model_loaded}`.
- **FR-05.3** `GET /history/{session_id}` — all turns.
- **FR-05.4** `DELETE /history/{session_id}` — clear session.
- **FR-05.5** Return HTTP 503 if model not loaded.
- **FR-05.6** CORS `allow_origins=["*"]` for LAN/Colab access.

### 3.6 Web UI (FR-06)

- **FR-06.1** Gradio UI at `:7860` (local) or ngrok public URL (Colab).
- **FR-06.2** Image upload widget (TIFF, PNG, JPG).
- **FR-06.3** Text input for question.
- **FR-06.4** Chat panel with `layout="bubble"` (Gradio 6.x).
- **FR-06.5** Status box for errors.
- **FR-06.6** `🗑️ New Session` button.
- **FR-06.7** Example queries displayed.
- **FR-06.8** Question input cleared after each submission.

### 3.7 Colab Deployment (FR-07 — New)

- **FR-07.1** `VisionEO_Colab.ipynb` shall contain all code in a single self-contained notebook.
- **FR-07.2** Cell 2 shall install all dependencies including `pyngrok` and CUDA llama-cpp-python.
- **FR-07.3** Cell 3 shall download models from HuggingFace Hub.
- **FR-07.4** Cell 5 shall load model with `n_gpu_layers=35` for full T4 offload.
- **FR-07.5** Cell 6 shall launch Gradio and create a stable ngrok tunnel.
- **FR-07.6** When `NGROK_TOKEN` is set, use ngrok tunnel instead of `share=True`.
- **FR-07.7** When `NGROK_TOKEN` is empty, fall back to `share=True` with a warning.

### 3.8 Edge Deployment (FR-08)

- **FR-08.1** Run inference without internet connectivity.
- **FR-08.2** Load models from paths in `configs/.env`.
- **FR-08.3** `scripts/setup.py` downloads models and creates directories.
- **FR-08.4** `scripts/start.py` launches both services, waits for health, handles shutdown.

### 3.9 Cloud Alert Sync (FR-09)

- **FR-09.1** When `ENABLE_CLOUD_SYNC=true`, detect keywords in answers: `flood`, `inundation`, `drought`, `fire`, `deforestation`, `cyclone`.
- **FR-09.2** Queue matched alerts as JSON payloads.
- **FR-09.3** Flush to IoT Core every 30 seconds when online.
- **FR-09.4** Check internet before flushing (HEAD request to `aws.amazon.com`).
- **FR-09.5** Use `PublishToIoTCoreRequest` with `QOS.AT_LEAST_ONCE`.
- **FR-09.6** Never block inference — all operations on daemon thread.
- **FR-09.7** Silently disable if Greengrass SDK unavailable.

---

## 4. Non-Functional Requirements

### 4.1 Performance

| Metric | Requirement | Colab T4 GPU | Local CPU (16GB free) | Local CPU (3GB free) |
|--------|-------------|-------------|----------------------|----------------------|
| Model load | < 30s | ~10s | ~10s | ~10s (then swaps) |
| First token | < 30s | ~3–5s | ~15–20s | 2–5 min |
| Full response (512 tok) | < 120s | ~5–8s | ~30–60s | 5–10 min |
| API overhead | < 500ms | < 100ms | < 100ms | < 100ms |

### 4.2 Reliability

- Handle malformed images with HTTP 400 — no crash.
- Handle inference failure with HTTP 500 + logged stack trace — server continues.
- Alert publisher never crashes main process — all exceptions caught.
- `start.py` waits up to 60s for API readiness before launching UI.
- ngrok tunnel reconnects automatically if temporarily dropped.

### 4.3 Security

- No satellite image data transmitted externally during inference.
- All input validated (file size, type, question) before pipeline.
- AWS credentials in `configs/.env` — never hardcoded.
- `configs/.env` excluded from version control via `.gitignore`.
- ngrok authtoken treated as secret — not committed to repository.

### 4.4 Portability

- Runs on Linux (Ubuntu 20.04+, Kali), macOS 12+, Windows WSL2, Google Colab.
- Docker Compose for containerised deployment.
- `VisionEO_Colab.ipynb` for Colab deployment.
- All configuration via `configs/.env` — no hardcoded paths or ports.

### 4.5 Maintainability

- All source modules independently importable and testable.
- Fine-tuning pipeline fully decoupled from inference pipeline.
- All configurable parameters in `configs/.env`.
- 8 unit tests covering image validation, session management.

### 4.6 Usability

- Non-technical users can query a satellite image within 3 minutes of the system starting.
- "Broken Connection" prevented on Colab by using ngrok instead of `share=True`.
- Clear error messages in plain English for all failure modes.
- Example queries in the UI for first-time users.

---

## 5. System Interfaces

### 5.1 REST API

**Base URL:** `http://localhost:8000`

#### POST /query

| Field | Location | Type | Required | Constraints |
|-------|----------|------|----------|-------------|
| `image` | form-data | file | Yes | TIFF/PNG/JPG, ≤ 50MB |
| `question` | form-data | string | Yes | Non-empty |
| `session_id` | form-data | string | No | UUID4; auto-generated if absent |
| `stream` | form-data | bool | No | Default: false |

**Success (200):**
```json
{
  "session_id": "3f7a1c2e-9b2d-4f1a-8e3c-1d7b5a2f6e4c",
  "answer": "The image shows significant water inundation..."
}
```

**Errors:** `400` invalid input | `503` model loading | `500` inference failure

#### GET /health
```json
{"status": "ok", "model_loaded": true}
```

#### GET /history/{session_id}
```json
{
  "session_id": "3f7a1c2e-...",
  "turns": [
    {"role": "user",      "content": "Which areas are flooded?"},
    {"role": "assistant", "content": "The central and eastern districts..."}
  ]
}
```

### 5.2 Gradio UI

| Element | Component | Description |
|---------|-----------|-------------|
| Image Upload | `gr.Image(type="filepath")` | TIFF/PNG/JPG, drag-drop |
| Question | `gr.Textbox` | Free-text query |
| Analyse | `gr.Button(variant="primary")` | Submit |
| Chat Panel | `gr.Chatbot(layout="bubble")` | Multi-turn display |
| Status | `gr.Textbox(interactive=False)` | Error messages |
| New Session | `gr.Button(variant="secondary")` | Clear + reset |
| Session State | `gr.State` | Hidden UUID4 |

### 5.3 ngrok Tunnel (Colab)

```python
from pyngrok import ngrok, conf
conf.get_default().auth_token = NGROK_TOKEN
demo.launch(server_port=7860, server_name="0.0.0.0", share=False)
tunnel = ngrok.connect(7860)
# → https://xxxx.ngrok-free.app
```

### 5.4 AWS IoT Greengrass Interface (Optional)

- **Topic:** `visioneo/alerts/{GREENGRASS_DEVICE_ID}`
- **QoS:** `QOS.AT_LEAST_ONCE`
- **Payload:**
```json
{
  "alert_id":    "<session_prefix>-<timestamp>",
  "device_id":   "visioneo-edge-001",
  "timestamp":   "2026-06-10T14:52:57+00:00",
  "image_id":    "satellite.tiff",
  "question":    "Are there signs of flooding?",
  "answer":      "Yes, significant flood inundation...",
  "alert_level": "HIGH"
}
```

---

## 6. Data Requirements

### 6.1 Training Dataset Schema

```json
{
  "image_id": "RESOURCESAT_20240615_001",
  "image_path": "data/raw/resourcesat_20240615_001.tiff",
  "source": "ISRO Bhoonidhi",
  "sensor": "LISS-III",
  "acquisition_date": "2024-06-15",
  "region": "Assam, India",
  "category": "flood_inundation",
  "qa_pairs": [
    {
      "question": "Which districts appear to be flooded?",
      "answer": "The image shows significant water inundation..."
    }
  ]
}
```

### 6.2 Dataset Categories

| Category | Label | Alert Keyword | Min QA Pairs |
|----------|-------|---------------|-------------|
| Flood Inundation | `flood_inundation` | `flood`, `inundation` | 100 |
| Crop Health | `crop_health` | `drought` | 100 |
| Urban Sprawl | `urban_sprawl` | — | 100 |
| Forest Cover | `forest_cover` | `fire`, `deforestation` | 100 |
| Water Bodies | `water_bodies` | — | 100 |

### 6.3 GGUF Model Files

| File | Size | Source |
|------|------|--------|
| `Phi-3.5-3.8B-vision-instruct-Q8_0.gguf` | 3.8 GB | `abetlen/Phi-3.5-vision-instruct-gguf` |
| `Phi-3.5-3.8B-vision-instruct-mmproj-F16.gguf` | 622 MB | `abetlen/Phi-3.5-vision-instruct-gguf` |

**Note:** Only Q8_0 and F16 quantizations exist in the source repo. No Q4_K_M available. Self-quantization using llama.cpp tools is required if a smaller model is needed.

### 6.4 Environment Configuration

| Variable | Default | Description |
|----------|---------|-------------|
| `MODEL_PATH` | `models/Phi-3.5-3.8B-vision-instruct-Q8_0.gguf` | Path to GGUF |
| `MMPROJ_PATH` | `models/Phi-3.5-3.8B-vision-instruct-mmproj-F16.gguf` | Path to mmproj |
| `N_GPU_LAYERS` | `0` | `0` = CPU; `35` = full T4 offload |
| `MAX_TOKENS` | `512` | Max tokens per response |
| `TEMPERATURE` | `0.2` | Sampling temperature |
| `CONTEXT_WINDOW` | `4096` | LLM context (capped from 128k) |
| `API_PORT` | `8000` | FastAPI port |
| `UI_PORT` | `7860` | Gradio port |
| `SESSION_TTL_MINUTES` | `30` | Session inactivity timeout |
| `MAX_TURNS_PER_SESSION` | `10` | Max conversation pairs |
| `ENABLE_CLOUD_SYNC` | `false` | Enable Greengrass publishing |

---

## 7. Assumptions & Dependencies

### 7.1 Hardware

| Deployment | RAM | Notes |
|-----------|-----|-------|
| Local | 8 GB free minimum | 16 GB recommended; Q8_0 loads ~5GB |
| Google Colab | ~12 GB free | T4 GPU 16GB VRAM for fast inference |
| GPU (optional local) | 8 GB VRAM | Set `N_GPU_LAYERS=20+` |

**CPU:** AVX2 required (Intel Haswell+ / AMD Zen 2+) for llama-cpp CPU build.

### 7.2 Software Dependencies

| Dependency | Version | Required | Notes |
|-----------|---------|----------|-------|
| Python | 3.11 or 3.13 | Yes | |
| llama-cpp-python | 0.3.28 | Yes | Must be CPU build on non-CUDA systems |
| torch | ≥2.6.0 | Yes | Image preprocessing |
| transformers | 4.47.1 | Yes | SigLIP encoder |
| fastapi, uvicorn | ≥0.111.0 | Yes | REST API |
| gradio | 6.x | Yes | Gradio 6 required (`layout="bubble"`) |
| rasterio | ≥1.3.0 | Yes | GeoTIFF loading (requires GDAL) |
| pyngrok | latest | Colab only | ngrok Python client |
| huggingface_hub | latest | Yes | Model download |
| awsiotsdk | ≥1.21.0 | No | Only if `ENABLE_CLOUD_SYNC=true` |

### 7.3 Known Constraints & Gotchas

1. **CUDA build on CPU:** PyPI llama-cpp-python wheels are CUDA-compiled. Rebuild with `CMAKE_ARGS="-DGGML_CUDA=OFF -DGGML_METAL=OFF"` on CPU-only systems.

2. **RAM constraint:** The Q8_0 model needs ~5GB RAM. Systems with <8GB free will swap heavily, causing 5–10 minute inference times. Use Colab for these cases.

3. **No Q4_K_M available:** The HuggingFace source only has Q8_0 and F16. Self-quantize using llama.cpp tools if a smaller model is needed.

4. **Gradio 6 API:** `bubble_full_width` removed — use `layout="bubble"`. `theme` moved to `demo.launch()`.

5. **Colab "Broken Connection":** Caused by Gradio `share=True` tunnel timing out. Fixed by using ngrok (`NGROK_TOKEN` in Cell 6 of `VisionEO_Colab.ipynb`).

6. **Context window warning:** `n_ctx_seq (4096) < n_ctx_train (131072)` is expected and harmless.

---

## 8. Implementation Status

| Requirement | Status | Notes |
|-------------|--------|-------|
| FR-01: Image Ingestion | ✅ Complete | TIFF multi-band, validation, RGB |
| FR-02: Query Processing | ✅ Complete | Multi-turn, TTL, trimming, auto-ID |
| FR-03: Multimodal Inference | ✅ Complete | Phi-3.5 Vision GGUF, mmproj, streaming |
| FR-04: Session Management | ✅ Complete | In-memory, TTL, turn trimming |
| FR-05: REST API | ✅ Complete | 4 endpoints, error handling, CORS |
| FR-06: Web UI | ✅ Complete | Gradio 6.x, chat, upload, session |
| FR-07: Colab Deployment | ✅ Complete | VisionEO_Colab.ipynb with ngrok |
| FR-08: Edge Deployment | ✅ Complete | CPU-only, setup/start scripts, Docker |
| FR-09: Cloud Alert Sync | ✅ Complete | Non-blocking, keyword detection |
| NFR: Performance (Colab) | ✅ Meets spec | ~5–8s on T4 GPU |
| NFR: Performance (Local) | ✅ Meets spec | ~30–60s on Ryzen 4800HS (16GB free) |
| NFR: Reliability | ✅ Complete | Error handling, graceful degradation |
| NFR: Security | ✅ Complete | No external calls during inference |
| NFR: Portability | ✅ Complete | Linux/macOS/WSL2/Colab/Docker |
| Fine-tuning pipeline | ✅ Complete | QLoRA, PEFT, dataset schema |
| Unit tests | ✅ Complete | 8 tests, all passing on Python 3.13 |
