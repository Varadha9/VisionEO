# Software Requirements Specification (SRS)
## VisionEO — Multimodal Edge AI for ISRO Earth Observation
**Version:** 2.0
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
This SRS defines the functional and non-functional requirements for VisionEO — an edge-deployable, multimodal AI system that enables natural language querying of ISRO satellite imagery without cloud dependency. It serves as the authoritative requirements document for the INNOVENT-27 hackathon submission.

### 1.2 Scope
VisionEO accepts ISRO Earth Observation satellite images as input, processes them through a Phi-3.5 Vision LLM pipeline with multimodal projection, and returns plain-English answers to user queries. The entire inference pipeline runs on-device with no internet connection required. An optional background component syncs high-severity alerts to AWS IoT Core when connectivity is available.

### 1.3 Intended Audience
- Hackathon judges evaluating the system
- Developers extending or fine-tuning the pipeline
- System administrators deploying VisionEO on edge hardware
- Domain users (disaster managers, agricultural officers, urban planners)

### 1.4 Definitions

| Term | Definition |
|------|------------|
| EO | Earth Observation — satellite-based remote sensing imagery |
| LLM | Large Language Model — transformer-based language model |
| VQA | Visual Question Answering — answering questions about image content |
| Edge AI | AI inference running entirely on local hardware without cloud connectivity |
| GGUF | GPT-Generated Unified Format — quantized model file format used by llama.cpp |
| mmproj | Multimodal Projector — maps visual patch embeddings into LLM token space |
| QLoRA | Quantized Low-Rank Adaptation — memory-efficient fine-tuning using 4-bit quantization + LoRA |
| LoRA | Low-Rank Adaptation — parameter-efficient fine-tuning method |
| AVX2 | Advanced Vector Extensions 2 — x86 CPU SIMD instruction set used by llama.cpp |
| TIFF | Tagged Image File Format — common format for multi-band satellite imagery |
| GeoTIFF | TIFF with embedded geospatial metadata (CRS, transform) |
| Session | A stateful conversation context identified by a UUID, retaining multi-turn history |
| TTL | Time To Live — maximum inactivity period before a session is expired |
| IPC | Inter-Process Communication — Greengrass local messaging mechanism |

### 1.5 References
- ISRO Bhoonidhi Portal: [bhoonidhi.nrsc.gov.in](https://bhoonidhi.nrsc.gov.in)
- Microsoft Phi-3.5 Vision: [huggingface.co/microsoft/Phi-3.5-vision-128k-instruct](https://huggingface.co/microsoft/Phi-3.5-vision-128k-instruct)
- GGUF Source: [huggingface.co/abetlen/Phi-3.5-vision-instruct-gguf](https://huggingface.co/abetlen/Phi-3.5-vision-instruct-gguf)
- Google SigLIP: [huggingface.co/google/siglip-so400m-patch14-384](https://huggingface.co/google/siglip-so400m-patch14-384)
- llama-cpp-python: [github.com/abetlen/llama-cpp-python](https://github.com/abetlen/llama-cpp-python)
- AWS IoT Greengrass v2: [docs.aws.amazon.com/greengrass](https://docs.aws.amazon.com/greengrass/v2/developerguide/what-is-iot-greengrass.html)
- INNOVENT-27 Problem Statement (Q44–Q53)

---

## 2. Overall Description

### 2.1 Product Perspective
VisionEO is a standalone, self-contained edge AI application. It operates entirely on local hardware and requires no cloud connectivity during inference. It interfaces with:
- Local filesystem (satellite image input, GGUF model weights)
- Phi-3.5 Vision GGUF model via llama-cpp-python (on-device inference)
- Browser via Gradio web UI (user interaction)
- Optional: AWS IoT Greengrass IPC (alert publishing when online)

VisionEO is not a service — it is a deployed application. All model weights are stored locally. No satellite image data is transmitted to external servers during inference.

### 2.2 Product Functions

| ID | Function | Status |
|----|----------|--------|
| F-01 | Accept satellite image upload (TIFF, PNG, JPG) | ✅ Implemented |
| F-02 | Validate image format, size, and integrity | ✅ Implemented |
| F-03 | Handle multi-band GeoTIFF with band extraction | ✅ Implemented |
| F-04 | Accept natural language query from user | ✅ Implemented |
| F-05 | Convert image to base64 data URI for LLM input | ✅ Implemented |
| F-06 | Run Phi-3.5 Vision multimodal inference (image + text) | ✅ Implemented |
| F-07 | Return natural language answer | ✅ Implemented |
| F-08 | Support multi-turn conversational queries with context | ✅ Implemented |
| F-09 | Expire idle sessions after configurable TTL | ✅ Implemented |
| F-10 | Stream tokens progressively to client | ✅ Implemented |
| F-11 | Run fully offline — no internet required for inference | ✅ Implemented |
| F-12 | Expose REST API on localhost:8000 | ✅ Implemented |
| F-13 | Serve Gradio web UI on localhost:7860 | ✅ Implemented |
| F-14 | Optionally sync alert summaries to AWS IoT Core | ✅ Implemented (optional) |
| F-15 | Produce standalone image embeddings via SigLIP | ✅ Implemented (optional path) |

### 2.3 User Classes

| User Class | Description | Primary Interface |
|------------|-------------|-------------------|
| Frontline Official | Disaster manager, agricultural officer, urban planner — non-technical; needs plain-English answers fast | Gradio Web UI (:7860) |
| Data Scientist / Researcher | Queries API directly, may extend the pipeline, may fine-tune the model | REST API (:8000) + Python |
| System Administrator | Deploys and maintains the edge hardware; manages config, updates, and optional cloud sync | Shell + configs/.env |
| Hackathon Evaluator | Reviews system capabilities, tests inference, examines code quality | All interfaces |

### 2.4 Constraints

| Constraint | Value | Rationale |
|-----------|-------|-----------|
| Minimum RAM | 8 GB | Phi-3.5 Q8_0 loads ~5 GB; OS + Python overhead ~2 GB |
| No dedicated GPU required | CPU-only capable | Target deployment: field laptops without NVIDIA GPUs |
| Model size on disk | ≤ 5 GB (GGUF + mmproj) | Edge storage constraints |
| No external network calls during inference | Strict | Data sovereignty — satellite imagery may be classified |
| Supported Python versions | 3.11, 3.13 | Tested; 3.10 untested but likely works |
| Supported OS | Linux (Ubuntu/Kali), macOS 12+, Windows WSL2 | Developer + field deployment targets |

---

## 3. Functional Requirements

### 3.1 Image Ingestion (FR-01)

- **FR-01.1** The system shall accept satellite images uploaded via the Gradio UI in TIFF, TIF, PNG, JPG, and JPEG formats.
- **FR-01.2** The system shall accept satellite images submitted via the REST API as `multipart/form-data` file fields.
- **FR-01.3** The system shall reject images exceeding 50 MB with HTTP 400 and a descriptive error message.
- **FR-01.4** The system shall reject files that cannot be opened as valid images (corrupt bytes, non-image content) with HTTP 400.
- **FR-01.5** The system shall accept multi-band GeoTIFF files and extract RGB bands using `ColorInterp` metadata; if RGB band tags are absent, it shall use bands 1, 2, 3 as fallback.
- **FR-01.6** The system shall normalise each extracted band to the 0–255 uint8 range before further processing.
- **FR-01.7** The system shall convert all accepted images to RGB PIL images before passing to the pipeline.

### 3.2 Query Processing (FR-02)

- **FR-02.1** The system shall accept free-form natural language questions in English of arbitrary length.
- **FR-02.2** The system shall reject empty or whitespace-only questions with HTTP 400.
- **FR-02.3** The system shall retain conversation context across multiple turns within a session, up to `MAX_TURNS_PER_SESSION` pairs (default: 10).
- **FR-02.4** The system shall trim oldest turns when the session turn limit is exceeded, retaining the most recent N pairs.
- **FR-02.5** The system shall auto-generate a UUID4 session ID if none is provided in the request.
- **FR-02.6** The system shall return the session ID in every `/query` response so the client can use it for subsequent turns.
- **FR-02.7** The system shall handle queries about flood inundation, crop health, urban expansion, forest cover, water bodies, and general land use.

### 3.3 Multimodal Inference (FR-03)

- **FR-03.1** The system shall use the Phi-3.5 Vision GGUF model (`Phi-3.5-3.8B-vision-instruct-Q8_0.gguf`) as the primary inference engine.
- **FR-03.2** The system shall use the mmproj file (`Phi-3.5-3.8B-vision-instruct-mmproj-F16.gguf`) for multimodal image-to-token projection.
- **FR-03.3** The system shall pass the satellite image to the LLM as a base64-encoded PNG data URI within the `image_url` content block.
- **FR-03.4** The system shall include a domain-specific system prompt identifying the assistant as a satellite image analyst specialising in ISRO EO imagery.
- **FR-03.5** The system shall include prior conversation turns (text only) in the LLM context for multi-turn coherence.
- **FR-03.6** The system shall cap generated output at `MAX_TOKENS` (default: 512) tokens per response.
- **FR-03.7** The system shall use a configurable temperature (default: 0.2) for inference.
- **FR-03.8** The system shall stop generation at `<|end|>` and `<|user|>` stop tokens to prevent hallucinated follow-up turns.
- **FR-03.9** The system shall support token streaming — yielding individual tokens progressively when `stream=True` is passed.

### 3.4 Session Management (FR-04)

- **FR-04.1** The system shall maintain sessions in an in-memory store keyed by UUID4 session IDs.
- **FR-04.2** Each session shall store an ordered list of `Turn` objects with `role`, `content`, and `timestamp` fields.
- **FR-04.3** The system shall expire sessions that have been inactive for longer than `SESSION_TTL_MINUTES` (default: 30 minutes).
- **FR-04.4** Session expiry shall be triggered lazily on `get_history()` calls — no background expiry thread required.
- **FR-04.5** The system shall allow clearing a session explicitly via `DELETE /history/{session_id}`.
- **FR-04.6** The system shall return an empty list `[]` for unknown or expired session IDs — no error.

### 3.5 REST API (FR-05)

- **FR-05.1** The system shall expose a `POST /query` endpoint accepting `multipart/form-data` with `image` (file), `question` (string), `session_id` (string, optional), and `stream` (bool, optional).
- **FR-05.2** The system shall expose a `GET /health` endpoint returning `{"status": "ok", "model_loaded": bool}`.
- **FR-05.3** The system shall expose a `GET /history/{session_id}` endpoint returning all turns for a session.
- **FR-05.4** The system shall expose a `DELETE /history/{session_id}` endpoint clearing a session.
- **FR-05.5** The system shall return HTTP 503 on any endpoint if the model is not yet loaded (pipeline is `None`).
- **FR-05.6** The system shall enable CORS for all origins to support LAN access from field devices.

### 3.6 Web UI (FR-06)

- **FR-06.1** The system shall provide a Gradio web UI accessible at `http://localhost:7860`.
- **FR-06.2** The UI shall include an image upload widget supporting TIFF, PNG, and JPG files.
- **FR-06.3** The UI shall include a text input for the user's question.
- **FR-06.4** The UI shall display conversation history in a chat-style panel with user and assistant turns.
- **FR-06.5** The UI shall display error messages (API connection failure, validation errors) in a status box.
- **FR-06.6** The UI shall provide a `New Session` button that clears the chat history and resets the session.
- **FR-06.7** The UI shall include pre-populated example queries that users can click to populate the input.
- **FR-06.8** The UI shall clear the question input after each successful submission.

### 3.7 Edge Deployment (FR-07)

- **FR-07.1** The system shall run inference without any internet connectivity.
- **FR-07.2** The system shall load model weights from local filesystem paths specified in `configs/.env`.
- **FR-07.3** The system shall provide a setup script (`scripts/setup.py`) that downloads model weights and creates required directories.
- **FR-07.4** The system shall provide a start script (`scripts/start.py`) that launches both services, waits for API readiness, and handles clean shutdown.
- **FR-07.5** The system shall log all activity to `logs/visioneo.log` and to stdout.

### 3.8 Optional Cloud Alert Sync (FR-08)

- **FR-08.1** When `ENABLE_CLOUD_SYNC=true`, the system shall detect alert keywords (`flood`, `inundation`, `drought`, `fire`, `deforestation`, `cyclone`) in inference answers.
- **FR-08.2** Detected alerts shall be queued in memory as structured JSON payloads.
- **FR-08.3** A background daemon thread shall attempt to flush queued alerts to AWS IoT Core every 30 seconds.
- **FR-08.4** The system shall check internet connectivity before attempting to flush (HTTP request to `aws.amazon.com`).
- **FR-08.5** Alert publishing shall use AWS IoT Greengrass IPC (`PublishToIoTCoreRequest`) with `QOS.AT_LEAST_ONCE`.
- **FR-08.6** The alert publisher shall never block or slow down inference — all operations are on a separate daemon thread.
- **FR-08.7** If the Greengrass SDK is not installed or IPC connection fails, cloud sync shall be silently disabled with a log warning.

---

## 4. Non-Functional Requirements

### 4.1 Performance

| Metric | Requirement | Actual (Ryzen 7 4800HS, 15 threads, CPU-only) |
|--------|-------------|-----------------------------------------------|
| Model load time | < 30 seconds | ~10 seconds |
| First token latency | < 30 seconds | ~15–20 seconds |
| Full response (512 tokens) | < 120 seconds | ~30–60 seconds |
| API overhead (excl. model) | < 500ms | < 100ms |
| Image preprocessing | < 2 seconds | < 500ms |
| Health endpoint | < 50ms | < 10ms |

### 4.2 Reliability

- **NFR-02.1** The system shall handle malformed image uploads (corrupt bytes, wrong format) gracefully with HTTP 400 and descriptive error messages — no crash.
- **NFR-02.2** The system shall handle inference failures (model error, out-of-context) with HTTP 500 and a logged stack trace — the server process shall continue running.
- **NFR-02.3** The system shall log all errors to `logs/visioneo.log` using structured loguru logging.
- **NFR-02.4** The Greengrass alert publisher shall not crash the main process if IoT Core is unreachable — all exceptions are caught and logged.
- **NFR-02.5** The `start.py` launcher shall wait up to 60 seconds for the API health check before timing out, preventing the UI from starting against an unready API.

### 4.3 Security

- **NFR-03.1** No satellite image data shall be transmitted to any external server during inference.
- **NFR-03.2** REST API endpoints shall validate all input (file size, file type, question presence) before invoking the pipeline.
- **NFR-03.3** AWS credentials and device IDs shall be stored in `configs/.env` environment variables — never hardcoded in source.
- **NFR-03.4** `configs/.env` shall be excluded from version control via `.gitignore`.
- **NFR-03.5** The CORS policy (`allow_origins=["*"]`) is intentional for LAN deployment — if internet-facing, restrict to specific origins.

### 4.4 Portability

- **NFR-04.1** The system shall run on Linux (Ubuntu 20.04+, Kali Linux), macOS 12+, and Windows 11 WSL2.
- **NFR-04.2** A Docker Compose configuration shall be provided for containerised deployment.
- **NFR-04.3** Model weights shall be downloadable via `scripts/setup.py` from HuggingFace Hub.
- **NFR-04.4** All configuration shall be through `configs/.env` — no hardcoded paths or ports in source code.
- **NFR-04.5** CPU-only and GPU-accelerated deployments shall be supported via the `N_GPU_LAYERS` environment variable.

### 4.5 Maintainability

- **NFR-05.1** All source modules shall be independently importable and testable.
- **NFR-05.2** The fine-tuning pipeline (`scripts/finetune.py`) shall be fully decoupled from the inference pipeline.
- **NFR-05.3** Dataset labelling shall follow the documented JSON schema in §6.1.
- **NFR-05.4** All configurable parameters (model paths, ports, TTL, token limits) shall be in `configs/.env` — no magic numbers in source.
- **NFR-05.5** Unit tests shall cover image validation, image loading, session creation, session trimming, session clearing, and unknown session handling.

### 4.6 Usability

- **NFR-06.1** Non-technical users shall be able to query a satellite image within 3 minutes of the system starting, with no training required.
- **NFR-06.2** The UI shall display clear error messages in plain English for all failure modes.
- **NFR-06.3** Example queries shall be provided in the UI to help new users get started.
- **NFR-06.4** The answer shall be displayed in the chat panel as plain English — no JSON, no markup, no coordinates.

---

## 5. System Interfaces

### 5.1 REST API Interface

**Base URL:** `http://localhost:8000`

#### POST /query

| Field | Location | Type | Required | Constraints |
|-------|----------|------|----------|-------------|
| `image` | form-data | file | Yes | TIFF/PNG/JPG, ≤ 50MB |
| `question` | form-data | string | Yes | Non-empty after strip |
| `session_id` | form-data | string | No | UUID4 format; auto-generated if absent |
| `stream` | form-data | bool | No | Default: false |

**Success Response (200):**
```json
{
  "session_id": "3f7a1c2e-9b2d-4f1a-8e3c-1d7b5a2f6e4c",
  "answer": "The image shows significant water inundation in the central and eastern districts..."
}
```

**Error Responses:**
- `400 Bad Request` — invalid image, image too large, empty question
- `503 Service Unavailable` — model not yet loaded
- `500 Internal Server Error` — inference failure

#### GET /health

**Success Response (200):**
```json
{
  "status": "ok",
  "model_loaded": true
}
```
During startup (model loading): `"model_loaded": false`

#### GET /history/{session_id}

**Success Response (200):**
```json
{
  "session_id": "3f7a1c2e-...",
  "turns": [
    {"role": "user",      "content": "Which areas are flooded?"},
    {"role": "assistant", "content": "The central and eastern districts..."},
    {"role": "user",      "content": "How many hectares are affected?"},
    {"role": "assistant", "content": "Approximately 45,000 hectares..."}
  ]
}
```

Unknown session ID returns `{"session_id": "...", "turns": []}`.

#### DELETE /history/{session_id}

**Success Response (200):**
```json
{"message": "Session 3f7a1c2e-... cleared."}
```

### 5.2 Gradio UI Interface

Accessible at `http://localhost:7860`

| Element | Type | Description |
|---------|------|-------------|
| Image Upload | `gr.Image(type="filepath")` | Drag-and-drop or file picker; TIFF/PNG/JPG |
| Question Input | `gr.Textbox` | Free-text natural language query |
| Analyse Button | `gr.Button` | Submits image + question to API |
| Chatbot Panel | `gr.Chatbot(layout="bubble")` | Displays multi-turn conversation |
| Status Box | `gr.Textbox(interactive=False)` | Displays error messages |
| New Session Button | `gr.Button` | Clears chat + resets session ID |
| Session State | `gr.State` | Hidden UUID4, persisted across turns |

### 5.3 AWS IoT Greengrass Interface (Optional)

- **IPC Connection:** `awsiot.greengrasscoreipc.connect()`
- **Operation:** `PublishToIoTCoreRequest`
- **Topic:** `visioneo/alerts/{GREENGRASS_DEVICE_ID}`
- **QoS:** `QOS.AT_LEAST_ONCE`
- **Payload schema:**

```json
{
  "alert_id":   "<session_id_prefix>-<unix_timestamp>",
  "device_id":  "visioneo-edge-001",
  "timestamp":  "2026-06-10T14:52:57+00:00",
  "image_id":   "satellite_filename.tiff",
  "question":   "Are there signs of flooding?",
  "answer":     "Yes, significant flood inundation is visible in...",
  "alert_level": "HIGH"
}
```

---

## 6. Data Requirements

### 6.1 Training Dataset Schema

Each record in `data/processed/qa_dataset.json` follows this schema:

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
      "question": "Which districts appear to be flooded in this image?",
      "answer": "The image shows significant water inundation over the low-lying regions in the central and eastern portions, consistent with flood conditions across approximately 3 districts."
    },
    {
      "question": "What percentage of the visible land area appears to be inundated?",
      "answer": "Approximately 35–40% of the visible land area shows standing water or waterlogged conditions based on the reflectance patterns."
    }
  ]
}
```

The full dataset is a JSON array of such records, saved to `data/processed/qa_dataset.json`.

### 6.2 Dataset Categories

| Category | Label | Alert Keyword | Description | Minimum QA Pairs |
|----------|-------|---------------|-------------|-----------------|
| Flood Inundation | `flood_inundation` | `flood`, `inundation` | Water body expansion, submerged land, waterlogging | 100 |
| Crop Health | `crop_health` | `drought` | NDVI-based stress, yellowing, drought, crop failure | 100 |
| Urban Sprawl | `urban_sprawl` | — | Built-up area expansion, construction zones | 100 |
| Forest Cover | `forest_cover` | `fire`, `deforestation` | Deforestation, canopy density change, fire scars | 100 |
| Water Bodies | `water_bodies` | — | Rivers, reservoirs, wetlands, coastal change | 100 |

Target: **500+ labelled image-QA pairs** across all 5 categories for a proof-of-concept fine-tune.

### 6.3 GGUF Model Files

| File | Size | Source | Purpose |
|------|------|--------|---------|
| `Phi-3.5-3.8B-vision-instruct-Q8_0.gguf` | 3.8 GB | `abetlen/Phi-3.5-vision-instruct-gguf` | Primary LLM (quantized, CPU-runnable) |
| `Phi-3.5-3.8B-vision-instruct-mmproj-F16.gguf` | 622 MB | `abetlen/Phi-3.5-vision-instruct-gguf` | Multimodal projector (F16) |

### 6.4 Environment Configuration

All runtime configuration is stored in `configs/.env`. See `configs/.env.example` for the full template. Key variables:

| Variable | Default | Description |
|----------|---------|-------------|
| `MODEL_PATH` | `models/Phi-3.5-3.8B-vision-instruct-Q8_0.gguf` | Path to GGUF model |
| `MMPROJ_PATH` | `models/Phi-3.5-3.8B-vision-instruct-mmproj-F16.gguf` | Path to mmproj |
| `N_GPU_LAYERS` | `0` | GPU offload layers (0 = CPU only) |
| `MAX_TOKENS` | `512` | Max tokens per response |
| `TEMPERATURE` | `0.2` | Sampling temperature |
| `CONTEXT_WINDOW` | `4096` | LLM context window size |
| `API_PORT` | `8000` | FastAPI server port |
| `UI_PORT` | `7860` | Gradio UI port |
| `SESSION_TTL_MINUTES` | `30` | Session inactivity timeout |
| `MAX_TURNS_PER_SESSION` | `10` | Max conversation pairs per session |
| `ENABLE_CLOUD_SYNC` | `false` | Enable Greengrass alert publishing |
| `GREENGRASS_DEVICE_ID` | `visioneo-edge-001` | Device identifier for IoT topic |
| `AWS_REGION` | `ap-south-1` | AWS region for IoT Core |

---

## 7. Assumptions & Dependencies

### 7.1 Hardware Assumptions
- Target device has at least 8 GB RAM (16 GB recommended)
- Target device has at least 10 GB free disk space (models take 4.4 GB)
- CPU supports AVX2 instructions (Intel Haswell+ / AMD Zen 2+) — required by llama-cpp-python CPU build
- GPU is optional — system runs fully on CPU

### 7.2 Software Dependencies

| Dependency | Version | Required | Notes |
|-----------|---------|----------|-------|
| Python | 3.11 or 3.13 | Yes | 3.10 likely works but untested |
| llama-cpp-python | 0.3.28 | Yes | Must be **CPU build** on systems without NVIDIA CUDA |
| scikit-build-core, cmake, ninja | latest | Conditional | Required to compile CPU build from source |
| torch | ≥2.6.0 | Yes | Image preprocessing; CPU build sufficient |
| transformers | 4.47.1 | Yes | SigLIP encoder; HuggingFace processor |
| fastapi, uvicorn | ≥0.111.0 | Yes | REST API server |
| gradio | 6.x | Yes | Web UI — must be Gradio 6 for compatibility |
| rasterio | ≥1.3.0 | Yes | GeoTIFF loading (requires GDAL system library) |
| GDAL | system | Yes | Required by rasterio (`libgdal-dev` on Ubuntu) |
| python-dotenv | ≥1.0.0 | Yes | Environment variable loading from `configs/.env` |
| loguru | ≥0.7.0 | Yes | Structured logging |
| httpx | ≥0.27.0 | Yes | HTTP client (Gradio→API calls, internet check) |
| awsiotsdk | ≥1.21.0 | No | Only needed if `ENABLE_CLOUD_SYNC=true` |

### 7.3 External Service Dependencies

| Service | Required | Condition |
|---------|----------|-----------|
| HuggingFace Hub | Yes (once) | Initial model download via `scripts/setup.py` |
| ISRO Bhoonidhi | No | Only for downloading fine-tuning dataset |
| AWS IoT Core | No | Only when `ENABLE_CLOUD_SYNC=true` and internet available |
| AWS IoT Greengrass v2 | No | Only when `ENABLE_CLOUD_SYNC=true` |

### 7.4 Known Constraints & Gotchas

1. **llama-cpp-python CUDA build issue:** PyPI wheels are often CUDA-compiled. On systems without `libcudart.so.12`, this causes `OSError` on import and `Illegal Instruction` (exit 132) at runtime. Always rebuild from source with `CMAKE_ARGS="-DGGML_CUDA=OFF -DGGML_METAL=OFF"` on CPU-only systems.

2. **Gradio 6 API changes:** `bubble_full_width` parameter removed from `gr.Chatbot()` — use `layout="bubble"`. The `theme` argument moved from `gr.Blocks()` to `demo.launch()`.

3. **Context window warning:** `llama_context: n_ctx_seq (4096) < n_ctx_train (131072)` is expected and harmless — we deliberately cap context for fast edge inference.

4. **Model load time:** The 3.8 GB GGUF takes ~10 seconds to load on first start. The `/health` endpoint returns `model_loaded: false` during this period. `start.py` waits for readiness before launching the UI.

---

## 8. Implementation Status

| Requirement | Status | Notes |
|-------------|--------|-------|
| FR-01: Image Ingestion | ✅ Complete | TIFF multi-band extraction, validation, RGB conversion |
| FR-02: Query Processing | ✅ Complete | Multi-turn, session TTL, trimming, auto-ID |
| FR-03: Multimodal Inference | ✅ Complete | Phi-3.5 Vision GGUF, mmproj, streaming |
| FR-04: Session Management | ✅ Complete | In-memory, TTL expiry, turn trimming |
| FR-05: REST API | ✅ Complete | All 4 endpoints, error handling, CORS |
| FR-06: Web UI | ✅ Complete | Gradio 6.x, chat, upload, session, examples |
| FR-07: Edge Deployment | ✅ Complete | CPU-only, setup script, start script, Docker |
| FR-08: Cloud Alert Sync | ✅ Complete | Non-blocking, keyword detection, IoT publish |
| NFR-01: Performance | ✅ Meets spec | ~10s load, ~30–60s full response on Ryzen 4800HS |
| NFR-02: Reliability | ✅ Complete | Error handling, logging, graceful degradation |
| NFR-03: Security | ✅ Complete | No external calls during inference, env-based config |
| NFR-04: Portability | ✅ Complete | Linux/macOS/WSL2, Docker, configurable via .env |
| NFR-05: Maintainability | ✅ Complete | 8 unit tests, modular architecture, documented config |
| Fine-tuning pipeline | ✅ Complete | QLoRA, PEFT, HuggingFace Trainer, dataset schema |
| Unit tests | ✅ Complete | 8 tests, all passing on Python 3.13 |
