# System Architecture — VisionEO
**Version:** 2.1 | **Date:** June 2026 | **Status:** Production

---

## Table of Contents

- [1. High-Level Architecture](#1-high-level-architecture)
- [2. Component Breakdown](#2-component-breakdown)
- [3. Detailed Data Flow](#3-detailed-data-flow)
- [4. Module Reference](#4-module-reference)
- [5. Session Management Design](#5-session-management-design)
- [6. Multimodal Inference Design](#6-multimodal-inference-design)
- [7. Alert Pipeline Design](#7-alert-pipeline-design)
- [8. Deployment Architecture](#8-deployment-architecture)
- [9. Technology Stack](#9-technology-stack)
- [10. Design Decisions & Rationale](#10-design-decisions--rationale)

---

## 1. High-Level Architecture

```
┌──────────────────────────────────────────────────────────────────────────┐
│                    EDGE DEVICE / COLAB (Local)                           │
│                                                                          │
│   ┌────────────────────────────────────────────────────────────────┐    │
│   │              Browser / Client                                  │    │
│   │   http://localhost:7860  OR  https://xxxx.ngrok-free.app       │    │
│   └────────────────────────┬───────────────────────────────────────┘    │
│                            │  HTTP POST multipart/form-data              │
│                            ▼                                             │
│   ┌────────────────────────────────────────────────────────────────┐    │
│   │                   FastAPI REST Server (:8000)                   │    │
│   │                                                                 │    │
│   │   POST /query     GET /health     GET|DELETE /history           │    │
│   └──────────────┬──────────────────────────────────────────────────┘   │
│                  ▼                                                       │
│   ┌──────────────────────────────────────────────────────────────────┐  │
│   │                     VisionEO Pipeline                            │  │
│   │                                                                  │  │
│   │   image_bytes → load_image() → _to_data_uri()                   │  │
│   │   session_id  → SessionManager.get_history()                    │  │
│   │                        ↓                                        │  │
│   │                 LLM Engine (llama-cpp-python)                    │  │
│   │                 Phi-3.5 Vision GGUF Q8_0 (3.8GB)                │  │
│   │                 + mmproj F16 (622MB)                            │  │
│   │                        ↓                                        │  │
│   │                 Natural Language Answer                         │  │
│   │                        ↓                                        │  │
│   │                 SessionManager.add_turn()                       │  │
│   └──────────────────────────────────────────────────────────────────┘  │
│                                                                          │
│   Background Thread (non-blocking, optional):                            │
│   └─▶ GreengrassAlertPublisher → AWS IoT Core                           │
└──────────────────────────────────────────────────────────────────────────┘
          │ (Local)                        │ (Colab)
          ▼                                ▼
   http://localhost:7860         ngrok tunnel → public URL
                                 https://xxxx.ngrok-free.app
```

---

## 2. Component Breakdown

### 2.1 Frontend — Gradio UI (`src/frontend/app.py`)

- **Framework:** Gradio 6.x
- **Port:** 7860
- **Responsibilities:**
  - Image upload widget — TIFF, PNG, JPG via drag-and-drop or file picker
  - Text input for natural language question
  - Chatbot panel with multi-turn conversation history (`layout="bubble"`)
  - Session state management (`gr.State`) — persists `session_id` and `history`
  - `🗑️ New Session` button — clears history and calls `DELETE /history/{session_id}`
  - Error status box — surfaces API errors in plain English
- **Communication:** `httpx.post()` with `multipart/form-data` — image as binary, question and session_id as form fields
- **Gradio 6 notes:**
  - `layout="bubble"` replaces the removed `bubble_full_width` parameter
  - `theme` passed to `demo.launch()`, not `gr.Blocks()`

### 2.2 Backend — FastAPI Server (`src/backend/main.py`)

- **Framework:** FastAPI + Uvicorn (ASGI)
- **Port:** 8000
- **Startup:** FastAPI `lifespan` context manager initialises `VisionEOPipeline` on startup
- **CORS:** `allow_origins=["*"]` — supports LAN and Colab access

| Method | Path | Description |
|--------|------|-------------|
| `POST` | `/query` | Submit image + question → answer |
| `GET` | `/health` | Returns `{status, model_loaded}` |
| `GET` | `/history/{session_id}` | All turns for a session |
| `DELETE` | `/history/{session_id}` | Clear a session |

**Error responses:**
- `400` — invalid image, size exceeded, empty question
- `503` — model not yet loaded
- `500` — inference failure

### 2.3 VisionEO Pipeline (`src/model/pipeline.py`)

Central orchestrator. On each query:
1. `validate_image_bytes()` — rejects oversized or invalid files
2. `load_image()` — bytes → PIL RGB image (handles multi-band TIFFs)
3. `_to_data_uri()` — PIL image → `data:image/png;base64,...` URI
4. `SessionManager.get_history()` — retrieve conversation context
5. `LLMEngine.generate()` or `LLMEngine.stream()` — multimodal inference
6. `SessionManager.add_turn()` — persist the exchange
7. Returns answer string (or generator for streaming)

### 2.4 Image Processor (`src/model/image_processor.py`)

- **`load_image(source)`** — accepts `bytes`, `str`, or `Path`. Routes TIFF to `_load_tiff()`, others to Pillow.
- **`_load_tiff(path)`** — opens multi-band GeoTIFF with rasterio. Extracts RGB bands by `ColorInterp`; falls back to bands 1/2/3. Normalises each band to 0–255 uint8.
- **`validate_image_bytes(data)`** — checks ≤50MB, valid image format, supported extension.

### 2.5 LLM Engine (`src/model/llm_engine.py`)

- **Init:** Creates `Llava15ChatHandler(mmproj_path)` then `Llama(model_path, chat_handler, n_ctx, n_threads, n_gpu_layers)`
- **`_build_messages()`** — OpenAI-style messages: system prompt → prior history turns → current user turn with `image_url` + `text` content blocks
- **`generate()`** — synchronous, returns full answer string
- **`stream()`** — yields delta tokens one by one
- **Stop tokens:** `["<|end|>", "<|user|>"]` — prevents hallucinated follow-up turns

### 2.6 Session Manager (`src/model/session_manager.py`)

In-memory multi-turn conversation store:
- **Storage:** Python dict `{session_id: Session}` — no external dependency
- **TTL expiry:** Lazy, triggered on `get_history()` calls
- **Turn trimming:** On each `add_turn()`, if `len(turns) > max_turns * 2`, trim oldest pairs
- **Configurable:** `SESSION_TTL_MINUTES` (default: 30), `MAX_TURNS_PER_SESSION` (default: 10)

### 2.7 Vision Encoder (`src/model/vision_encoder.py`)

Optional standalone SigLIP encoder — **not used in main inference pipeline:**
- **Model:** `google/siglip-so400m-patch14-384`
- **Use cases:** Similarity search, embedding cache, retrieval-augmented generation

### 2.8 Greengrass Alert Publisher (`src/edge/greengrass_publisher.py`)

Non-blocking background alert sync:
- Checks answer for keywords: `flood`, `inundation`, `drought`, `fire`, `deforestation`, `cyclone`
- Queues alert payload if matched
- Daemon thread flushes every 30 seconds when internet is available
- Uses `PublishToIoTCoreRequest` with `QOS.AT_LEAST_ONCE`
- Silently disabled if `ENABLE_CLOUD_SYNC=false` or Greengrass SDK unavailable

---

## 3. Detailed Data Flow

```
User: uploads satellite.tiff + asks "Which areas are flooded?"
                    │
                    ▼
       Gradio reads file bytes from temp filepath
       httpx.post("http://localhost:8000/query",
           files={"image": ("satellite.tiff", image_bytes)},
           data={"question": "...", "session_id": "abc-123"})
                    │
                    ▼
       FastAPI /query handler
         ├── await image.read()           → raw bytes
         ├── session_id = "abc-123"
         └── pipeline.query(image_bytes, question, session_id)
                    │
                    ├── validate_image_bytes(image_bytes)  ✓
                    ├── load_image(image_bytes)            → PIL RGB Image
                    ├── _to_data_uri(image)                → "data:image/png;base64,..."
                    ├── sessions.get_history("abc-123")    → []
                    └── llm.generate(question, image_uri, history=[])
                                │
                                ├── _build_messages()
                                │     [system] VisionEO analyst prompt
                                │     [user]   image_url: data URI
                                │              text: "Which areas are flooded?"
                                │
                                └── llm.create_chat_completion(messages, ...)
                                      → Phi-3.5 processes image + question
                                      → "The central and eastern districts show..."
                    │
                    ├── sessions.add_turn("abc-123", question, answer)
                    └── return QueryResponse(session_id, answer)
                    │
                    ▼
       Gradio appends [question, answer] to chatbot history
       Answer displayed in chat panel
```

---

## 4. Module Reference

```
src/
├── model/
│   ├── image_processor.py
│   │   ├── load_image(source: bytes|str|Path) → Image.Image
│   │   ├── _load_tiff(path: Path) → Image.Image
│   │   └── validate_image_bytes(data: bytes) → tuple[bool, str]
│   │
│   ├── llm_engine.py
│   │   └── class LLMEngine
│   │       ├── __init__(model_path, mmproj_path, n_ctx, n_threads, n_gpu_layers)
│   │       ├── _build_messages(question, image_uri, history) → list[dict]
│   │       ├── generate(question, image_uri, history, max_tokens, temperature) → str
│   │       └── stream(...) → Generator[str]
│   │
│   ├── pipeline.py
│   │   ├── _to_data_uri(image: Image.Image) → str
│   │   └── class VisionEOPipeline
│   │       └── query(image_bytes, question, session_id, stream) → str | Generator
│   │
│   └── session_manager.py
│       └── class SessionManager
│           ├── get_history(session_id) → list[dict]
│           ├── add_turn(session_id, question, answer)
│           └── clear_session(session_id)
│
├── backend/main.py
│   ├── POST /query  → QueryResponse | StreamingResponse
│   ├── GET  /health → HealthResponse
│   ├── GET  /history/{session_id} → HistoryResponse
│   └── DELETE /history/{session_id}
│
├── frontend/app.py
│   ├── query_visioneo(image_path, question, session_id, history)
│   ├── clear_session(session_id)
│   └── demo — Gradio Blocks UI
│
└── edge/greengrass_publisher.py
    ├── class GreengrassAlertPublisher
    │   └── maybe_publish(session_id, image_id, question, answer)
    └── get_publisher() → GreengrassAlertPublisher
```

---

## 5. Session Management Design

```
SessionManager._sessions dict
│
├── "3f7a1c2e-..." → Session
│       ├── session_id: "3f7a1c2e-..."
│       ├── last_active: 1717999977.3
│       └── turns: [
│               Turn(role="user",      content="Which areas are flooded?")
│               Turn(role="assistant", content="The central portion...")
│               Turn(role="user",      content="How many hectares?")
│               Turn(role="assistant", content="Approximately 45,000...")
│           ]
│
TTL expiry:  triggered lazily on get_history()
             removes sessions where now - last_active > ttl_seconds

Turn trimming: on each add_turn()
             if len(turns) > max_turns * 2:
                 turns = turns[-(max_turns * 2):]
```

Sessions live only in process memory. Server restart clears all sessions.

---

## 6. Multimodal Inference Design

```
satellite_image.tiff
       │
       ▼
load_image() → PIL RGB Image
       │
       ▼
_to_data_uri() → "data:image/png;base64,<b64>"
       │
       ▼ injected into OpenAI-style message
{"role": "user", "content": [
    {"type": "image_url", "image_url": {"url": "data:image/png;base64,..."}},
    {"type": "text",      "text": "Which areas are flooded?"}
]}
       │
       ▼
Llava15ChatHandler (llama-cpp-python)
  → decodes base64 PNG
  → runs CLIP vision encoder (mmproj F16)
  → produces image token sequence
  → injects into Phi-3.5 context alongside text tokens
       │
       ▼
Phi-3.5 LLM (llama.cpp, CPU or GPU)
  → processes image tokens + system prompt + history + question
  → autoregressive generation (max_tokens=512, temp=0.2)
  → stops at <|end|> or <|user|>
       │
       ▼
answer: "The central and eastern districts show significant water inundation..."
```

The `n_ctx_seq < n_ctx_train` warning (`4096 < 131072`) is expected — context is deliberately capped at 4096 for fast edge inference.

---

## 7. Alert Pipeline Design

```
answer = "Significant flood inundation visible in central zone..."

maybe_publish(session_id, image_id, question, answer)
    │
    ├── "flood" in answer.lower() → True
    └── queue.append({
            "alert_id":    "3f7a1c2e-1717999999",
            "device_id":   "visioneo-edge-001",
            "timestamp":   "2026-06-10T14:52:57+00:00",
            "image_id":    "satellite.tiff",
            "question":    "Which areas are flooded?",
            "answer":      "Significant flood inundation...",
            "alert_level": "HIGH"
        })

Background flush thread (every 30 seconds):
    _has_internet() → HEAD https://aws.amazon.com → True
    _flush() → _publish() for each queued payload
        PublishToIoTCoreRequest(
            topic_name="visioneo/alerts/visioneo-edge-001",
            qos=QOS.AT_LEAST_ONCE,
            payload=json.dumps(payload).encode()
        )
```

Alert keywords: `flood`, `inundation`, `drought`, `fire`, `deforestation`, `cyclone`

---

## 8. Deployment Architecture

### 8.1 Google Colab (Recommended for demos / low-RAM machines)

```
Google Colab (T4 GPU, 16GB VRAM, ~12GB free RAM)
│
├── VisionEO_Colab.ipynb
│   ├── Cell 1: nvidia-smi check
│   ├── Cell 2: pip install all dependencies
│   ├── Cell 3: hf_hub_download (models, ~4.4GB, ~2 min)
│   ├── Cell 4: image processor + session manager
│   ├── Cell 5: load Phi-3.5 into GPU (n_gpu_layers=35)
│   └── Cell 6: Gradio UI + ngrok tunnel
│
└── ngrok tunnel
    ├── demo.launch(server_port=7860, share=False)
    ├── ngrok.connect(7860)
    └── public URL: https://xxxx.ngrok-free.app
```

**Why ngrok over Gradio share:**
Gradio's `share=True` tunnel disconnects when inference takes >10 seconds (timeout). ngrok provides a persistent tunnel for the full Colab session.

### 8.2 Native Local (Primary Edge Deployment)

```
Edge Device (Laptop / Jetson Nano / Intel NUC)
│
├── Python 3.11–3.13 virtual environment
│
├── Process 1: uvicorn src.backend.main:app --port 8000
│   └── Holds Phi-3.5 GGUF in RAM (~5 GB)
│
├── Process 2: python src/frontend/app.py
│   └── Gradio UI on :7860
│
└── models/
    ├── Phi-3.5-3.8B-vision-instruct-Q8_0.gguf        (3.8 GB)
    └── Phi-3.5-3.8B-vision-instruct-mmproj-F16.gguf  (622 MB)
```

**RAM requirement:** 8GB free minimum. The model loads ~5GB. Systems with less RAM will swap heavily, causing 5–10 minute inference times.

### 8.3 Docker Compose

```
docker-compose up --build
│
├── visioneo-api  (python:3.11-slim + GDAL + CPU llama-cpp)
│   ├── Port: 8000:8000
│   └── Volumes: ./models, ./configs, ./logs, ./data
│
└── visioneo-ui
    ├── Port: 7860:7860
    └── depends_on: visioneo-api
```

### 8.4 Port Reference

| Service | Port | Description |
|---------|------|-------------|
| FastAPI | 8000 | REST API — inference, health, history |
| Gradio | 7860 | Web UI — browser access |

---

## 9. Technology Stack

| Layer | Technology | Version | Notes |
|-------|-----------|---------|-------|
| LLM | Microsoft Phi-3.5 Vision | 3.8B params | Only Q8_0 GGUF available from source repo |
| Vision Projector | mmproj F16 GGUF | 622 MB | Required for multimodal inference |
| Vision Encoder (opt.) | Google SigLIP so400m-patch14-384 | — | Standalone embeddings only |
| LLM Runtime | llama-cpp-python | 0.3.28 | CPU (AVX2) or CUDA via `n_gpu_layers` |
| Fine-tuning | QLoRA via HuggingFace PEFT | 0.13.2 | LoRA r=16, 4-bit BnB, 16GB GPU needed |
| Backend | FastAPI + Uvicorn | ≥0.111.0 | Async ASGI, multipart upload |
| Frontend | Gradio | 6.x | `layout="bubble"` replaces `bubble_full_width` |
| Image I/O | rasterio + Pillow | ≥1.3.0 | rasterio for multi-band GeoTIFF |
| Colab Tunnel | pyngrok | latest | Stable tunnel; replaces `share=True` |
| Edge Cloud | AWS IoT Greengrass v2 | — | Non-blocking, optional |
| Logging | loguru | ≥0.7.0 | Structured, file + console |

---

## 10. Design Decisions & Rationale

### Why ngrok instead of Gradio share=True on Colab?
Gradio's built-in share tunnel has a timeout of ~10 seconds per request. Since Phi-3.5 inference on T4 GPU takes 5–30 seconds, the tunnel drops mid-inference causing "Broken Connection" errors. ngrok maintains a persistent connection for the full session duration.

### Why Phi-3.5 Vision?
Best-in-class open multimodal at 3.8B parameters. Native image+text in a single pass via the mmproj projector. Supports 128k context (capped at 4096 for edge). Only GGUF quantization available is Q8_0 — no Q4_K_M from the source repo.

### Why GGUF Q8_0 and not Q4_K_M?
Q4_K_M is not available in the `abetlen/Phi-3.5-vision-instruct-gguf` repo (only Q8_0 and F16 exist). Q8_0 preserves higher quality for satellite image analysis where factual precision matters. It can be self-quantized from Q8_0 using llama.cpp tools if RAM is constrained.

### Why llama-cpp-python and not HuggingFace transformers?
llama-cpp runs GGUF in optimised C++ with AVX2. On a Ryzen 7 4800HS (15 threads), this is ~3–5x faster than PyTorch CPU inference and uses less RAM (no gradient graph).

### Why base64 data URI for image input?
`Llava15ChatHandler` expects images via the OpenAI-compatible `image_url` field. A base64 PNG data URI is the most portable approach — works identically for TIFF, JPG, and PNG inputs, and avoids filesystem path issues in Docker/Colab.

### Why in-memory sessions?
Zero latency, zero dependencies. The 30-minute TTL and 10-turn limit bound memory usage. Extendable to SQLite or Redis by modifying `SessionManager.add_turn()` and `get_history()`.

### Why non-blocking alert publishing?
Inference latency is the primary UX concern. Blocking on AWS IoT Core (offline in the field) would make the system unusable. The queue + daemon thread pattern ensures eventual delivery with zero inference overhead.
