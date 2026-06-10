# System Architecture — VisionEO
**Version:** 2.0 | **Date:** June 2026 | **Status:** Production (Edge)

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
│                           EDGE DEVICE (Local)                            │
│                                                                          │
│   ┌────────────────────────────────────────────────────────────────┐    │
│   │                      Browser / Client                          │    │
│   │              http://localhost:7860 (Gradio UI)                 │    │
│   └────────────────────────┬───────────────────────────────────────┘    │
│                            │  HTTP POST multipart/form-data              │
│                            ▼                                             │
│   ┌────────────────────────────────────────────────────────────────┐    │
│   │                   FastAPI REST Server                           │    │
│   │                   http://0.0.0.0:8000                          │    │
│   │                                                                 │    │
│   │   POST /query          GET /health         GET|DELETE /history  │    │
│   │        │                    │                      │            │    │
│   │        ▼                    ▼                      ▼            │    │
│   │   Input Validation    Model Status Check    Session Store       │    │
│   │   (format, size,                                                │    │
│   │    question check)                                              │    │
│   └──────────────┬──────────────────────────────────────────────────┘   │
│                  │                                                       │
│                  ▼                                                       │
│   ┌──────────────────────────────────────────────────────────────────┐  │
│   │                     VisionEO Pipeline                            │  │
│   │                     src/model/pipeline.py                        │  │
│   │                                                                  │  │
│   │   image_bytes ──▶ load_image() ──▶ _to_data_uri()               │  │
│   │                                         │                        │  │
│   │   session_id ──▶ SessionManager         │                        │  │
│   │                  .get_history()         │                        │  │
│   │                       │                 │                        │  │
│   │                       └────────┬────────┘                        │  │
│   │                                ▼                                 │  │
│   │                    ┌────────────────────┐                        │  │
│   │                    │    LLM Engine      │                        │  │
│   │                    │  (llama-cpp-python)│                        │  │
│   │                    │                    │                        │  │
│   │                    │  Phi-3.5 Vision    │                        │  │
│   │                    │  GGUF Q8_0 (3.8GB) │                        │  │
│   │                    │  + mmproj F16      │                        │  │
│   │                    │  (622MB)           │                        │  │
│   │                    └────────┬───────────┘                        │  │
│   │                             │ answer text                        │  │
│   │                             ▼                                    │  │
│   │                    SessionManager.add_turn()                     │  │
│   │                             │                                    │  │
│   │                             ▼                                    │  │
│   │                    Return answer to FastAPI                      │  │
│   └──────────────────────────────────────────────────────────────────┘  │
│                                                                          │
│   ┌──────────────────────────────────────────────────────────────────┐  │
│   │             Background Thread (non-blocking)                     │  │
│   │             GreengrassAlertPublisher                             │  │
│   │             — checks alert keywords in answer                    │  │
│   │             — queues payload if match found                      │  │
│   │             — flushes to IoT Core every 30s when online          │  │
│   └──────────────────────────────────────────────────────────────────┘  │
└──────────────────────────────────────────────────────────────────────────┘
                                    │
                      (Optional — only when internet available)
                                    │
                                    ▼
┌──────────────────────────────────────────────────────────────────────────┐
│                          AWS CLOUD (Optional)                            │
│                                                                          │
│   AWS IoT Core  ◀──  Greengrass IPC  ◀──  GreengrassAlertPublisher      │
│   Topic: visioneo/alerts/{device_id}                                     │
│                                                                          │
│   S3 Bucket: visioneo-alerts                                             │
│   — alert archive for long-term storage and dashboard queries            │
└──────────────────────────────────────────────────────────────────────────┘
```

---

## 2. Component Breakdown

### 2.1 Frontend — Gradio UI (`src/frontend/app.py`)

- **Framework:** Gradio 6.x
- **Port:** 7860
- **Served at:** `http://localhost:7860` (or `http://0.0.0.0:7860` for LAN access)
- **Responsibilities:**
  - Image upload widget — accepts TIFF, PNG, JPG via drag-and-drop or file picker
  - Text input for natural language question
  - Chatbot panel displaying multi-turn conversation history
  - Session state management (`gr.State`) — persists `session_id` and `history` across turns
  - `New Session` button — clears history and calls `DELETE /history/{session_id}`
  - Error status box — surfaces API errors to the user
  - Example queries — pre-populated clickable examples for demo use
- **Communication:** Calls FastAPI via `httpx.post()` with `multipart/form-data` — image as binary file, question and session_id as form fields
- **Gradio 6 compatibility notes:**
  - `theme` argument moved from `gr.Blocks()` constructor to `demo.launch()`
  - `bubble_full_width` removed from `gr.Chatbot()` — use `layout="bubble"` instead

### 2.2 Backend — FastAPI Server (`src/backend/main.py`)

- **Framework:** FastAPI + Uvicorn (ASGI)
- **Port:** 8000
- **Startup:** Uses FastAPI `lifespan` context manager — initialises `VisionEOPipeline` on startup, logs shutdown on exit
- **CORS:** Configured with `allow_origins=["*"]` for local LAN access from any browser
- **Endpoints:**

  | Method | Path | Description |
  |--------|------|-------------|
  | `POST` | `/query` | Submit image + question → answer |
  | `GET` | `/health` | Returns `{status, model_loaded}` |
  | `GET` | `/history/{session_id}` | Returns all turns for a session |
  | `DELETE` | `/history/{session_id}` | Clears a session |

- **Error handling:**
  - `400` — invalid image format, size exceeded, empty question (from `ValueError`)
  - `503` — model not yet loaded (pipeline is `None`)
  - `500` — inference failure (unexpected exception)
- **Streaming:** When `stream=True`, wraps the pipeline generator in `StreamingResponse` with `media_type="text/plain"`

### 2.3 VisionEO Pipeline (`src/model/pipeline.py`)

The central orchestrator. On each query:

1. Calls `validate_image_bytes()` — rejects oversized or invalid files
2. Calls `load_image()` — loads bytes into a PIL RGB image (handles multi-band TIFFs)
3. Calls `_to_data_uri()` — converts PIL image to `data:image/png;base64,...` URI
4. Retrieves conversation history from `SessionManager`
5. Calls `LLMEngine.generate()` or `LLMEngine.stream()` with image URI + question + history
6. Calls `SessionManager.add_turn()` to persist the exchange
7. Returns the answer string (or generator for streaming)

Reads all runtime settings from environment variables (`MODEL_PATH`, `MMPROJ_PATH`, `N_GPU_LAYERS`, `MAX_TOKENS`, `TEMPERATURE`, `CONTEXT_WINDOW`, `SESSION_TTL_MINUTES`, `MAX_TURNS_PER_SESSION`).

### 2.4 Image Processor (`src/model/image_processor.py`)

Handles all image I/O and preprocessing:

- **`load_image(source)`** — accepts `bytes`, `str`, or `Path`. For TIFF paths with rasterio available, calls `_load_tiff()`. Otherwise opens with Pillow and converts to RGB.
- **`_load_tiff(path)`** — opens multi-band GeoTIFF with rasterio. Extracts R/G/B bands by `ColorInterp` tag; falls back to bands 1/2/3. Normalises each band to 0–255 uint8. Returns PIL RGB image.
- **`preprocess(image)`** — resizes to 384×384, converts to tensor, applies ImageNet normalisation. Returns `[1, 3, 384, 384]` tensor for SigLIP (optional standalone path).
- **`validate_image_bytes(data)`** — checks size ≤ 50MB, opens with Pillow to confirm valid image, checks format is in `{.tiff, .tif, .png, .jpg, .jpeg}`.

### 2.5 LLM Engine (`src/model/llm_engine.py`)

Wraps `llama-cpp-python` for Phi-3.5 Vision multimodal inference:

- **Initialisation:**
  - Validates both GGUF and mmproj file paths exist
  - Creates `Llava15ChatHandler` with the mmproj path — this handles image token injection
  - Creates `Llama` instance with `n_ctx`, `n_threads` (defaults to `cpu_count - 1`), `n_gpu_layers`, `logits_all=True`
  - Logs `LLM engine ready.` on success

- **`_build_messages(question, image_uri, history)`** — constructs OpenAI-style messages list:
  - First message: `system` role with ISRO domain expert prompt
  - Prior history turns: `user` / `assistant` pairs (text only — image already contextualised)
  - Final message: `user` role with `image_url` content block (data URI) + `text` content block

- **`generate()`** — calls `create_chat_completion()` synchronously, returns full answer string
- **`stream()`** — calls `create_chat_completion(stream=True)`, yields delta tokens as they are generated
- **Stop tokens:** `["<|end|>", "<|user|>"]` — prevents the model from generating hallucinated follow-up turns

### 2.6 Session Manager (`src/model/session_manager.py`)

In-memory multi-turn conversation store:

- **Storage:** Python dict `{session_id: Session}` — no external dependency
- **Session schema:**
  ```python
  Session:
    session_id: str
    turns: list[Turn]        # [{role, content, timestamp}]
    last_active: float       # Unix timestamp, updated on each add_turn()
  ```
- **`create_session()`** — generates UUID4, initialises empty Session
- **`get_history(session_id)`** — calls `_expire_sessions()` first, returns list of `{role, content}` dicts; returns `[]` for unknown sessions
- **`add_turn(session_id, question, answer)`** — appends user + assistant Turn objects, updates `last_active`, trims to `max_turns * 2` entries if exceeded
- **`_expire_sessions()`** — removes all sessions where `now - last_active > ttl`
- **TTL:** Configurable via `SESSION_TTL_MINUTES` (default: 30 minutes)
- **Max turns:** Configurable via `MAX_TURNS_PER_SESSION` (default: 10 pairs = 20 Turn objects)

### 2.7 Vision Encoder (`src/model/vision_encoder.py`)

Optional standalone SigLIP encoder — **not used in the main inference pipeline**:

- **Model:** `google/siglip-so400m-patch14-384`
- **`encode(image)`** — returns patch-level embeddings `[1, 729, 1152]` (last_hidden_state)
- **`encode_to_pooled(image)`** — returns single pooled embedding `[1, 1152]`
- **Use cases:** Similarity search, image deduplication, retrieval-augmented generation, embedding cache

### 2.8 Greengrass Alert Publisher (`src/edge/greengrass_publisher.py`)

Non-blocking background alert sync:

- **Singleton:** `get_publisher()` returns a module-level singleton
- **Initialisation:** Only activates if `ENABLE_CLOUD_SYNC=true` in `.env`. Tries to connect Greengrass IPC — silently disables if SDK unavailable.
- **`maybe_publish(session_id, image_id, question, answer)`** — checks answer against `ALERT_KEYWORDS = {"flood", "inundation", "drought", "fire", "deforestation", "cyclone"}`. If matched, queues alert payload dict.
- **Flush thread:** Daemon thread running every 30 seconds. Checks `_has_internet()` (HEAD request to `aws.amazon.com`). If online, calls `_flush()` → `_publish()` for each queued payload.
- **`_publish(payload)`** — constructs `PublishToIoTCoreRequest` with `QOS.AT_LEAST_ONCE`, activates operation, waits for result with 5s timeout.
- **Thread safety:** All queue operations protected by `threading.Lock()`

---

## 3. Detailed Data Flow

```
User Action: uploads satellite.tiff + types "Which areas are flooded?"
                                │
                                ▼
              Gradio reads file bytes from temp filepath
              httpx.post("http://localhost:8000/query",
                files={"image": ("satellite.tiff", image_bytes)},
                data={"question": "...", "session_id": "abc-123"})
                                │
                                ▼
              FastAPI /query handler
                │
                ├── await image.read()          → raw bytes
                ├── session_id = "abc-123"       (or generate UUID4)
                │
                ├── pipeline.query(image_bytes, question, session_id)
                │       │
                │       ├── validate_image_bytes(image_bytes)
                │       │       ├── len(data) > 50MB?  → raise ValueError
                │       │       ├── Image.open(BytesIO(data))  → format check
                │       │       └── ext in SUPPORTED_FORMATS?  → ok
                │       │
                │       ├── load_image(image_bytes)
                │       │       └── Image.open(BytesIO(data)).convert("RGB")
                │       │           → PIL Image (RGB mode)
                │       │
                │       ├── _to_data_uri(image)
                │       │       ├── image.save(buf, format="PNG")
                │       │       ├── base64.b64encode(buf.getvalue())
                │       │       └── "data:image/png;base64,<b64str>"
                │       │
                │       ├── sessions.get_history("abc-123")
                │       │       └── [] (first turn)
                │       │
                │       └── llm.generate(question, image_uri, history=[], ...)
                │               │
                │               ├── _build_messages()
                │               │       ├── {"role":"system", "content": SYSTEM_PROMPT}
                │               │       └── {"role":"user", "content": [
                │               │               {"type":"image_url", "image_url":{"url": data_uri}},
                │               │               {"type":"text", "text": "Which areas are flooded?"}
                │               │           ]}
                │               │
                │               └── llm.create_chat_completion(messages, max_tokens=512, temp=0.2)
                │                       → Phi-3.5 Vision processes image + question
                │                       → returns {"choices":[{"message":{"content":"The central..."}}]}
                │
                ├── sessions.add_turn("abc-123", question, answer)
                │       └── appends user + assistant Turn objects
                │
                └── return QueryResponse(session_id="abc-123", answer="The central...")
                                │
                                ▼
              FastAPI returns 200 JSON
              Gradio receives response.json()["answer"]
              Gradio appends [question, answer] to chatbot history
              Answer displayed in chat panel
                                │
                    (background — non-blocking)
                                │
              GreengrassAlertPublisher.maybe_publish(...)
                  "flood" in answer.lower() → True
                  payload queued → published to IoT Core at next flush
```

---

## 4. Module Reference

```
src/
├── __init__.py
├── model/
│   ├── __init__.py
│   ├── image_processor.py
│   │   ├── load_image(source: bytes|str|Path) → Image.Image
│   │   ├── _load_tiff(path: Path) → Image.Image
│   │   ├── preprocess(image: Image.Image) → torch.Tensor  [1,3,384,384]
│   │   └── validate_image_bytes(data: bytes) → tuple[bool, str]
│   │
│   ├── vision_encoder.py
│   │   └── class VisionEncoder
│   │       ├── __init__(model_id, device)
│   │       ├── encode(image) → Tensor [1, 729, 1152]
│   │       └── encode_to_pooled(image) → Tensor [1, 1152]
│   │
│   ├── llm_engine.py
│   │   └── class LLMEngine
│   │       ├── __init__(model_path, mmproj_path, n_ctx, n_threads, n_gpu_layers)
│   │       ├── _build_messages(question, image_uri, history) → list[dict]
│   │       ├── generate(question, image_uri, history, max_tokens, temperature) → str
│   │       └── stream(question, image_uri, history, max_tokens, temperature) → Generator[str]
│   │
│   ├── pipeline.py
│   │   ├── _to_data_uri(image: Image.Image) → str
│   │   └── class VisionEOPipeline
│   │       ├── __init__()
│   │       └── query(image_bytes, question, session_id, stream) → str | Generator
│   │
│   └── session_manager.py
│       ├── @dataclass Turn(role, content, timestamp)
│       ├── @dataclass Session(session_id, turns, last_active)
│       └── class SessionManager
│           ├── __init__(ttl_minutes, max_turns)
│           ├── create_session() → str
│           ├── get_history(session_id) → list[dict]
│           ├── add_turn(session_id, question, answer)
│           ├── clear_session(session_id)
│           └── _expire_sessions()
│
├── backend/
│   ├── __init__.py
│   └── main.py
│       ├── lifespan(app) — initialises pipeline on startup
│       ├── GET  /health → HealthResponse
│       ├── POST /query  → QueryResponse | StreamingResponse
│       ├── GET  /history/{session_id} → HistoryResponse
│       └── DELETE /history/{session_id} → dict
│
├── frontend/
│   ├── __init__.py
│   └── app.py
│       ├── query_visioneo(image_path, question, session_id, history)
│       ├── clear_session(session_id)
│       └── demo — Gradio Blocks UI definition
│
└── edge/
    ├── __init__.py
    └── greengrass_publisher.py
        ├── _is_alert(answer) → bool
        ├── _has_internet() → bool
        ├── class GreengrassAlertPublisher
        │   ├── __init__()
        │   ├── _init_client()
        │   ├── _start_flush_thread()
        │   ├── _flush_loop()
        │   ├── _flush()
        │   ├── _publish(payload)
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
│               Turn(role="user",      content="Which areas are flooded?",  timestamp=...)
│               Turn(role="assistant", content="The central portion...",     timestamp=...)
│               Turn(role="user",      content="How many hectares?",         timestamp=...)
│               Turn(role="assistant", content="Approximately 45,000...",    timestamp=...)
│           ]
│
└── "9b2d4f1a-..." → Session (different user / different image)

TTL expiry: _expire_sessions() called on every get_history()
  → removes sessions where now - last_active > ttl_seconds

Turn trimming: enforced on every add_turn()
  → if len(turns) > max_turns * 2:
       turns = turns[-(max_turns * 2):]   # keep most recent N pairs
```

Sessions are never persisted to disk — they live only in process memory. A server restart clears all sessions. For persistence across restarts, the `SessionManager` could be extended to back the dict with Redis or SQLite.

---

## 6. Multimodal Inference Design

Phi-3.5 Vision uses a **clip-style multimodal projector (mmproj)** that maps visual patch features into the LLM's token embedding space. This allows the text model to process image content inline with text tokens.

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
  → runs CLIP vision encoder (mmproj)
  → produces image token sequence
  → injects into Phi-3.5 context window alongside text tokens
       │
       ▼
Phi-3.5 LLM (llama.cpp, CPU, AVX2)
  → processes image tokens + system prompt + conversation history + question
  → autoregressive generation (max_tokens=512, temp=0.2)
  → stops at <|end|> or <|user|>
       │
       ▼
answer: "The central and eastern districts show significant water inundation..."
```

The `n_ctx_seq < n_ctx_train` warning (`4096 < 131072`) is expected — we deliberately cap context at 4096 tokens for fast edge inference. The full 128k context window would require significantly more RAM and increase first-token latency.

---

## 7. Alert Pipeline Design

```
After each inference:
─────────────────────────────────────────────────────────
answer = "Significant flood inundation visible in central zone..."

GreengrassAlertPublisher.maybe_publish(
    session_id="3f7a...",
    image_id="satellite.tiff",
    question="Which areas are flooded?",
    answer=answer
)
    │
    ├── _is_alert(answer)
    │       → "flood" in answer.lower() → True
    │
    └── queue.append({
            "alert_id":   "3f7a1c2e-1717999999",
            "device_id":  "visioneo-edge-001",
            "timestamp":  "2026-06-10T14:52:57+00:00",
            "image_id":   "satellite.tiff",
            "question":   "Which areas are flooded?",
            "answer":     "Significant flood inundation...",
            "alert_level": "HIGH"
        })

Background flush thread (every 30 seconds):
─────────────────────────────────────────────────────────
    _has_internet()
        → httpx.get("https://aws.amazon.com", timeout=3.0)
        → True / False

    If True:
        _flush() → for each payload → _publish()
            PublishToIoTCoreRequest(
                topic_name="visioneo/alerts/visioneo-edge-001",
                qos=QOS.AT_LEAST_ONCE,
                payload=json.dumps(payload).encode()
            )
            op.activate(request)
            op.get_response().result(timeout=5.0)
```

Alert keywords detected: `flood`, `inundation`, `drought`, `fire`, `deforestation`, `cyclone`

---

## 8. Deployment Architecture

### 8.1 Native (Primary — Recommended)

```
Edge Device (Laptop / Jetson Nano / Intel NUC)
│
├── OS: Linux (Ubuntu 20.04+ / Kali) or macOS 12+
│
├── Python 3.11–3.13 virtual environment
│   └── venv/
│       ├── llama-cpp-python 0.3.28 (CPU build, AVX2)
│       ├── fastapi + uvicorn
│       ├── gradio 6.x
│       ├── rasterio, torch, transformers
│       └── ...
│
├── Process 1: uvicorn src.backend.main:app --port 8000
│   └── Holds Phi-3.5 GGUF model in RAM (~5 GB)
│
├── Process 2: python src/frontend/app.py
│   └── Gradio UI on :7860
│
└── models/
    ├── Phi-3.5-3.8B-vision-instruct-Q8_0.gguf        (3.8 GB)
    └── Phi-3.5-3.8B-vision-instruct-mmproj-F16.gguf  (622 MB)
```

Both processes are managed by `scripts/start.py` which:
- Launches uvicorn as a subprocess
- Polls `GET /health` every 2 seconds until model is loaded
- Launches Gradio as a subprocess
- Handles `KeyboardInterrupt` and terminates both processes cleanly

### 8.2 Docker Compose

```
docker-compose up --build
│
├── visioneo-api  (container)
│   ├── Image: python:3.11-slim + GDAL + llama-cpp CPU build
│   ├── Port:  8000:8000
│   ├── Volumes:
│   │   ├── ./models:/app/models      ← GGUF weights (not in image)
│   │   ├── ./configs:/app/configs    ← .env config
│   │   ├── ./logs:/app/logs          ← log persistence
│   │   └── ./data:/app/data          ← dataset mount
│   └── Command: uvicorn src.backend.main:app --host 0.0.0.0 --port 8000
│
└── visioneo-ui   (container)
    ├── Port:  7860:7860
    ├── Depends on: visioneo-api
    └── Command: python src/frontend/app.py
```

Model weights are never baked into the Docker image — they are bind-mounted from the host `models/` directory to keep image size manageable.

### 8.3 Port Reference

| Service | Port | Protocol | Description |
|---------|------|----------|-------------|
| FastAPI | 8000 | HTTP | REST API — inference, health, history |
| Gradio | 7860 | HTTP | Web UI — browser access |

---

## 9. Technology Stack

| Layer | Technology | Version | Why Chosen |
|-------|-----------|---------|------------|
| LLM | Microsoft Phi-3.5 Vision | 3.8B params | Best-in-class open multimodal at 3.8B; native image+text in single pass |
| Vision Projector | mmproj F16 GGUF | 622 MB | Maps visual patches into LLM token space; required for Phi-3.5 Vision |
| Vision Encoder (optional) | Google SigLIP so400m-patch14-384 | — | State-of-art satellite image embeddings for retrieval use cases |
| LLM Runtime | llama-cpp-python | 0.3.28 | Optimised C++ inference, AVX2 CPU path, GGUF format support, Python bindings |
| Quantization | GGUF Q8_0 | 3.8 GB | High quality (8-bit), runs on 8 GB RAM, no GPU required |
| Fine-tuning | QLoRA (HuggingFace PEFT) | 0.13.2 | Trains LoRA adapters in 4-bit; fits on single 16GB GPU |
| Backend | FastAPI + Uvicorn | ≥0.111.0 | Async ASGI, multipart upload, automatic OpenAPI docs |
| Frontend | Gradio | 6.x | Zero-JS ML UI, chat widget, image upload, session state |
| Image I/O | rasterio + Pillow | ≥1.3.0 | rasterio handles multi-band GeoTIFF; Pillow handles PNG/JPG |
| Tensor ops | PyTorch | ≥2.6.0 | Image tensor preprocessing for SigLIP path |
| Edge Cloud | AWS IoT Greengrass v2 | — | ISRO-compliant edge-to-cloud; works intermittently offline |
| HTTP Client | httpx | ≥0.27.0 | Async-capable HTTP client for Gradio→API calls |
| Logging | loguru | ≥0.7.0 | Structured logging with file rotation |
| Containerization | Docker + Compose | — | Reproducible deployment across environments |

---

## 10. Design Decisions & Rationale

### Why Phi-3.5 Vision instead of LLaVA or InternVL?
Phi-3.5 Vision at 3.8B parameters delivers competitive multimodal performance while being small enough to load fully into 8 GB RAM at Q8_0 quantization. It has native ISRO-domain terminology in its training data (satellite imagery, disaster response) and supports a 128k context window for long multi-turn sessions.

### Why GGUF Q8_0 and not Q4_K_M?
Q8_0 (8-bit quantization) preserves significantly more model quality than Q4_K_M, at the cost of ~1.6x larger file size. For satellite image analysis — a domain requiring precise factual claims — the quality difference is material. Q4_K_M (~2.2 GB) is an alternative if RAM is constrained to 8 GB.

### Why llama-cpp-python and not transformers + HuggingFace?
llama-cpp-python runs GGUF models directly in optimised C++ with AVX2 CPU instructions. On a Ryzen 7 4800HS (15 threads), this delivers 8–15 tokens/sec — roughly 3–5x faster than running the same model through PyTorch on CPU. It also uses less RAM (no gradient graph overhead).

### Why base64 data URI instead of passing image file path to llama-cpp?
The `Llava15ChatHandler` in llama-cpp-python accepts images via the OpenAI-compatible `image_url` field, which expects a URL or data URI. Embedding the image as a base64 PNG data URI is the most portable approach — it works identically whether the image originated as a TIFF, JPG, or PNG and avoids filesystem path concerns in Docker deployments.

### Why not persist sessions to disk?
For an edge inference tool, in-memory sessions are sufficient and add zero latency. The 30-minute TTL and 10-turn limit keep memory usage bounded. If session persistence across restarts is needed, the `SessionManager` can be backed by SQLite with minimal changes to `add_turn()` and `get_history()`.

### Why non-blocking alert publishing?
Inference latency is the primary user experience concern. Blocking the inference response on a network call to AWS IoT Core (which may be unavailable in the field) would make the system unusable in offline scenarios. The background thread + queue pattern ensures alerts are eventually delivered when connectivity returns, with zero impact on response time.
