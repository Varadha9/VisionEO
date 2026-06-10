# VisionEO — Operational Workflows
**Version:** 2.0 | **Date:** June 2026

---

## Table of Contents

- [Workflow 1: System Startup](#workflow-1-system-startup)
- [Workflow 2: Inference Pipeline (Single Query)](#workflow-2-inference-pipeline-single-query)
- [Workflow 3: Multi-Turn Conversation](#workflow-3-multi-turn-conversation)
- [Workflow 4: Streaming Response](#workflow-4-streaming-response)
- [Workflow 5: Alert Detection & Cloud Sync](#workflow-5-alert-detection--cloud-sync)
- [Workflow 6: Fine-Tuning Pipeline](#workflow-6-fine-tuning-pipeline)
- [Workflow 7: Edge Deployment (First-Time Setup)](#workflow-7-edge-deployment-first-time-setup)
- [Workflow 8: Docker Deployment](#workflow-8-docker-deployment)
- [Workflow 9: Session Expiry & Cleanup](#workflow-9-session-expiry--cleanup)
- [Workflow 10: Error Handling Paths](#workflow-10-error-handling-paths)

---

## Workflow 1: System Startup

Describes the full sequence from running `python scripts/start.py` to a ready system.

```
User runs: python scripts/start.py
                    │
                    ▼
┌──────────────────────────────────────────────────────────────┐
│  start.py: Launch FastAPI subprocess                         │
│                                                              │
│  subprocess.Popen([                                          │
│      sys.executable, "-m", "uvicorn",                        │
│      "src.backend.main:app",                                 │
│      "--host", "0.0.0.0",                                    │
│      "--port", "8000",                                       │
│      "--reload"                                              │
│  ])                                                          │
└──────────────────────────┬───────────────────────────────────┘
                           │
                           ▼
┌──────────────────────────────────────────────────────────────┐
│  FastAPI lifespan startup                                    │
│                                                              │
│  1. load_dotenv("configs/.env")                              │
│     → reads MODEL_PATH, MMPROJ_PATH, N_GPU_LAYERS, etc.      │
│                                                              │
│  2. VisionEOPipeline.__init__()                              │
│     → LLMEngine.__init__()                                   │
│         → validates model file paths exist                   │
│         → n_threads = cpu_count() - 1  (e.g. 15 on 16-core) │
│         → Llava15ChatHandler(clip_model_path=mmproj_path)    │
│         → Llama(model_path, chat_handler, n_ctx=4096,        │
│                 n_threads=15, n_gpu_layers=0)                │
│         → loads 3.8GB GGUF into RAM (~10 seconds)            │
│         → logs "LLM engine ready."                           │
│     → SessionManager.__init__(ttl=30min, max_turns=10)       │
│     → logs "VisionEO pipeline initialised."                  │
│                                                              │
│  3. FastAPI: "Application startup complete."                 │
│     → /health now returns model_loaded: true                 │
└──────────────────────────┬───────────────────────────────────┘
                           │
                           ▼
┌──────────────────────────────────────────────────────────────┐
│  start.py: wait_for_api() polling loop                       │
│                                                              │
│  every 2 seconds:                                            │
│    httpx.get("http://localhost:8000/health", timeout=2.0)    │
│    → status_code == 200 → "API is ready."                    │
└──────────────────────────┬───────────────────────────────────┘
                           │
                           ▼
┌──────────────────────────────────────────────────────────────┐
│  start.py: Launch Gradio UI subprocess                       │
│                                                              │
│  subprocess.Popen([sys.executable, "src/frontend/app.py"])   │
│  → Gradio loads, binds to :7860                              │
│  → logs "Running on local URL: http://0.0.0.0:7860"          │
└──────────────────────────┬───────────────────────────────────┘
                           │
                           ▼
         System fully ready
         API  → http://localhost:8000
         UI   → http://localhost:7860

         Expected terminal output:
         ─────────────────────────────────────────────────────
         INFO | Waiting for API at http://localhost:8000...
         INFO | Uvicorn running on http://0.0.0.0:8000
         INFO | Initialising VisionEO pipeline...
         INFO | Loading GGUF: Phi-3.5-3.8B-vision-instruct-Q8_0.gguf
               | mmproj: Phi-3.5-3.8B-vision-instruct-mmproj-F16.gguf
               | threads=15 | gpu_layers=0
         INFO | LLM engine ready.
         INFO | VisionEO pipeline initialised.
         INFO | Application startup complete.
         INFO | API is ready.
         INFO | VisionEO is running:
         INFO |   API  → http://localhost:8000
         INFO |   UI   → http://localhost:7860
         * Running on local URL: http://0.0.0.0:7860
         ─────────────────────────────────────────────────────
```

**Shutdown:**
```
User presses Ctrl+C
→ start.py catches KeyboardInterrupt
→ api_proc.terminate()
→ ui_proc.terminate()
→ both processes exit cleanly
```

---

## Workflow 2: Inference Pipeline (Single Query)

Full request lifecycle from user action to displayed answer.

```
STEP 1 — User Interaction (Browser, http://localhost:7860)
───────────────────────────────────────────────────────────
  User drags flood_assam.tiff onto image upload widget
  User types: "Which areas appear to be flooded?"
  User clicks "Analyse" button (or presses Enter)

STEP 2 — Gradio Frontend (src/frontend/app.py)
───────────────────────────────────────────────────────────
  query_visioneo(
      image_path="/tmp/gradio_tmp/flood_assam.tiff",
      question="Which areas appear to be flooded?",
      session_id="",   ← empty on first query
      history=[]
  )

  session_id = str(uuid.uuid4())   → "3f7a1c2e-..."
  image_bytes = open(image_path, "rb").read()

  httpx.post(
      "http://localhost:8000/query",
      files={"image": ("flood_assam.tiff", image_bytes)},
      data={
          "question":   "Which areas appear to be flooded?",
          "session_id": "3f7a1c2e-..."
      },
      timeout=60.0
  )

STEP 3 — FastAPI /query handler (src/backend/main.py)
───────────────────────────────────────────────────────────
  image_bytes = await image.read()   ← raw bytes
  session_id  = "3f7a1c2e-..."       ← from form data

  pipeline.query(
      image_bytes=image_bytes,
      question="Which areas appear to be flooded?",
      session_id="3f7a1c2e-...",
      stream=False
  )

STEP 4 — Input Validation (src/model/image_processor.py)
───────────────────────────────────────────────────────────
  validate_image_bytes(image_bytes)
      len(data) = 2,847,392 bytes  < 50MB  ✓
      Image.open(BytesIO(data))    → format="TIFF"  ✓
      ext = ".tiff"  in SUPPORTED_FORMATS  ✓
      → returns (True, "")

  question.strip() = "Which areas appear to be flooded?"
      → not empty  ✓

STEP 5 — Image Loading & Preprocessing (src/model/image_processor.py)
───────────────────────────────────────────────────────────
  load_image(image_bytes)
      Image.open(BytesIO(image_bytes))
      → img.format = "TIFF"
      → .convert("RGB")
      → PIL Image, mode=RGB, size=(800, 600)

STEP 6 — Base64 Data URI Conversion (src/model/pipeline.py)
───────────────────────────────────────────────────────────
  _to_data_uri(image)
      buf = BytesIO()
      image.save(buf, format="PNG")   ← always save as PNG
      b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
      → "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAA..."

STEP 7 — Session History Lookup (src/model/session_manager.py)
───────────────────────────────────────────────────────────
  sessions.get_history("3f7a1c2e-...")
      _expire_sessions()   ← cleanup pass
      session not found    → return []

STEP 8 — LLM Message Construction (src/model/llm_engine.py)
───────────────────────────────────────────────────────────
  _build_messages(
      question="Which areas appear to be flooded?",
      image_uri="data:image/png;base64,...",
      history=[]
  )

  → messages = [
      {
        "role": "system",
        "content": "You are VisionEO, an expert satellite image analyst
                    specialising in ISRO Earth Observation imagery..."
      },
      {
        "role": "user",
        "content": [
            {
              "type": "image_url",
              "image_url": {"url": "data:image/png;base64,..."}
            },
            {
              "type": "text",
              "text": "Which areas appear to be flooded?"
            }
        ]
      }
  ]

STEP 9 — LLM Inference (src/model/llm_engine.py → llama-cpp-python)
───────────────────────────────────────────────────────────
  llm.create_chat_completion(
      messages=messages,
      max_tokens=512,
      temperature=0.2,
      stop=["<|end|>", "<|user|>"]
  )

  Internally:
    Llava15ChatHandler decodes base64 PNG
    → runs CLIP mmproj (Phi-3.5-vision-mmproj-F16.gguf)
    → produces image token sequence
    → injects into Phi-3.5 context with system prompt + question
    → llama.cpp autoregressive generation (~15–20s first token)
    → stops at <|end|>

  → response["choices"][0]["message"]["content"]
    = "The image shows significant water inundation in the central
       and eastern lowland areas. The darker blue-grey regions
       indicate standing water, consistent with flood conditions.
       The affected zone covers approximately the lower portions
       of what appears to be 2–3 administrative districts. Road
       corridors in the lower section of the frame appear to be
       submerged or inaccessible."

STEP 10 — Session Storage (src/model/session_manager.py)
───────────────────────────────────────────────────────────
  sessions.add_turn(
      session_id="3f7a1c2e-...",
      question="Which areas appear to be flooded?",
      answer="The image shows significant water inundation..."
  )
  → appends Turn(role="user",      content="Which areas...")
  → appends Turn(role="assistant", content="The image shows...")
  → session.last_active = time.time()

STEP 11 — Response (FastAPI → Gradio → Browser)
───────────────────────────────────────────────────────────
  FastAPI returns:
  {
    "session_id": "3f7a1c2e-...",
    "answer": "The image shows significant water inundation..."
  }

  Gradio receives response.json()
  history.append(["Which areas appear to be flooded?", "The image shows..."])
  → chatbot panel updated with new turn
  → question input cleared
  → session_state updated to "3f7a1c2e-..."

Total time (CPU-only, Ryzen 7 4800HS): ~30–50 seconds
```

---

## Workflow 3: Multi-Turn Conversation

Demonstrates how context is retained across follow-up questions.

```
─── Turn 1 ───────────────────────────────────────────────────
Image: flood_assam.tiff (uploaded once, referenced throughout)
User:  "Which areas appear to be flooded?"
System: "The image shows significant water inundation in the
         central and eastern lowland areas..."

Session state after Turn 1:
  session_id = "3f7a1c2e-..."
  turns = [
    Turn(role="user",      content="Which areas appear to be flooded?")
    Turn(role="assistant", content="The image shows significant water...")
  ]

─── Turn 2 ───────────────────────────────────────────────────
User:  "What is the estimated affected area in hectares?"
       (no new image upload needed — same session)

LLM context built:
  [SYSTEM] You are VisionEO...
  [IMAGE]  data:image/png;base64,...   ← same image, re-injected
  [USER]   "Which areas appear to be flooded?"
  [ASST]   "The image shows significant water inundation..."
  [USER]   "What is the estimated affected area in hectares?"

System: "Based on the extent of inundation visible, the affected
         area is approximately 40,000–55,000 hectares, assuming
         a standard GSD for LISS-III imagery at this scale."

─── Turn 3 ───────────────────────────────────────────────────
User:  "Are any roads or railway lines visible under water?"

System: "Yes — two road corridors running roughly east-west are
         visible in the lower third of the image. Both appear
         to be submerged or adjacent to waterlogged areas.
         No railway infrastructure is clearly identifiable
         in this portion of the scene."

─── Turn 4 ───────────────────────────────────────────────────
User:  "Which ISRO satellite sensor likely captured this image?"

System: "The image characteristics — spatial resolution, band
         combination, and coverage area — are consistent with
         Resourcesat-2 LISS-III imagery. LISS-III provides
         23.5m spatial resolution across green, red, NIR,
         and SWIR bands, commonly used for flood mapping."

─── Turn 10 (max turns reached) ──────────────────────────────
SessionManager detects len(turns) > max_turns * 2 (20 entries)
→ turns = turns[-20:]   ← trims oldest 2 entries (1 pair)
→ context window rolls forward

─── Session Expiry ───────────────────────────────────────────
After 30 minutes of inactivity:
  next get_history() call triggers _expire_sessions()
  → session "3f7a1c2e-..." removed from dict
  → subsequent query with same session_id → history = []
     (new implicit session starts)
```

---

## Workflow 4: Streaming Response

When a client requests token-by-token streaming (e.g., for a progressive UI).

```
Client sends POST /query with stream=True

FastAPI handler:
  pipeline.query(..., stream=True)
  → returns generator _streamed()

  return StreamingResponse(gen, media_type="text/plain")

Pipeline generator (_streamed):
  for token in llm.stream(question, image_uri, history, ...):
      full_answer += token
      yield token              ← each token sent to client immediately
  sessions.add_turn(...)       ← called once, after all tokens yielded

Client receives:
  "The"                        ← token 1
  " image"                     ← token 2
  " shows"                     ← token 3
  " significant"               ← token 4
  ...                          ← continues until <|end|>

Note: The Gradio UI in VisionEO uses non-streaming mode by default
(stream=False) and displays the complete answer at once.
Streaming is available via the REST API for custom clients.
```

---

## Workflow 5: Alert Detection & Cloud Sync

Background alert pipeline — runs entirely non-blocking after inference.

```
Inference completes:
  answer = "Significant flood inundation visible in the central
            corridor. Multiple villages appear submerged."

GreengrassAlertPublisher.maybe_publish(
    session_id="3f7a1c2e-...",
    image_id="flood_assam.tiff",
    question="Which areas are flooded?",
    answer=answer
)

_is_alert(answer):
  ALERT_KEYWORDS = {"flood", "inundation", "drought", "fire",
                    "deforestation", "cyclone"}
  "flood" in answer.lower()       → True
  "inundation" in answer.lower()  → True
  → returns True

payload = {
    "alert_id":    "3f7a1c2e-1749560577",
    "device_id":   "visioneo-edge-001",
    "timestamp":   "2026-06-10T09:22:57+00:00",
    "image_id":    "flood_assam.tiff",
    "question":    "Which areas are flooded?",
    "answer":      "Significant flood inundation visible...",
    "alert_level": "HIGH"
}

with self._lock:
    self._queue.append(payload)

────────────────────────────────────────────────────────
Background flush thread (daemon, runs every 30 seconds):

time.sleep(30)
if self._queue and _has_internet():

    _has_internet():
        httpx.get("https://aws.amazon.com", timeout=3.0)
        → 200 OK → True

    _flush():
        with self._lock:
            pending = self._queue[:]
            self._queue.clear()

        for alert in pending:
            _publish(alert)

    _publish(payload):
        request = PublishToIoTCoreRequest(
            topic_name="visioneo/alerts/visioneo-edge-001",
            qos=QOS.AT_LEAST_ONCE,
            payload=json.dumps(payload).encode()
        )
        op = client.new_publish_to_iot_core()
        op.activate(request)
        op.get_response().result(timeout=5.0)
        → INFO | Alert published to visioneo/alerts/visioneo-edge-001

────────────────────────────────────────────────────────
If offline:
    _has_internet() → False
    _flush() not called
    payload remains in queue
    → retried at next 30-second interval

If ENABLE_CLOUD_SYNC=false (default):
    maybe_publish() returns immediately without queuing
    No background thread started
    Zero impact on inference
```

---

## Workflow 6: Fine-Tuning Pipeline

Full workflow from raw ISRO imagery to a deployable GGUF model.

```
STEP 1 — Dataset Collection
───────────────────────────────────────────────────────────
Source 1: ISRO Bhoonidhi (https://bhoonidhi.nrsc.gov.in)
  → Register / login
  → Search: Resourcesat-2 LISS-III, date range 2023–2024
  → Filter by: flood scenes (Assam, Bihar, Kerala, Odisha)
  → Download GeoTIFF files → save to data/raw/

Source 2: NASA EarthData (https://earthdata.nasa.gov)
  → Search: MODIS flood extent, Sentinel-1 SAR flood
  → Download → save to data/raw/

Source 3: UC Merced Land Use Dataset
  → wget http://weegee.vision.ucmerced.edu/datasets/UCMerced_LandUse.zip
  → unzip → data/raw/ucmerced/

STEP 2 — Dataset Labelling
───────────────────────────────────────────────────────────
For each image, create a JSON record following §6.1 schema:

{
  "image_id": "RESOURCESAT2_LISS3_20240815_ASSAM_001",
  "image_path": "data/raw/resourcesat2_assam_20240815.tiff",
  "source": "ISRO Bhoonidhi",
  "sensor": "LISS-III",
  "acquisition_date": "2024-08-15",
  "region": "Assam, India",
  "category": "flood_inundation",
  "qa_pairs": [
    {
      "question": "Which districts appear to be flooded in this image?",
      "answer": "The image shows significant water inundation..."
    },
    {
      "question": "What percentage of the agricultural land is submerged?",
      "answer": "Approximately 40–50% of visible agricultural..."
    },
    {
      "question": "Are there visible road disruptions due to flooding?",
      "answer": "Yes, two major road corridors appear..."
    }
  ]
}

Collect 500+ records → save to data/processed/qa_dataset.json
[
    { record 1 },
    { record 2 },
    ...
]

STEP 3 — Run Fine-Tuning
───────────────────────────────────────────────────────────
Hardware: 16GB GPU (Google Colab A100 or local NVIDIA A100/3090)

python scripts/finetune.py \
    --dataset data/processed/qa_dataset.json \
    --output_dir models/phi3-vision-isro-finetuned \
    --epochs 3

Internally:
  1. BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4")
  2. AutoModelForCausalLM.from_pretrained("microsoft/Phi-3-vision-128k-instruct",
         quantization_config=bnb_config, device_map="auto")
  3. AutoProcessor.from_pretrained("microsoft/Phi-3-vision-128k-instruct")
  4. prepare_model_for_kbit_training(model)
  5. LoraConfig(r=16, lora_alpha=32,
         target_modules=["q_proj","k_proj","v_proj","o_proj"],
         lora_dropout=0.05)
  6. get_peft_model(model, lora_config)
  7. TrainingArguments(
         num_train_epochs=3,
         per_device_train_batch_size=1,
         gradient_accumulation_steps=4,
         learning_rate=2e-4,
         lr_scheduler_type="cosine",
         bf16=True
     )
  8. Trainer.train()
  9. model.save_pretrained("models/phi3-vision-isro-finetuned/lora_adapter")

STEP 4 — Merge LoRA Adapter
───────────────────────────────────────────────────────────
from peft import PeftModel
from transformers import AutoModelForCausalLM

base = AutoModelForCausalLM.from_pretrained(
    "microsoft/Phi-3-vision-128k-instruct",
    torch_dtype=torch.float16
)
model = PeftModel.from_pretrained(base, "models/phi3-vision-isro-finetuned/lora_adapter")
merged = model.merge_and_unload()
merged.save_pretrained("models/phi3-vision-isro-finetuned/merged")

STEP 5 — Quantize to GGUF
───────────────────────────────────────────────────────────
git clone https://github.com/ggerganov/llama.cpp
cd llama.cpp && pip install -r requirements.txt

python convert_hf_to_gguf.py \
    ../models/phi3-vision-isro-finetuned/merged \
    --outfile ../models/phi3-vision-isro-Q4_K_M.gguf \
    --outtype q4_k_m

STEP 6 — Deploy Fine-Tuned Model
───────────────────────────────────────────────────────────
# Update configs/.env:
MODEL_PATH=models/phi3-vision-isro-Q4_K_M.gguf

# Restart:
python scripts/start.py
```

---

## Workflow 7: Edge Deployment (First-Time Setup)

Complete setup sequence on a fresh edge device.

```
STEP 1 — System Prerequisites
───────────────────────────────────────────────────────────
Ubuntu 22.04 / Kali Linux:
  sudo apt update
  sudo apt install -y python3.11 python3.11-venv python3-pip \
                      libgdal-dev gdal-bin build-essential cmake

macOS:
  brew install python@3.11 gdal cmake

STEP 2 — Clone Repository
───────────────────────────────────────────────────────────
git clone https://github.com/[team]/VisionEO
cd VisionEO

STEP 3 — Python Virtual Environment
───────────────────────────────────────────────────────────
python3.11 -m venv venv
source venv/bin/activate          # Linux / macOS
# venv\Scripts\activate           # Windows WSL2

STEP 4 — Install Python Dependencies
───────────────────────────────────────────────────────────
pip install -r requirements.txt

# ── CPU-only systems (NO NVIDIA GPU / CUDA): ──────────────
# Default PyPI llama-cpp-python is CUDA-compiled.
# Rebuild from source as CPU-only:

pip install scikit-build-core cmake ninja
CMAKE_ARGS="-DGGML_CUDA=OFF -DGGML_METAL=OFF" \
    pip install llama-cpp-python==0.3.28 --no-cache-dir

# ── GPU systems (NVIDIA with CUDA 12.4): ──────────────────
# pip install llama-cpp-python[cuda] \
#     --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cu124

STEP 5 — Download Models
───────────────────────────────────────────────────────────
python scripts/setup.py

Downloads to models/:
  Phi-3.5-3.8B-vision-instruct-Q8_0.gguf        (3.8 GB, ~20 min)
  Phi-3.5-3.8B-vision-instruct-mmproj-F16.gguf  (622 MB, ~5 min)

Also creates:
  data/raw/, data/processed/, data/labels/, logs/
  configs/.env  (copied from .env.example)

STEP 6 — Configure Environment
───────────────────────────────────────────────────────────
# Edit configs/.env if defaults need changing:
nano configs/.env

# Key settings for CPU-only deployment:
N_GPU_LAYERS=0
MODEL_PATH=models/Phi-3.5-3.8B-vision-instruct-Q8_0.gguf
MMPROJ_PATH=models/Phi-3.5-3.8B-vision-instruct-mmproj-F16.gguf

STEP 7 — Verify Setup
───────────────────────────────────────────────────────────
# Verify models exist:
ls -lh models/

# Verify imports work:
python -c "from src.model.pipeline import VisionEOPipeline; print('OK')"
python -c "from src.backend.main import app; print('OK')"
python -c "from src.frontend.app import demo; print('OK')"

# Run unit tests:
pytest tests/ -v
# Expected: 8 passed

STEP 8 — Start System
───────────────────────────────────────────────────────────
python scripts/start.py

→ Open http://localhost:7860 in browser
→ Upload satellite image → type query → click Analyse
```

---

## Workflow 8: Docker Deployment

```
STEP 1 — Prerequisites
───────────────────────────────────────────────────────────
docker --version         # Docker 24.0+
docker compose version   # Compose v2.x

# Models must be pre-downloaded (not in image):
ls models/   # both .gguf files must exist

STEP 2 — Build & Start
───────────────────────────────────────────────────────────
docker compose up --build

# Build phase (~5–10 min):
  → FROM python:3.11-slim
  → apt install build-essential cmake libgdal-dev gdal-bin wget
  → pip install -r requirements.txt (includes CPU llama-cpp-python)
  → COPY . .

# Start phase:
  → visioneo-api  starts: uvicorn src.backend.main:app --host 0.0.0.0 --port 8000
  → visioneo-ui   starts: python src/frontend/app.py
                           (depends_on: visioneo-api)

STEP 3 — Volume Mounts
───────────────────────────────────────────────────────────
./models:/app/models      ← GGUF weights (read-only access from container)
./configs:/app/configs    ← .env config (editable on host)
./logs:/app/logs          ← log files persist on host
./data:/app/data          ← dataset directory

STEP 4 — Access
───────────────────────────────────────────────────────────
API:  http://localhost:8000
UI:   http://localhost:7860

STEP 5 — Stop
───────────────────────────────────────────────────────────
Ctrl+C  or  docker compose down

STEP 6 — Rebuild after code changes
───────────────────────────────────────────────────────────
docker compose up --build
# (models are not re-downloaded — they're mounted volumes)
```

---

## Workflow 9: Session Expiry & Cleanup

```
Normal session lifecycle:
────────────────────────────────────────────────────────────
T+0:00   User submits first query → session "abc-123" created
T+0:00   add_turn() → last_active = T+0:00

T+5:00   User asks follow-up → add_turn() → last_active = T+5:00
T+8:00   User asks follow-up → add_turn() → last_active = T+8:00
T+38:00  User returns, submits query with session_id="abc-123"
         get_history("abc-123")
           → _expire_sessions()
           → now - last_active = 30 min → session expired
           → "abc-123" removed from dict
           → returns []
         query proceeds with empty history
         new turn added → session "abc-123" re-created implicitly

Explicit clear:
────────────────────────────────────────────────────────────
User clicks "New Session" button in UI
→ Gradio calls clear_session(session_id)
    → httpx.delete("http://localhost:8000/history/abc-123")
    → pipeline.sessions.clear_session("abc-123")
    → session removed from dict
→ Gradio resets: history=[], session_id=new UUID4, error=""

Max turns reached:
────────────────────────────────────────────────────────────
MAX_TURNS_PER_SESSION = 10  (10 question-answer pairs)

After 10th add_turn():
  len(turns) = 21 > max_turns * 2 (20)
  → turns = turns[-20:]   ← oldest 1 pair dropped

After 11th add_turn():
  len(turns) = 21 > 20
  → turns = turns[-20:]   ← oldest 1 pair dropped again

Oldest context progressively discarded;
most recent 10 turns always retained.
```

---

## Workflow 10: Error Handling Paths

Documents how each failure mode is handled.

```
Error 1: Image Too Large (> 50MB)
───────────────────────────────────────────────────────────
  validate_image_bytes(data)
  → len(data) = 55,000,000 > 52,428,800
  → return (False, "Image exceeds 50MB size limit.")

  FastAPI: raise HTTPException(400, "Image exceeds 50MB size limit.")
  Gradio:  error_box.value = "❌ Error: 400 - Image exceeds 50MB size limit."

Error 2: Corrupt or Non-Image File
───────────────────────────────────────────────────────────
  validate_image_bytes(b"This is a PDF file content...")
  → Image.open(BytesIO(data)) raises UnidentifiedImageError
  → return (False, "Invalid image file: cannot identify image file")

  FastAPI: raise HTTPException(400, "Invalid image file: ...")
  Gradio:  error_box.value = "❌ Error: 400 - Invalid image file: ..."

Error 3: Empty Question
───────────────────────────────────────────────────────────
  question.strip() == ""
  → raise ValueError("Question cannot be empty.")

  FastAPI: raise HTTPException(400, "Question cannot be empty.")
  Gradio:  error_box.value = "⚠️ Please enter a question."  (pre-checked in UI)

Error 4: Model Not Loaded Yet (503)
───────────────────────────────────────────────────────────
  pipeline is None  (model still loading)
  → raise HTTPException(503, "Model not loaded yet. Try again shortly.")
  Gradio:  error_box.value = "❌ Error: 503 - Model not loaded yet."

  Resolution: wait for "LLM engine ready." in terminal, then retry.

Error 5: GGUF File Not Found
───────────────────────────────────────────────────────────
  LLMEngine.__init__():
  not Path("models/Phi-3.5-3.8B-vision-instruct-Q8_0.gguf").exists()
  → raise FileNotFoundError("GGUF model not found. Run: python scripts/setup.py")

  FastAPI lifespan raises → application startup fails
  uvicorn exits with error

  Resolution: python scripts/setup.py

Error 6: llama-cpp CUDA Build on CPU System (Illegal Instruction)
───────────────────────────────────────────────────────────
  import llama_cpp
  → OSError: libcudart.so.12: cannot open shared object file
  OR
  Process exits with code 132 (SIGILL)

  Resolution:
    pip install scikit-build-core cmake ninja
    CMAKE_ARGS="-DGGML_CUDA=OFF -DGGML_METAL=OFF" \
        pip install llama-cpp-python==0.3.28 --no-cache-dir
    Set N_GPU_LAYERS=0 in configs/.env

Error 7: API Connection Refused (Gradio cannot reach FastAPI)
───────────────────────────────────────────────────────────
  httpx.post("http://localhost:8000/query", ...)
  → httpx.ConnectError

  Gradio returns:
  "❌ Cannot connect to VisionEO API. Is the server running?"

  Resolution: ensure API subprocess is running (check terminal output).

Error 8: Inference Failure (unexpected exception)
───────────────────────────────────────────────────────────
  Any unhandled exception in pipeline.query()
  → logger.exception("Inference error")   ← full stack trace to log
  → raise HTTPException(500, f"Inference failed: {e}")
  Gradio: error_box.value = "❌ Error: 500 - Inference failed: ..."

  Resolution: check logs/visioneo.log for stack trace.
```
