# VisionEO — Operational Workflows
**Version:** 2.1 | **Date:** June 2026

---

## Table of Contents

- [Workflow 1: Google Colab Setup (Recommended)](#workflow-1-google-colab-setup-recommended)
- [Workflow 2: Local System Startup](#workflow-2-local-system-startup)
- [Workflow 3: Inference Pipeline (Single Query)](#workflow-3-inference-pipeline-single-query)
- [Workflow 4: Multi-Turn Conversation](#workflow-4-multi-turn-conversation)
- [Workflow 5: Alert Detection & Cloud Sync](#workflow-5-alert-detection--cloud-sync)
- [Workflow 6: Fine-Tuning Pipeline](#workflow-6-fine-tuning-pipeline)
- [Workflow 7: Edge Deployment (First-Time Setup)](#workflow-7-edge-deployment-first-time-setup)
- [Workflow 8: Docker Deployment](#workflow-8-docker-deployment)
- [Workflow 9: Session Expiry & Cleanup](#workflow-9-session-expiry--cleanup)
- [Workflow 10: Error Handling Paths](#workflow-10-error-handling-paths)

---

## Workflow 1: Google Colab Setup (Recommended)

Use Colab when your local machine has less than 8GB free RAM, or when you need fast (~5s) inference on a free T4 GPU.

```
STEP 1 — Open Colab
───────────────────────────────────────────────────────────
https://colab.research.google.com

STEP 2 — Upload Notebook
───────────────────────────────────────────────────────────
File → Upload notebook
→ select VisionEO_Colab.ipynb from project root

STEP 3 — Enable T4 GPU ← CRITICAL
───────────────────────────────────────────────────────────
Runtime → Change runtime type → T4 GPU → Save

Without T4 GPU:
  - Model loads into CPU RAM (12GB available on Colab)
  - Inference: ~2–3 minutes per query
With T4 GPU (16GB VRAM):
  - Model offloaded to GPU (n_gpu_layers=35)
  - Inference: ~5–8 seconds per query

STEP 4 — Get ngrok Token
───────────────────────────────────────────────────────────
Go to: https://dashboard.ngrok.com/get-started/your-authtoken
Copy your authtoken (free account)

In Cell 6, set:
  NGROK_TOKEN = "your_token_here"

Why ngrok instead of share=True:
  Gradio's built-in share tunnel times out during inference
  (>10 second requests drop the connection → "Broken Connection")
  ngrok maintains a persistent tunnel for the full Colab session

STEP 5 — Run All Cells
───────────────────────────────────────────────────────────
Runtime → Run all

Cell 1: Check GPU          (~5 sec)
Cell 2: Install deps       (~2 min)
         !pip install gradio pyngrok huggingface_hub rasterio ...
         !CMAKE_ARGS="-DGGML_CUDA=ON" pip install llama-cpp-python==0.3.28

Cell 3: Download models    (~2 min on Colab's fast internet)
         hf_hub_download("abetlen/Phi-3.5-vision-instruct-gguf",
                          "Phi-3.5-3.8B-vision-instruct-Q8_0.gguf")
         hf_hub_download(..., "Phi-3.5-3.8B-vision-instruct-mmproj-F16.gguf")

Cell 4: Load utilities     (~5 sec)

Cell 5: Load model to GPU  (~10 sec)
         Llava15ChatHandler(clip_model_path="models/...mmproj...")
         Llama(model_path="models/...Q8_0.gguf", n_gpu_layers=35)
         → "✅ Model loaded on GPU!"

Cell 6: Launch UI + tunnel (~5 sec)
         demo.launch(server_port=7860, share=False)
         tunnel = ngrok.connect(7860)
         → "🚀 VisionEO is live at: https://xxxx.ngrok-free.app"

STEP 6 — Open the URL
───────────────────────────────────────────────────────────
Click the ngrok URL
→ Browser shows ngrok warning page → click "Visit Site"
→ VisionEO UI loads

STEP 7 — Use the App
───────────────────────────────────────────────────────────
Upload satellite image (TIFF/PNG/JPG)
Type question: "Which areas appear to be flooded?"
Click 🔍 Analyse
→ Answer in ~5–8 seconds

RECONNECTING after Colab disconnects:
───────────────────────────────────────────────────────────
If Colab disconnects (idle >30 min):
  Runtime → Run all   (model re-downloads only if session reset)

If only Cell 6 crashes (tunnel died):
  Re-run Cell 6 only (model stays in GPU memory)
```

---

## Workflow 2: Local System Startup

```
User runs: python scripts/start.py
                    │
                    ▼
┌──────────────────────────────────────────────────────────────┐
│  start.py: Launch FastAPI subprocess                         │
│  subprocess.Popen([sys.executable, "-m", "uvicorn",          │
│      "src.backend.main:app", "--host", "0.0.0.0",            │
│      "--port", "8000", "--reload"])                          │
└──────────────────────────┬───────────────────────────────────┘
                           │
                           ▼
┌──────────────────────────────────────────────────────────────┐
│  FastAPI lifespan startup                                    │
│                                                              │
│  1. load_dotenv("configs/.env")                              │
│  2. VisionEOPipeline.__init__()                              │
│       → LLMEngine.__init__()                                 │
│           → n_threads = cpu_count() - 1  (15 on 16-core)    │
│           → Llava15ChatHandler(clip_model_path=mmproj_path)  │
│           → Llama(model_path, n_ctx=4096, n_threads=15,      │
│                    n_gpu_layers=0)                           │
│           → loads 3.8GB GGUF into RAM (~10 seconds)          │
│           → "LLM engine ready."                              │
│       → SessionManager(ttl=30min, max_turns=10)              │
│       → "VisionEO pipeline initialised."                     │
│  3. /health returns model_loaded: true                       │
└──────────────────────────┬───────────────────────────────────┘
                           │
                           ▼
┌──────────────────────────────────────────────────────────────┐
│  start.py: wait_for_api() polling loop                       │
│  every 2 seconds: GET http://localhost:8000/health           │
│  → status_code == 200 → "API is ready."                      │
└──────────────────────────┬───────────────────────────────────┘
                           │
                           ▼
┌──────────────────────────────────────────────────────────────┐
│  start.py: Launch Gradio subprocess                          │
│  subprocess.Popen([sys.executable, "src/frontend/app.py"])   │
│  → Gradio binds to :7860                                     │
└──────────────────────────┬───────────────────────────────────┘
                           │
                           ▼
         API  → http://localhost:8000
         UI   → http://localhost:7860

Terminal output:
  INFO | Waiting for API at http://localhost:8000...
  INFO | Loading GGUF: Phi-3.5-3.8B-vision-instruct-Q8_0.gguf
         | threads=15 | gpu_layers=0
  INFO | LLM engine ready.
  INFO | VisionEO pipeline initialised.
  INFO | Application startup complete.
  INFO | API is ready.
  INFO | VisionEO is running:
  INFO |   API → http://localhost:8000
  INFO |   UI  → http://localhost:7860

Shutdown: Ctrl+C → api_proc.terminate() + ui_proc.terminate()
```

---

## Workflow 3: Inference Pipeline (Single Query)

```
STEP 1 — User uploads satellite.tiff, asks "Which areas are flooded?"

STEP 2 — Gradio (src/frontend/app.py)
  query_visioneo(image_path="/tmp/gradio/satellite.tiff",
                 question="Which areas are flooded?",
                 session_id="", history=[])
  → session_id = uuid4()
  → image_bytes = open(image_path, "rb").read()
  → httpx.post("http://localhost:8000/query",
               files={"image": ("satellite.tiff", image_bytes)},
               data={"question": "...", "session_id": "3f7a..."})

STEP 3 — FastAPI /query
  image_bytes = await image.read()
  pipeline.query(image_bytes, question, session_id, stream=False)

STEP 4 — Validation
  validate_image_bytes(image_bytes)
  → len < 50MB  ✓
  → Image.open() format="TIFF"  ✓
  → ext=".tiff" in SUPPORTED_FORMATS  ✓

STEP 5 — Image Load
  load_image(image_bytes)
  → Image.open(BytesIO(bytes)).convert("RGB")
  → PIL RGB Image

STEP 6 — Data URI
  _to_data_uri(image)
  → image.save(buf, "PNG")
  → "data:image/png;base64,iVBORw0KGgo..."

STEP 7 — Session History
  sessions.get_history("3f7a...") → []  (first turn)

STEP 8 — LLM Messages
  _build_messages(question, image_uri, history=[])
  → [
      {"role": "system", "content": "You are VisionEO..."},
      {"role": "user",   "content": [
          {"type": "image_url", "image_url": {"url": "data:image/png;base64,..."}},
          {"type": "text",      "text": "Which areas are flooded?"}
      ]}
    ]

STEP 9 — Inference (llama-cpp-python)
  llm.create_chat_completion(messages, max_tokens=512, temperature=0.2,
                              stop=["<|end|>", "<|user|>"])
  → Llava15ChatHandler decodes PNG, runs mmproj, injects image tokens
  → Phi-3.5 generates answer
  → "The central and eastern lowland areas show significant water
     inundation. The darker blue-grey regions indicate standing water..."

STEP 10 — Store Turn
  sessions.add_turn("3f7a...", question, answer)

STEP 11 — Response to UI
  {"session_id": "3f7a...", "answer": "The central and eastern..."}
  Gradio: history.append([question, answer]) → chatbot updated

Timing:
  Colab T4 GPU:                   ~5–8 seconds total
  Local CPU (16GB free RAM):      ~30–60 seconds
  Local CPU (3GB free RAM):       5–10 minutes (swapping)
```

---

## Workflow 4: Multi-Turn Conversation

```
─── Turn 1 ───────────────────────────────────────────────────
Image: flood_assam.tiff
User:  "Which areas appear to be flooded?"
Ans:   "The central and eastern lowland areas show significant
        water inundation..."

Session after Turn 1:
  turns = [
    Turn(role="user",      content="Which areas appear to be flooded?")
    Turn(role="assistant", content="The central and eastern lowland...")
  ]

─── Turn 2 ───────────────────────────────────────────────────
User: "What is the estimated affected area in hectares?"
      (same session_id, same image re-injected)

LLM context:
  [SYSTEM] You are VisionEO...
  [IMAGE]  data:image/png;base64,...
  [USER]   "Which areas appear to be flooded?"
  [ASST]   "The central and eastern lowland..."
  [USER]   "What is the estimated affected area in hectares?"

Ans: "Based on the visible extent, approximately 40,000–55,000
      hectares, assuming standard GSD for LISS-III imagery."

─── Turn 10 (max turns reached) ──────────────────────────────
add_turn() → len(turns) = 21 > max_turns*2 (20)
→ turns = turns[-20:]   # oldest pair dropped, context rolls forward

─── Expiry ───────────────────────────────────────────────────
After 30 min inactivity:
  next get_history() → _expire_sessions() → session removed
  → next query gets history=[] (fresh context)
```

---

## Workflow 5: Alert Detection & Cloud Sync

```
answer = "Significant flood inundation visible in central corridor."

maybe_publish(session_id, "flood_assam.tiff", question, answer)
  → "flood" in answer.lower() → True
  → queue.append({
        "alert_id":    "3f7a-1749560577",
        "device_id":   "visioneo-edge-001",
        "timestamp":   "2026-06-10T09:22:57+00:00",
        "image_id":    "flood_assam.tiff",
        "question":    "Which areas are flooded?",
        "answer":      "Significant flood inundation...",
        "alert_level": "HIGH"
    })

Background thread (every 30 seconds):
  _has_internet() → HEAD https://aws.amazon.com → True
  _flush() → for each payload → _publish()
      PublishToIoTCoreRequest(
          topic_name="visioneo/alerts/visioneo-edge-001",
          qos=QOS.AT_LEAST_ONCE,
          payload=json.dumps(payload).encode()
      )
      → "Alert published to visioneo/alerts/visioneo-edge-001"

If offline:
  _has_internet() → False → payload stays queued → retried in 30s

If ENABLE_CLOUD_SYNC=false (default):
  maybe_publish() returns immediately → zero overhead
```

---

## Workflow 6: Fine-Tuning Pipeline

**Requires:** 16GB GPU (Google Colab A100 or local NVIDIA)

```
STEP 1 — Dataset Collection
  ISRO Bhoonidhi:   Resourcesat-2 LISS-III flood scenes
  NASA EarthData:   MODIS flood extent, Sentinel-1 SAR
  UC Merced:        wget UCMerced_LandUse.zip (21 classes)
  Save to:          data/raw/

STEP 2 — Label Dataset (data/processed/qa_dataset.json)
  [{
    "image_id": "RESOURCESAT2_LISS3_20240815_ASSAM_001",
    "image_path": "data/raw/...",
    "source": "ISRO Bhoonidhi",
    "sensor": "LISS-III",
    "category": "flood_inundation",
    "qa_pairs": [
      {"question": "Which districts are flooded?",
       "answer": "The image shows significant water inundation..."}
    ]
  }]
  Target: 500+ records across 5 categories

STEP 3 — Run Fine-Tuning
  python scripts/finetune.py \
      --dataset data/processed/qa_dataset.json \
      --epochs 3
  
  Internally:
    BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4")
    AutoModelForCausalLM.from_pretrained("microsoft/Phi-3-vision-128k-instruct")
    LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05)
    Trainer(epochs=3, batch_size=1, grad_accum=4, lr=2e-4)
    → saves to models/phi3-vision-isro-finetuned/lora_adapter

STEP 4 — Merge LoRA Adapter
  model = PeftModel.from_pretrained(base, "lora_adapter")
  merged = model.merge_and_unload()
  merged.save_pretrained("models/phi3-vision-isro-finetuned/merged")

STEP 5 — Quantize to GGUF
  git clone https://github.com/ggerganov/llama.cpp
  python llama.cpp/convert_hf_to_gguf.py \
      models/phi3-vision-isro-finetuned/merged \
      --outfile models/phi3-vision-isro-Q4_K_M.gguf \
      --outtype q4_k_m

STEP 6 — Deploy
  # Update configs/.env:
  MODEL_PATH=models/phi3-vision-isro-Q4_K_M.gguf
  # Restart: python scripts/start.py
```

---

## Workflow 7: Edge Deployment (First-Time Setup)

```
STEP 1 — System Prerequisites
  Ubuntu 22.04 / Kali:
    sudo apt update && sudo apt install -y \
        python3.11 python3.11-venv python3-pip \
        libgdal-dev gdal-bin build-essential cmake

  macOS:
    brew install python@3.11 gdal cmake

STEP 2 — Clone & Venv
  git clone https://github.com/[team]/VisionEO
  cd VisionEO
  python3.11 -m venv venv
  source venv/bin/activate

STEP 3 — Install Dependencies
  pip install -r requirements.txt

  # CPU-only (no NVIDIA GPU):
  pip install scikit-build-core cmake ninja
  CMAKE_ARGS="-DGGML_CUDA=OFF -DGGML_METAL=OFF" \
      pip install llama-cpp-python==0.3.28 --no-cache-dir

STEP 4 — Download Models
  python scripts/setup.py
  → models/Phi-3.5-3.8B-vision-instruct-Q8_0.gguf        (3.8 GB)
  → models/Phi-3.5-3.8B-vision-instruct-mmproj-F16.gguf  (622 MB)
  → creates data/raw/, data/processed/, logs/, copies .env

STEP 5 — Configure
  nano configs/.env
  # CPU-only defaults:
  N_GPU_LAYERS=0
  MAX_TOKENS=512
  TEMPERATURE=0.2

STEP 6 — Verify
  ls -lh models/
  python -c "from src.model.pipeline import VisionEOPipeline; print('OK')"
  pytest tests/ -v   # 8 tests should pass

STEP 7 — Start
  python scripts/start.py
  → http://localhost:7860
```

---

## Workflow 8: Docker Deployment

```
STEP 1 — Prerequisites
  docker --version      # 24.0+
  docker compose version # v2.x
  ls models/            # both .gguf files must exist before docker build

STEP 2 — Build & Start
  docker compose up --build
  
  Build (~5–10 min):
    FROM python:3.11-slim
    apt install build-essential cmake libgdal-dev gdal-bin
    pip install -r requirements.txt (CPU llama-cpp-python)
    COPY . .
  
  Start:
    visioneo-api:  uvicorn src.backend.main:app --host 0.0.0.0 --port 8000
    visioneo-ui:   python src/frontend/app.py  (depends_on: visioneo-api)

STEP 3 — Volume Mounts
  ./models:/app/models    ← GGUF weights (not in image)
  ./configs:/app/configs  ← .env config
  ./logs:/app/logs        ← log persistence
  ./data:/app/data        ← dataset directory

STEP 4 — Access
  API: http://localhost:8000
  UI:  http://localhost:7860

STEP 5 — Stop
  Ctrl+C  or  docker compose down
```

---

## Workflow 9: Session Expiry & Cleanup

```
Normal lifecycle:
  T+0:00   query → session "abc-123" created, last_active=T+0
  T+5:00   follow-up → last_active=T+5
  T+38:00  user returns → get_history("abc-123")
              _expire_sessions(): now - last_active = 33 min > 30 min TTL
              → session deleted → returns []
              next query starts fresh

Explicit clear (New Session button):
  UI → httpx.delete("/history/abc-123")
  → pipeline.sessions.clear_session("abc-123")
  → Gradio resets: history=[], new UUID4 session_id

Max turns (10 pairs = 20 Turn objects):
  11th add_turn(): len(turns)=21 > 20
  → turns = turns[-20:]   # oldest pair dropped
  Context rolls forward; newest 10 pairs always kept
```

---

## Workflow 10: Error Handling Paths

```
Error 1: Image > 50MB
  validate_image_bytes() → (False, "Image exceeds 50MB size limit.")
  FastAPI → 400; Gradio → "❌ Error: 400 - Image exceeds 50MB"

Error 2: Corrupt file
  Image.open(BytesIO(data)) → UnidentifiedImageError
  → (False, "Invalid image file: cannot identify image file")
  FastAPI → 400

Error 3: Empty question
  question.strip() == ""
  Gradio pre-check → "⚠️ Enter a question."  (never reaches API)

Error 4: Model not loaded (503)
  pipeline is None (still loading)
  → HTTPException(503, "Model not loaded yet. Try again shortly.")
  Wait for "LLM engine ready." in terminal, then retry.

Error 5: GGUF not found
  LLMEngine.__init__(): model file missing
  → FileNotFoundError("Run: python scripts/setup.py")
  FastAPI startup fails → uvicorn exits
  Fix: python scripts/setup.py

Error 6: CUDA build on CPU system (exit 132)
  import llama_cpp → OSError: libcudart.so.12
  OR process exits with SIGILL (code 132)
  Fix:
    pip install scikit-build-core cmake ninja
    CMAKE_ARGS="-DGGML_CUDA=OFF -DGGML_METAL=OFF" \
        pip install llama-cpp-python==0.3.28 --no-cache-dir
    Set N_GPU_LAYERS=0

Error 7: Gradio "Broken Connection" (Colab)
  Gradio share=True tunnel timed out during inference
  Fix: use ngrok (set NGROK_TOKEN in Cell 6 of VisionEO_Colab.ipynb)

Error 8: Very slow inference
  System RAM < 8GB free → model is swapping to disk
  Fix: close other apps to free RAM, or use Google Colab (T4 GPU)

Error 9: Port already in use
  fuser -k 8000/tcp 7860/tcp
  Then: python scripts/start.py

Error 10: API connection refused (Gradio → FastAPI)
  httpx.ConnectError
  Gradio → "❌ Cannot connect to VisionEO API. Is the server running?"
  Fix: ensure API subprocess is running (check terminal)
```
