"""
VisionEO FastAPI Backend
Serves REST API for image + NL query inference.
"""

import os
import uuid
from contextlib import asynccontextmanager

from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from loguru import logger
from pydantic import BaseModel

load_dotenv("configs/.env")

from src.model.pipeline import VisionEOPipeline

pipeline: VisionEOPipeline = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global pipeline
    logger.info("Initialising VisionEO pipeline...")
    pipeline = VisionEOPipeline()
    yield
    logger.info("Shutting down.")


app = FastAPI(
    title="VisionEO API",
    description="Multimodal Edge AI for ISRO Earth Observation satellite imagery.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Request / Response Models ───────────────────────────────────────────────

class QueryResponse(BaseModel):
    session_id: str
    answer: str

class HistoryResponse(BaseModel):
    session_id: str
    turns: list[dict]

class HealthResponse(BaseModel):
    status: str
    model_loaded: bool


# ── Endpoints ───────────────────────────────────────────────────────────────

@app.get("/health", response_model=HealthResponse)
def health():
    return HealthResponse(status="ok", model_loaded=pipeline is not None)


@app.post("/query", response_model=QueryResponse)
async def query(
    image: UploadFile = File(..., description="Satellite image (TIFF/PNG/JPG)"),
    question: str = Form(..., description="Natural language question about the image"),
    session_id: str = Form(default="", description="Session ID for multi-turn context"),
    stream: bool = Form(default=False),
):
    if pipeline is None:
        raise HTTPException(503, "Model not loaded yet. Try again shortly.")

    image_bytes = await image.read()
    if not session_id:
        session_id = str(uuid.uuid4())

    try:
        if stream:
            gen = pipeline.query(image_bytes, question, session_id, stream=True)
            return StreamingResponse(gen, media_type="text/plain")

        answer = pipeline.query(image_bytes, question, session_id, stream=False)
        return QueryResponse(session_id=session_id, answer=answer)

    except ValueError as e:
        raise HTTPException(400, str(e))
    except Exception as e:
        logger.exception("Inference error")
        raise HTTPException(500, f"Inference failed: {e}")


@app.get("/history/{session_id}", response_model=HistoryResponse)
def get_history(session_id: str):
    if pipeline is None:
        raise HTTPException(503, "Model not loaded.")
    turns = pipeline.sessions.get_history(session_id)
    return HistoryResponse(session_id=session_id, turns=turns)


@app.delete("/history/{session_id}")
def clear_history(session_id: str):
    if pipeline is None:
        raise HTTPException(503, "Model not loaded.")
    pipeline.sessions.clear_session(session_id)
    return {"message": f"Session {session_id} cleared."}
