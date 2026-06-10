"""
VisionEO Inference Pipeline.
Orchestrates: image bytes → base64 URI → Phi-3.5 Vision GGUF (multimodal) → answer.
Native multimodal inference via llama-cpp mmproj — no separate vision encoder needed.
"""

import base64
import io
import os

from loguru import logger
from PIL import Image

from src.model.image_processor import load_image, validate_image_bytes
from src.model.llm_engine import LLMEngine
from src.model.session_manager import SessionManager


def _to_data_uri(image: Image.Image) -> str:
    """Convert PIL image → base64 PNG data URI for llama-cpp vision input."""
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
    return f"data:image/png;base64,{b64}"


class VisionEOPipeline:
    def __init__(self):
        model_path = os.getenv(
            "MODEL_PATH",
            "models/Phi-3.5-3.8B-vision-instruct-Q8_0.gguf"
        )
        mmproj_path = os.getenv(
            "MMPROJ_PATH",
            "models/Phi-3.5-3.8B-vision-instruct-mmproj-F16.gguf"
        )
        n_gpu_layers = int(os.getenv("N_GPU_LAYERS", 0))

        self.llm = LLMEngine(
            model_path=model_path,
            mmproj_path=mmproj_path,
            n_ctx=int(os.getenv("CONTEXT_WINDOW", 4096)),
            n_gpu_layers=n_gpu_layers,
        )
        self.sessions = SessionManager(
            ttl_minutes=int(os.getenv("SESSION_TTL_MINUTES", 30)),
            max_turns=int(os.getenv("MAX_TURNS_PER_SESSION", 10)),
        )
        logger.info("VisionEO pipeline initialised.")

    def query(
        self,
        image_bytes: bytes,
        question: str,
        session_id: str,
        stream: bool = False,
    ):
        # Validate
        valid, err = validate_image_bytes(image_bytes)
        if not valid:
            raise ValueError(err)
        question = question.strip()
        if not question:
            raise ValueError("Question cannot be empty.")

        # Preprocess image → data URI
        image: Image.Image = load_image(image_bytes)
        image_uri = _to_data_uri(image)
        logger.info(f"[{session_id}] Image ready {image.size}, running inference...")

        history = self.sessions.get_history(session_id)
        max_tokens = int(os.getenv("MAX_TOKENS", 512))
        temperature = float(os.getenv("TEMPERATURE", 0.2))

        if stream:
            def _streamed():
                full_answer = ""
                for token in self.llm.stream(
                    question, image_uri, history, max_tokens, temperature
                ):
                    full_answer += token
                    yield token
                self.sessions.add_turn(session_id, question, full_answer)
            return _streamed()

        answer = self.llm.generate(
            question, image_uri, history, max_tokens, temperature
        )
        self.sessions.add_turn(session_id, question, answer)
        return answer
