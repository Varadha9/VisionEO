"""
Phi-3.5 Vision LLM Inference Engine for VisionEO.
Uses llama-cpp-python with mmproj for native multimodal (vision+text) inference.
"""

import os
from pathlib import Path
from typing import Generator

from llama_cpp import Llama
from llama_cpp.llama_chat_format import Llava15ChatHandler
from loguru import logger

SYSTEM_PROMPT = (
    "You are VisionEO, an expert satellite image analyst specialising in "
    "ISRO Earth Observation imagery. You analyze images from sensors like "
    "Resourcesat LISS-III/IV, Cartosat, and RISAT. Provide precise, factual "
    "answers about flood inundation, crop health, urban sprawl, forest cover, "
    "and water bodies. Be concise and use domain-appropriate terminology."
)


class LLMEngine:
    def __init__(
        self,
        model_path: str,
        mmproj_path: str,
        n_ctx: int = 4096,
        n_threads: int = 0,
        n_gpu_layers: int = 0,
    ):
        model_path = Path(model_path)
        mmproj_path = Path(mmproj_path)

        if not model_path.exists():
            raise FileNotFoundError(
                f"GGUF model not found: {model_path}\n"
                "Run: python scripts/setup.py"
            )
        if not mmproj_path.exists():
            raise FileNotFoundError(
                f"mmproj file not found: {mmproj_path}\n"
                "Run: python scripts/setup.py"
            )

        n_threads = n_threads or max(1, os.cpu_count() - 1)
        logger.info(f"Loading GGUF: {model_path.name} | mmproj: {mmproj_path.name} | threads={n_threads} | gpu_layers={n_gpu_layers}")

        self._chat_handler = Llava15ChatHandler(
            clip_model_path=str(mmproj_path),
            verbose=False,
        )
        self.llm = Llama(
            model_path=str(model_path),
            chat_handler=self._chat_handler,
            n_ctx=n_ctx,
            n_threads=n_threads,
            n_gpu_layers=n_gpu_layers,
            logits_all=True,
            verbose=False,
        )
        logger.info("LLM engine ready.")

    def _build_messages(
        self,
        question: str,
        image_uri: str,
        history: list[dict],
    ) -> list[dict]:
        """
        Build OpenAI-style messages list for llama-cpp chat completion.
        Injects the image into the first user turn via data URI.
        """
        messages = [{"role": "system", "content": SYSTEM_PROMPT}]

        # Prior history turns (text only — image context already established)
        for turn in history:
            messages.append({"role": turn["role"], "content": turn["content"]})

        # Current turn with image
        messages.append({
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": image_uri}},
                {"type": "text", "text": question},
            ],
        })
        return messages

    def generate(
        self,
        question: str,
        image_uri: str,
        history: list[dict],
        max_tokens: int = 512,
        temperature: float = 0.2,
    ) -> str:
        """Generate a full answer string."""
        messages = self._build_messages(question, image_uri, history)
        response = self.llm.create_chat_completion(
            messages=messages,
            max_tokens=max_tokens,
            temperature=temperature,
            stop=["<|end|>", "<|user|>"],
        )
        return response["choices"][0]["message"]["content"].strip()

    def stream(
        self,
        question: str,
        image_uri: str,
        history: list[dict],
        max_tokens: int = 512,
        temperature: float = 0.2,
    ) -> Generator[str, None, None]:
        """Stream answer tokens one by one."""
        messages = self._build_messages(question, image_uri, history)
        for chunk in self.llm.create_chat_completion(
            messages=messages,
            max_tokens=max_tokens,
            temperature=temperature,
            stop=["<|end|>", "<|user|>"],
            stream=True,
        ):
            delta = chunk["choices"][0]["delta"].get("content", "")
            if delta:
                yield delta
