"""
SigLIP Vision Encoder for VisionEO.
Converts satellite images into dense embeddings for Phi-3 Vision.
"""

import torch
from loguru import logger
from PIL import Image
from transformers import AutoProcessor, SiglipVisionModel

from src.model.image_processor import preprocess

ENCODER_ID = "google/siglip-so400m-patch14-384"


class VisionEncoder:
    def __init__(self, model_id: str = ENCODER_ID, device: str = "cpu"):
        self.device = device
        logger.info(f"Loading SigLIP encoder: {model_id}")
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.model = SiglipVisionModel.from_pretrained(
            model_id, torch_dtype=torch.float32
        ).to(device)
        self.model.eval()
        logger.info("SigLIP encoder ready.")

    @torch.no_grad()
    def encode(self, image: Image.Image) -> torch.Tensor:
        """
        Encode a PIL image → patch embeddings.
        Returns tensor of shape [1, 729, 1152].
        """
        inputs = self.processor(images=image, return_tensors="pt").to(self.device)
        outputs = self.model(**inputs)
        # last_hidden_state: [batch, num_patches, hidden_dim]
        return outputs.last_hidden_state

    @torch.no_grad()
    def encode_to_pooled(self, image: Image.Image) -> torch.Tensor:
        """
        Encode image → single pooled embedding vector [1, 1152].
        Used for similarity search / caching.
        """
        inputs = self.processor(images=image, return_tensors="pt").to(self.device)
        outputs = self.model(**inputs)
        return outputs.pooler_output
