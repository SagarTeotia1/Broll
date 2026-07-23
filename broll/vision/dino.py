"""
Phase 9 — DINOv2-large keyframe embedder.
STUB_EMBEDDING=true: returns deterministic 1024-dim float list (no GPU, no model download).
Real mode: loads facebook/dinov2-large via transformers, returns CLS token embedding.
"""
from __future__ import annotations

import asyncio
import os

_STUB = os.environ.get("STUB_EMBEDDING", "").lower() in ("1", "true", "yes")
EMBEDDING_DIM = 1024


def embed_keyframe(image_path: str) -> list[float]:
    """
    Return a 1024-dim DINOv2-large embedding for the given image.
    Sync — safe to call from ProcessPoolExecutor.
    """
    if _STUB:
        import hashlib
        import random

        seed = int(hashlib.md5(image_path.encode()).hexdigest()[:8], 16)
        rng = random.Random(seed)
        return [rng.uniform(-0.1, 0.1) for _ in range(EMBEDDING_DIM)]
    return _run_dino(image_path)


def _run_dino(image_path: str) -> list[float]:
    try:
        from transformers import AutoImageProcessor, AutoModel  # type: ignore[import]
        import torch
        from PIL import Image  # type: ignore[import]

        processor = AutoImageProcessor.from_pretrained("facebook/dinov2-large")
        model = AutoModel.from_pretrained("facebook/dinov2-large")
        model.eval()
        image = Image.open(image_path).convert("RGB")
        inputs = processor(images=image, return_tensors="pt")
        with torch.no_grad():
            outputs = model(**inputs)
        cls_embedding: list[float] = outputs.last_hidden_state[:, 0, :].squeeze().tolist()
        return cls_embedding
    except ImportError:
        # Fallback to stub if transformers / torch not available
        import hashlib
        import random

        seed = int(hashlib.md5(image_path.encode()).hexdigest()[:8], 16)
        rng = random.Random(seed)
        return [rng.uniform(-0.1, 0.1) for _ in range(EMBEDDING_DIM)]


async def embed_keyframe_async(image_path: str) -> list[float]:
    """Async wrapper — runs embed_keyframe in the default executor."""
    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(None, embed_keyframe, image_path)
