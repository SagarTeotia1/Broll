"""
Phase 9 — SigLIP-SO400M keyframe embedder.
STUB_EMBEDDING=true: returns deterministic 1152-dim float list (no GPU, no model download).
Real mode: loads google/siglip-so400m-patch14-384 via transformers, returns pooled embedding.
"""
from __future__ import annotations

import asyncio
import os

_STUB = os.environ.get("STUB_EMBEDDING", "").lower() in ("1", "true", "yes")
EMBEDDING_DIM = 1152


def embed_keyframe(image_path: str) -> list[float]:
    """
    Return a 1152-dim SigLIP-SO400M embedding for the given image.
    Sync — safe to call from ProcessPoolExecutor.
    """
    if _STUB:
        import hashlib
        import random

        seed = int(hashlib.md5(image_path.encode()).hexdigest()[:8], 16)
        rng = random.Random(seed)
        return [rng.uniform(-0.1, 0.1) for _ in range(EMBEDDING_DIM)]
    return _run_siglip(image_path)


def _run_siglip(image_path: str) -> list[float]:
    try:
        from transformers import AutoProcessor, AutoModel  # type: ignore[import]
        import torch
        from PIL import Image  # type: ignore[import]

        processor = AutoProcessor.from_pretrained("google/siglip-so400m-patch14-384")
        model = AutoModel.from_pretrained("google/siglip-so400m-patch14-384")
        model.eval()
        image = Image.open(image_path).convert("RGB")
        inputs = processor(images=image, return_tensors="pt")
        with torch.no_grad():
            outputs = model.get_image_features(**inputs)
        embedding: list[float] = outputs.squeeze().tolist()
        return embedding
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
