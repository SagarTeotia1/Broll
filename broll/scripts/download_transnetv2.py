#!/usr/bin/env python3
"""Download TransNetV2 model weights to models/transnetv2/"""
import urllib.request
from pathlib import Path

MODEL_URL = "https://github.com/soCzech/TransNetV2/releases/download/v1.0/transnetv2-weights.h5"
DEST_DIR = Path(__file__).parent.parent / "models" / "transnetv2"

def main():
    DEST_DIR.mkdir(parents=True, exist_ok=True)
    dest = DEST_DIR / "transnetv2-weights.h5"
    if dest.exists():
        print(f"Weights already exist at {dest}")
        return
    print(f"Downloading TransNetV2 weights to {dest}...")
    urllib.request.urlretrieve(MODEL_URL, dest)
    print("Done.")

if __name__ == "__main__":
    main()
