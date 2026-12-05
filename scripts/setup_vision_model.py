from pathlib import Path
from transformers import CLIPModel, CLIPProcessor

MODEL_ID = "openai/clip-vit-base-patch32"

DEST = Path("models/vision/clip")

DEST.mkdir(parents=True, exist_ok=True)

print("=" * 60)
print("DOWNLOADING VISION MODEL")
print("=" * 60)

processor = CLIPProcessor.from_pretrained(
    MODEL_ID
)

model = CLIPModel.from_pretrained(
    MODEL_ID
)

processor.save_pretrained(DEST)

model.save_pretrained(
    DEST,
    safe_serialization=True
)

print("\nModel saved to:", DEST.resolve())
print("VISION MODEL SETUP COMPLETED")
