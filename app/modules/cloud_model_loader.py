from pathlib import Path
from threading import Lock
import logging

ROOT = Path(__file__).resolve().parents[2]

MODEL_DIR = ROOT / "models" / "vision" / "clip"

LOCK = Lock()

MODEL_ID = "openai/clip-vit-base-patch32"

REVISION = "bf8895cff1da285aa497db31204d14464adcaa7c"


def model_available():

    required = [
        "config.json",
        "preprocessor_config.json",
        "model.safetensors"
    ]

    return (
        all(
            (MODEL_DIR / name).is_file()
            for name in required
        )
        and (
            (MODEL_DIR / "tokenizer.json").is_file()
            or (
                (MODEL_DIR / "vocab.json").is_file()
                and (MODEL_DIR / "merges.txt").is_file()
            )
        )
    )


def ensure_clip_model():

    with LOCK:

        if model_available():
            return MODEL_DIR

        from huggingface_hub import snapshot_download

        MODEL_DIR.mkdir(
            parents=True,
            exist_ok=True
        )

        print(
            "Downloading CLIP vision model...",
            flush=True
        )

        try:

            snapshot_download(
                repo_id=MODEL_ID,
                revision=REVISION,
                local_dir=str(MODEL_DIR),
                allow_patterns=[
                    "config.json",
                    "preprocessor_config.json",
                    "tokenizer.json",
                    "tokenizer_config.json",
                    "special_tokens_map.json",
                    "vocab.json",
                    "merges.txt",
                    "model.safetensors"
                ],
                max_workers=2,
                token=False
            )

            if not model_available():
                raise RuntimeError(
                    "CLIP model download incomplete."
                )

        except Exception:
            logging.exception(
                "CLIP model download failed"
            )
            raise

        print(
            "CLIP MODEL READY",
            flush=True
        )

        return MODEL_DIR
