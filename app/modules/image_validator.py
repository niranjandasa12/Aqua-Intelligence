from pathlib import Path
from functools import lru_cache
from io import BytesIO
import warnings

import torch
import cv2
import numpy as np

from PIL import Image, ImageOps
from transformers import CLIPModel, CLIPProcessor


ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = ROOT / "models/vision/clip"

MAX_FILE_SIZE = 20 * 1024 * 1024
MAX_PIXELS = 25_000_000
MIN_DIMENSION = 224

SUPPORTED_FORMATS = {"JPEG", "PNG", "WEBP"}

# Provisional thresholds; calibrate using test images.
MIN_RELEVANCE = 0.75
MIN_MARGIN = 0.20
MIN_SHARPNESS = 15.0

VALID_LABELS = [
    "a satellite image of agricultural land",
    "an aerial satellite image of a landscape",
    "a drone photograph of agricultural fields",
    "a photograph of dry cracked agricultural soil",
    "a photograph of a river or lake",
    "a photograph of farmland and crops",
    "a photograph of a natural landscape",
    "an aerial photograph of land and water",
    "a photograph of a dry reservoir",
    "a photograph of vegetation and soil"
]

INVALID_LABELS = [
    "a selfie or portrait of a person",
    "a photograph of food",
    "a photograph of a car or motorcycle",
    "a screenshot of computer source code",
    "a screenshot of a social media application",
    "a photograph of a document",
    "a photograph of an indoor room",
    "a photograph of a pet",
    "a photograph of clothing",
    "a cartoon or drawing",
    "a photograph of an electronic device",
    "a random abstract image",
    "a completely blank image",
    "a photograph of an unrelated object"
]

LABELS = VALID_LABELS + INVALID_LABELS


@lru_cache(maxsize=1)
def load_vision_model():

    from app.modules.cloud_model_loader import ensure_clip_model
    ensure_clip_model()
    processor = CLIPProcessor.from_pretrained(
        MODEL_PATH,
        local_files_only=True
    )

    model = CLIPModel.from_pretrained(
        MODEL_PATH,
        local_files_only=True
    )

    model.eval()

    return model, processor


def reject(code, message, **details):

    return {
        "accepted": False,
        "status": "REJECTED",
        "error_code": code,
        "message": message,
        **details
    }


def validate_image(file_bytes):

    if not file_bytes:
        return reject(
            "EMPTY_FILE",
            "The uploaded file is empty."
        )

    if len(file_bytes) > MAX_FILE_SIZE:
        return reject(
            "FILE_TOO_LARGE",
            "Upload an image smaller than 20 MB."
        )

    # Stage 1: File integrity

    try:
        with warnings.catch_warnings():
            warnings.simplefilter(
                "error",
                Image.DecompressionBombWarning
            )

            with Image.open(BytesIO(file_bytes)) as probe:

                image_format = probe.format
                width, height = probe.size

                if width * height > MAX_PIXELS:
                    return reject(
                        "IMAGE_TOO_LARGE",
                        "Image exceeds the 25 megapixel limit."
                    )

                if image_format not in SUPPORTED_FORMATS:
                    return reject(
                        "UNSUPPORTED_FORMAT",
                        "Upload a JPEG, PNG or WEBP image."
                    )

                if getattr(probe, "is_animated", False):
                    return reject(
                        "ANIMATED_IMAGE",
                        "Upload a static image."
                    )

                probe.verify()

            with Image.open(BytesIO(file_bytes)) as source:
                image = ImageOps.exif_transpose(
                    source
                ).convert("RGB")

    except Exception:
        return reject(
            "CORRUPTED_IMAGE",
            "The uploaded file is not a valid readable image."
        )

    # Stage 2: Resolution

    width, height = image.size

    if min(width, height) < MIN_DIMENSION:
        return reject(
            "LOW_RESOLUTION",
            "Image must be at least 224 x 224 pixels."
        )

    # Stage 3: Image quality

    preview = image.copy()
    preview.thumbnail((512, 512))

    array = np.asarray(preview)

    gray = cv2.cvtColor(
        array,
        cv2.COLOR_RGB2GRAY
    )

    brightness = float(np.mean(gray))
    contrast = float(np.std(gray))

    sharpness = float(
        cv2.Laplacian(
            gray, cv2.CV_64F
        ).var()
    )

    quality = {
        "width": width,
        "height": height,
        "format": image_format,
        "brightness": brightness,
        "contrast": contrast,
        "sharpness": sharpness
    }

    if brightness < 15:
        return reject(
            "TOO_DARK",
            "Image is too dark for environmental analysis.",
            quality=quality
        )

    if brightness > 245:
        return reject(
            "TOO_BRIGHT",
            "Image is excessively bright.",
            quality=quality
        )

    if contrast < 5:
        return reject(
            "LOW_CONTRAST",
            "Image contains insufficient visible detail.",
            quality=quality
        )

    if sharpness < MIN_SHARPNESS:
        return reject(
            "LOW_DETAIL",
            "Image is blurred or contains insufficient detail.",
            quality=quality
        )

    # Stage 4: AI relevance classification

    try:

        model, processor = load_vision_model()

        inputs = processor(
            text=LABELS,
            images=preview,
            return_tensors="pt",
            padding=True
        )

        with torch.inference_mode():

            outputs = model(**inputs)

            probabilities = (
                outputs.logits_per_image
                .softmax(dim=1)
                .cpu()
                .numpy()[0]
            )

    except Exception as error:

        return reject(
            "MODEL_ERROR",
            "Image validation could not be completed.",
            technical_error=str(error)
        )

    valid_count = len(VALID_LABELS)

    relevance = float(
        probabilities[:valid_count].sum()
    )

    irrelevance = float(
        probabilities[valid_count:].sum()
    )

    best_valid = float(
        probabilities[:valid_count].max()
    )

    best_invalid = float(
        probabilities[valid_count:].max()
    )

    top_index = int(np.argmax(probabilities))
    top_label = LABELS[top_index]

    margin = relevance - irrelevance

    details = {
        "relevance_score": relevance,
        "irrelevance_score": irrelevance,
        "margin": margin,
        "detected_category": top_label,
        "quality": quality
    }

    # Stage 5: Final acceptance decision

    if best_invalid >= best_valid:

        return reject(
            "IRRELEVANT_IMAGE",
            "Wrong image uploaded. Please upload "
            "satellite, drone or environmental imagery.",
            **details
        )

    if relevance < MIN_RELEVANCE or margin < MIN_MARGIN:

        return reject(
            "UNCERTAIN_IMAGE",
            "The AI could not confidently verify this image. "
            "Please upload a clearer environmental image.",
            **details
        )

    return {
        "accepted": True,
        "status": "ACCEPTED",
        "error_code": None,
        "message": (
            "Environmental image accepted. "
            "Location verification is required next."
        ),
        **details
    }
