from io import BytesIO

import cv2
import torch
import numpy as np

from PIL import Image, ImageOps

from app.modules.image_validator import (
    validate_image,
    load_vision_model
)


def percentage(mask):
    return round(float(np.mean(mask)) * 100, 3)


def analyze_environment(file_bytes):

    # Stage 1: Mandatory image validation

    validation = validate_image(file_bytes)

    if not validation["accepted"]:
        return {
            "accepted": False,
            "error_code": validation["error_code"],
            "message": validation["message"],
            "validation": validation
        }

    # Stage 2: Image preparation

    with Image.open(BytesIO(file_bytes)) as source:

        image = ImageOps.exif_transpose(
            source
        ).convert("RGB")

    image.thumbnail((1024, 1024))

    rgb = np.asarray(image)

    hsv = cv2.cvtColor(
        rgb, cv2.COLOR_RGB2HSV
    )

    hue = hsv[:, :, 0]
    saturation = hsv[:, :, 1]
    value = hsv[:, :, 2]

    # Stage 3: Visible colour segmentation
    # OpenCV hue range: 0-179

    vegetation = (
        (hue >= 35)
        & (hue <= 85)
        & (saturation >= 45)
        & (value >= 35)
    )

    exposed_soil = (
        (hue >= 5)
        & (hue < 35)
        & (saturation >= 35)
        & (value >= 45)
    )

    water_like = (
        (hue >= 85)
        & (hue <= 130)
        & (saturation >= 35)
        & (value >= 25)
        & (value <= 225)
        & ~vegetation
    )

    bright_neutral = (
        (saturation <= 35)
        & (value >= 210)
        & ~vegetation
        & ~exposed_soil
        & ~water_like
    )

    dark_regions = (
        (value < 40)
        & ~vegetation
        & ~exposed_soil
        & ~water_like
    )

    classified = (
        vegetation
        | exposed_soil
        | water_like
        | bright_neutral
        | dark_regions
    )

    other = ~classified

    # Verify that every pixel belongs to exactly one class.

    masks = [
        vegetation,
        exposed_soil,
        water_like,
        bright_neutral,
        dark_regions,
        other
    ]

    membership = np.stack(
        masks, axis=0
    ).sum(axis=0)

    if not np.all(membership == 1):
        raise RuntimeError(
            "Colour segmentation contains overlapping "
            "or unclassified pixels."
        )

    indicators = {
        "green_vegetation_pct": percentage(vegetation),
        "exposed_soil_like_pct": percentage(exposed_soil),
        "water_like_colour_pct": percentage(water_like),
        "bright_neutral_pct": percentage(bright_neutral),
        "dark_region_pct": percentage(dark_regions),
        "other_region_pct": percentage(other)
    }

    # Stage 4: RGB greenness indicator
    # This is not NDVI.

    rgb_float = rgb.astype(np.float32) / 255.0

    red = rgb_float[:, :, 0]
    green = rgb_float[:, :, 1]
    blue = rgb_float[:, :, 2]

    excess_green = (
        2 * green - red - blue
    )

    indicators["mean_excess_green"] = round(
        float(np.mean(excess_green)), 5
    )

    indicators["positive_excess_green_pct"] = round(
        float(np.mean(excess_green > 0.05)) * 100,
        3
    )

    # Stage 5: Image-type identification

    category = validation.get(
        "detected_category", ""
    ).lower()

    aerial_image = any(
        word in category
        for word in ["satellite", "aerial", "drone"]
    )

    image_type = (
        "AERIAL_OR_SATELLITE"
        if aerial_image
        else "GROUND_LEVEL_ENVIRONMENTAL"
    )

    # Stage 6: Additional aerial usability check

    cloud_score = None
    review_reasons = []

    if aerial_image:

        prompts = [
            "a satellite or aerial photograph with "
            "clearly visible land and surface features",

            "a satellite or aerial photograph with "
            "most land obscured by thick white clouds "
            "or dense atmospheric haze"
        ]

        try:

            model, processor = load_vision_model()

            inputs = processor(
                text=prompts,
                images=image,
                return_tensors="pt",
                padding=True
            )

            with torch.inference_mode():

                probabilities = (
                    model(**inputs)
                    .logits_per_image
                    .softmax(dim=1)
                )

            cloud_score = float(
                probabilities[0, 1].cpu().item()
            )

        except Exception as error:

            return {
                "accepted": False,
                "error_code": "USABILITY_MODEL_ERROR",
                "message": (
                    "Environmental usability "
                    "verification could not be completed."
                ),
                "technical_error": str(error),
                "validation": validation
            }

        if cloud_score >= 0.80:

            review_reasons.append(
                "Possible major cloud or haze obstruction."
            )

        if indicators["bright_neutral_pct"] >= 55:

            review_reasons.append(
                "Large bright regions may indicate "
                "clouds, snow or other bright surfaces."
            )

    if indicators["dark_region_pct"] >= 60:

        review_reasons.append(
            "Large dark regions may reduce image usability."
        )

    # Stage 7: Environmental observations

    observations = []

    if indicators["green_vegetation_pct"] >= 30:

        observations.append(
            "Substantial green vegetation-like "
            "colours are visible."
        )

    if indicators["exposed_soil_like_pct"] >= 30:

        observations.append(
            "Substantial exposed-soil-like "
            "colours are visible."
        )

    if indicators["water_like_colour_pct"] >= 10:

        observations.append(
            "Blue or cyan water-like colours are "
            "visible. Actual water presence is unverified."
        )

    if not observations:

        observations.append(
            "No dominant environmental colour "
            "indicator was identified."
        )

    # Stage 8: Generate segmentation preview

    overlay = rgb.copy()

    overlay[vegetation] = [34, 197, 94]
    overlay[exposed_soil] = [180, 110, 45]
    overlay[water_like] = [30, 144, 255]
    overlay[bright_neutral] = [255, 255, 255]
    overlay[dark_regions] = [70, 70, 70]

    blended = cv2.addWeighted(
        rgb, 0.45,
        overlay, 0.55,
        0
    )

    needs_review = bool(review_reasons)

    return {
        "accepted": not needs_review,

        "error_code": (
            "IMAGE_USABILITY_REVIEW"
            if needs_review else None
        ),

        "message": (
            "Image usability requires review. "
            "Assessment is blocked."
            if needs_review else
            "Environmental image analysis completed."
        ),

        "image_type": image_type,
        "detected_category": category,
        "cloud_obstruction_score": cloud_score,
        "indicators": indicators,
        "observations": observations,
        "review_reasons": review_reasons,
        "validation": validation,
        "original_image": image,
        "segmentation_image": Image.fromarray(blended),

        "limitation": (
            "RGB colour indicators are approximate. "
            "They are not measured land-cover fractions, "
            "soil moisture, NDVI, NDWI or groundwater storage."
        )
    }
