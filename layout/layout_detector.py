
from pathlib import Path

import cv2
import numpy as np


def analyze_page_image(image_path: str) -> dict:

    image_path = Path(image_path)

    if not image_path.exists():
        raise FileNotFoundError(
            f"Rendered image not found: {image_path}"
        )

    # 1. Load image
    image = cv2.imread(str(image_path))

    if image is None:
        raise ValueError("Unable to read image.")

    # 2. Convert to grayscale
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # 3. Convert foreground content to white
    # and background to black
    _, binary = cv2.threshold(
        gray,
        0,
        255,
        cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )

    # 4. Calculate foreground density by column
    vertical_projection = np.sum(
        binary > 0,
        axis=0
    )

    # 5. Calculate foreground density by row
    horizontal_projection = np.sum(
        binary > 0,
        axis=1
    )

    # 6. Calculate normalized density
    vertical_density = (
        vertical_projection / image.shape[0]
    )

    horizontal_density = (
        horizontal_projection / image.shape[1]
    )

    return {
        "image_path": str(image_path),
        "image_width": image.shape[1],
        "image_height": image.shape[0],
        "foreground_pixels": int(np.count_nonzero(binary)),
        "foreground_ratio": round(
            float(np.mean(binary > 0)), 4
        ),
        "vertical_projection": vertical_projection.tolist(),
        "horizontal_projection": horizontal_projection.tolist(),
        "vertical_density": vertical_density.tolist(),
        "horizontal_density": horizontal_density.tolist()
    }
