"""Web demo: upload a traffic-sign image and see the model's class probabilities.

    pip install gradio && python gradio_app.py

Not used by training or by predict.py (and gradio is not in req.txt).
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

# Same as predict.py: no __pycache__, and single-threaded maths, set before numpy/cv2 load.
sys.dont_write_bytecode = True
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_var] = "1"

import cv2  # noqa: E402
import gradio as gr  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

from features import to_bgr  # noqa: E402
from inference import load_model  # noqa: E402

# Human-readable names for the 5 GTSRB classes used by this model.
CLASS_NAMES = {
    0: "0 - Speed limit (20 km/h)",
    1: "1 - Speed limit (30 km/h)",
    2: "2 - No passing for vehicles over 3.5 metric tons",
    3: "3 - Right-of-way at the next intersection",
    4: "4 - Ahead only",
}

# Load the model once at import time.
print("Loading T1 ensemble model...", flush=True)
MODEL = load_model()
print("Model loaded.", flush=True)


def load_image_to_bgr(image_input: np.ndarray | str | Path | Image.Image | None) -> np.ndarray | None:
    """Load an image from a filepath, PIL Image, or NumPy array and convert to contiguous uint8 BGR.

    Supports .ppm, .png, .jpg, .jpeg, .bmp, .webp, and other formats.
    """
    if image_input is None:
        return None
    if isinstance(image_input, (str, Path)):
        path = str(image_input)
        if not os.path.exists(path):
            return None
        # Handle file paths including PPM
        im = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
        if im is None:
            # Fallback to PIL in case OpenCV build has issues with certain PPM variants
            pil_img = Image.open(path).convert("RGB")
            im = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
        return to_bgr(im)
    if isinstance(image_input, Image.Image):
        rgb = np.array(image_input.convert("RGB"))
        return cv2.cvtColor(to_bgr(rgb), cv2.COLOR_RGB2BGR)
    if isinstance(image_input, np.ndarray):
        # Gradio provides RGB for numpy type
        return cv2.cvtColor(to_bgr(image_input), cv2.COLOR_RGB2BGR)
    if hasattr(image_input, "name"):
        return load_image_to_bgr(image_input.name)
    return None


def predict_with_preview(image_input: np.ndarray | str | Path | None) -> tuple[np.ndarray | None, dict[str, float]]:
    """Predict traffic sign class and return (RGB preview, confidence dictionary)."""
    if image_input is None:
        return None, {}

    bgr = load_image_to_bgr(image_input)
    if bgr is None:
        return None, {}

    probabilities = MODEL.predict_proba_images([bgr])[0]
    preds = {CLASS_NAMES[i]: float(probabilities[i]) for i in range(5)}
    rgb_preview = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return rgb_preview, preds


def predict(image: np.ndarray | str | Path | None) -> dict[str, float]:
    """Predict the traffic sign class from an uploaded image or filepath.

    Parameters
    ----------
    image : np.ndarray | str | Path | None
        RGB uint8 image, filepath (.ppm, .png, etc.), or None if cleared.

    Returns
    -------
    dict[str, float]
        Mapping from class name to probability, consumed by gr.Label.
    """
    _, preds = predict_with_preview(image)
    return preds


# Gradio UI with support for standard images and .ppm files
with gr.Blocks(title="🚦 Traffic Sign Classifier") as demo:
    gr.Markdown("# 🚦 Traffic Sign Classifier")
    gr.Markdown(
        "Drop or upload a traffic sign image in **any format** (including **.ppm**, **.png**, **.jpg**, **.jpeg**, **.bmp**, **.webp**). "
        "The model will predict the sign tag with class probabilities."
    )
    with gr.Row():
        with gr.Column():
            with gr.Tabs():
                with gr.Tab("🖼️ Image Drop / Upload"):
                    img_input = gr.Image(
                        type="filepath", label="Upload or Drag Image (.ppm, .png, .jpg, etc.)")
                    btn_img = gr.Button("Predict Image", variant="primary")

        with gr.Column():
            preview_img = gr.Image(label="Image Preview", interactive=False)
            output_label = gr.Label(num_top_classes=5, label="Prediction")

    # Wire events for both automatic change and explicit button click
    img_input.change(fn=predict_with_preview, inputs=img_input,
                     outputs=[preview_img, output_label])
    btn_img.click(fn=predict_with_preview, inputs=img_input,
                  outputs=[preview_img, output_label])


if __name__ == "__main__":
    demo.launch()
