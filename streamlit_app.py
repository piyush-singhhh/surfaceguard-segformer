from pathlib import Path

import cv2
import numpy as np
import segmentation_models_pytorch as smp
import streamlit as st
import torch
from scipy.ndimage import label


ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "models"
SAMPLE_DIR = ROOT / "sample_images"

IMAGE_HEIGHT = 128
IMAGE_WIDTH = 800
ENCODERS = ("mit_b3", "mit_b4")

# Dictionary order matches the model's four output channels.
BEST_PARAMS = {
    "defect_a": {"threshold": 0.35, "min_area": 48},
    "defect_b": {"threshold": 0.35, "min_area": 48},
    "defect_c": {"threshold": 0.45, "min_area": 48},
    "defect_d": {"threshold": 0.35, "min_area": 48},
}

CLASS_COLORS = {
    "defect_a": ("Red", (239, 68, 68)),
    "defect_b": ("Amber", (245, 158, 11)),
    "defect_c": ("Teal", (20, 184, 166)),
    "defect_d": ("Purple", (139, 92, 246)),
}


@st.cache_resource
def load_models():
    models = []
    paths = {
        encoder: MODEL_DIR / f"segformer_{encoder}.pth"
        for encoder in ENCODERS
    }

    missing = [path.name for path in paths.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            f"Add these checkpoints to the models folder: {', '.join(missing)}."
        )

    for encoder, path in paths.items():
        model = smp.Segformer(
            encoder_name=encoder,
            encoder_weights=None,
            in_channels=1,
            classes=len(BEST_PARAMS),
            activation=None,
        )

        weights = torch.load(path, map_location="cpu", weights_only=True)
        model.load_state_dict(weights)
        models.append(model.eval())
        del weights

    return models


def decode_image(image_bytes):
    if not image_bytes:
        return None

    try:
        return cv2.imdecode(
            np.frombuffer(image_bytes, dtype=np.uint8),
            cv2.IMREAD_UNCHANGED,
        )
    except cv2.error:
        return None


def prepare_image(raw):
    # Match the grayscale preprocessing in the Kaggle notebook.
    if raw.ndim == 2:
        gray = raw
    elif raw.shape[2] == 3:
        gray = cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY)
    elif raw.shape[2] == 4:
        gray = cv2.cvtColor(raw, cv2.COLOR_BGRA2GRAY)
    else:
        gray = raw[..., 0]

    if gray.shape != (IMAGE_HEIGHT, IMAGE_WIDTH):
        gray = cv2.resize(
            gray,
            (IMAGE_WIDTH, IMAGE_HEIGHT),
            interpolation=cv2.INTER_AREA,
        )

    gray = gray.astype(np.float32) / 255.0
    return torch.from_numpy(gray)[None, None]


def predict_tta(model, image):
    # Average the original, horizontal-flip, and vertical-flip predictions.
    original = torch.sigmoid(model(image))

    horizontal = torch.sigmoid(model(torch.flip(image, dims=[3])))
    horizontal = torch.flip(horizontal, dims=[3])

    vertical = torch.sigmoid(model(torch.flip(image, dims=[2])))
    vertical = torch.flip(vertical, dims=[2])

    return (original + horizontal + vertical) / 3.0


def filter_small_predictions(mask, min_area):
    components, _ = label(mask)
    areas = np.bincount(components.ravel())
    keep = areas >= min_area
    keep[0] = False  # Label zero is the background.
    return keep[components]


@torch.inference_mode()
def predict_masks(raw, models):
    image = prepare_image(raw)
    original_height, original_width = raw.shape[:2]

    probabilities = torch.zeros(
        (1, len(BEST_PARAMS), IMAGE_HEIGHT, IMAGE_WIDTH),
        dtype=torch.float32,
    )

    for model in models:
        probabilities += predict_tta(model, image).float() / len(models)

    masks = {}
    for channel, (defect, settings) in enumerate(BEST_PARAMS.items()):
        probability_map = probabilities[0, channel].numpy()

        # Resize probabilities before thresholding, as in Kaggle test inference.
        if (original_height, original_width) != (IMAGE_HEIGHT, IMAGE_WIDTH):
            probability_map = cv2.resize(
                probability_map,
                (original_width, original_height),
                interpolation=cv2.INTER_LINEAR,
            )

        masks[defect] = filter_small_predictions(
            probability_map >= settings["threshold"],
            settings["min_area"],
        )

    return masks


def make_display_image(raw):
    # Display conversion is separate from model preprocessing.
    display = raw
    if display.dtype != np.uint8:
        display = cv2.normalize(
            display, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U
        )

    if display.ndim == 2:
        return cv2.cvtColor(display, cv2.COLOR_GRAY2RGB)
    if display.shape[2] == 3:
        return cv2.cvtColor(display, cv2.COLOR_BGR2RGB)
    if display.shape[2] == 4:
        return cv2.cvtColor(display, cv2.COLOR_BGRA2RGB)
    return cv2.cvtColor(display[..., 0], cv2.COLOR_GRAY2RGB)


def make_overlay(original, detected):
    overlay = original.copy()

    for defect, mask in detected.items():
        _, rgb = CLASS_COLORS[defect]
        color = np.asarray(rgb, dtype=np.float32)
        overlay[mask] = (0.45 * overlay[mask] + 0.55 * color).astype(np.uint8)

    return overlay


st.set_page_config(page_title="SurfaceGuard AI", layout="wide")
st.title("SurfaceGuard AI")
st.write("Inspect a surface image with your SegFormer B3 + B4 model.")

source = st.radio(
    "Image source",
    ["Try a sample", "Upload an image"],
    horizontal=True,
)

if source == "Try a sample":
    samples = sorted(
        path
        for path in SAMPLE_DIR.iterdir()
        if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png"}
    ) if SAMPLE_DIR.is_dir() else []

    if not samples:
        st.info("Sample images are unavailable. Choose Upload an image to continue.")
        st.stop()

    selected = st.selectbox(
        "Choose a sample image",
        samples,
        format_func=lambda path: path.stem.replace("_", " ").title(),
    )
    image_bytes = selected.read_bytes()
else:
    uploaded = st.file_uploader(
        "Choose a PNG or JPEG",
        type=["png", "jpg", "jpeg"],
    )
    if uploaded is None:
        st.stop()

    image_bytes = uploaded.getvalue()

raw = decode_image(image_bytes)
if raw is None:
    st.error("This image could not be read. Choose a valid PNG or JPEG.")
    st.stop()

original = make_display_image(raw)
predict_clicked = st.button("Predict", type="primary")

original_column, result_column = st.columns(2)

with original_column:
    st.subheader("Original image")
    st.image(original)

with result_column:
    st.subheader("Segmentation result")

    if not predict_clicked:
        st.caption("Click Predict to identify and locate defects.")
        st.stop()

    try:
        with st.spinner("Inspecting the image…"):
            masks = predict_masks(raw, load_models())
    except FileNotFoundError as error:
        st.error(str(error))
        st.stop()

    detected = {
        defect: mask
        for defect, mask in masks.items()
        if mask.any()
    }

    if detected:
        st.image(make_overlay(original, detected), caption="Predicted defect regions")
        st.markdown("**Detected defect classes**")
        for defect in detected:
            color_name, _ = CLASS_COLORS[defect]
            st.write(f"`{defect}` · {color_name}")
    else:
        st.info("No defect regions passed the model’s thresholds and area filters.")

if detected:
    with st.expander("View individual segmentation masks"):
        for defect, mask in detected.items():
            st.image(
                mask.astype(np.uint8) * 255,
                caption=f"{defect} · white pixels show the predicted region",
            )

            