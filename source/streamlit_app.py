import os
import time
from io import BytesIO

import numpy as np
import streamlit as st
from PIL import Image

import torch

# Ensure repo root is on sys.path so imports like `models.*` work when running via Streamlit
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from source.inference import load_model, prepare_image
from utils.common import vis_parsing_maps

# Streamlit server defaults so the user can run:
#   streamlit run source/streamlit_app.py
# without extra --server.port/--server.address flags.
# Can still be overridden externally.
os.environ.setdefault("STREAMLIT_SERVER_PORT", "8502")
os.environ.setdefault("STREAMLIT_SERVER_ADDRESS", "localhost")

st.set_page_config(page_title="Face Parsing", layout="wide")


# ------------------------------------------------------------
# 1) Colour palette (fallback if `label_colors` not available)
# ------------------------------------------------------------
# This matches the 19‑class CelebAMask‑HQ palette used by BiSeNet.
# If utils.common already defines `label_colors`, it will be overridden.
try:
    from utils.common import label_colors
except ImportError:
    label_colors = [
        [0, 0, 0],       # 0: background
        [204, 0, 0],     # 1: skin
        [76, 153, 0],    # 2: left_brow
        [204, 204, 0],   # 3: right_brow
        [51, 51, 255],   # 4: left_eye
        [204, 0, 204],   # 5: right_eye
        [0, 255, 255],   # 6: eye_glass
        [255, 204, 204], # 7: left_ear
        [102, 51, 0],    # 8: right_ear
        [255, 0, 0],     # 9: earring
        [102, 204, 0],   # 10: nose
        [255, 255, 0],   # 11: mouth
        [0, 0, 153],     # 12: upper_lip
        [0, 0, 204],     # 13: lower_lip
        [255, 51, 153],  # 14: neck
        [0, 204, 204],   # 15: neck_l
        [0, 153, 76],    # 16: cloth
        [102, 153, 0],   # 17: hair
        [153, 51, 102],  # 18: hat
    ]
    label_colors = np.array(label_colors, dtype=np.uint8)


# --------------------
# Helpers
# --------------------

def overlay_parsing(pil_image: Image.Image, predicted_mask: np.ndarray) -> Image.Image:
    """Return an RGB visualization image using the repo's color mapping."""
    tmp_path = os.path.join(st.session_state.get("tmp_dir", "."), "_tmp_vis.png")
    vis_parsing_maps(
        pil_image,
        predicted_mask,
        save_image=True,
        save_path=tmp_path,
    )
    return Image.open(tmp_path).convert("RGB")


def create_overlay_array(image_rgb: np.ndarray, mask: np.ndarray, alpha: float = 0.5) -> np.ndarray:
    """
    In‑memory blending of segmentation mask over an RGB image.
    image_rgb: (H, W, 3) uint8 array
    mask:      (H, W) int array with class indices
    Returns:   blended RGB (uint8)
    """
    # Apply colour map
    overlay = label_colors[mask]  # (H, W, 3)
    blended = (image_rgb * (1 - alpha) + overlay * alpha).astype(np.uint8)
    return blended


# --------------------
# Model helpers
# --------------------

def run_inference_pytorch(model_name: str, weight_path: str, pil_image: Image.Image):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    num_classes = 19
    model = load_model(model_name, num_classes, weight_path, device)

    # preprocess
    image_batch = prepare_image(pil_image).to(device)
    with torch.no_grad():
        output = model(image_batch)[0]
        predicted_mask = output.squeeze(0).cpu().numpy().argmax(0)

    # restore mask to original resolution
    mask_pil = Image.fromarray(predicted_mask.astype(np.uint8))
    restored_mask = mask_pil.resize(pil_image.size, resample=Image.NEAREST)
    predicted_mask = np.array(restored_mask)
    return predicted_mask


# --------------------
# Cache model
# --------------------
@st.cache_resource(show_spinner=False)
def get_model(model_name: str, weight_path: str):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    num_classes = 19
    model = load_model(model_name, num_classes, weight_path, device)
    return model, device


def run_cached_model(model, device, pil_image: Image.Image):
    image_batch = prepare_image(pil_image).to(device)
    with torch.no_grad():
        output = model(image_batch)[0]
        predicted_mask = output.squeeze(0).cpu().numpy().argmax(0)

    mask_pil = Image.fromarray(predicted_mask.astype(np.uint8))
    restored_mask = mask_pil.resize(pil_image.size, resample=Image.NEAREST)
    return np.array(restored_mask)


# --------------------
# UI
# --------------------
weight_default = "./weights/resnet34.pt"


st.title("Face Parsing (BiSeNet)")

with st.sidebar:
    st.header("Model")
    model_name = st.selectbox("Backbone", ["resnet34", "resnet18"], index=0)
    weight_path = st.text_input("Weights path", value=weight_default)

    if st.button("Reload model"):
        st.cache_resource.clear()
        st.rerun()

    st.markdown("---")
    st.caption(f"CUDA available: {torch.cuda.is_available()}")


# Set tmp dir for visualization
if "tmp_dir" not in st.session_state:
    tmp_dir = os.path.join(os.getcwd(), "_streamlit_tmp")
    os.makedirs(tmp_dir, exist_ok=True)
    st.session_state.tmp_dir = tmp_dir


model, device = get_model(model_name, weight_path)

col1, col2 = st.columns(2)

with col1:
    st.subheader("1) Upload an image")
    uploaded = st.file_uploader("Choose an image", type=["png", "jpg", "jpeg", "bmp"])

    if uploaded is not None:
        pil = Image.open(uploaded).convert("RGB")
        st.image(pil, caption="Original", use_container_width=True)

        mask = run_cached_model(model, device, pil)

        # Save overlay consistently using vis_parsing_maps (it writes a file)
        overlay_path = os.path.join(st.session_state.tmp_dir, f"overlay_{int(time.time()*1000)}.png")
        vis_parsing_maps(
            pil,
            mask,
            save_image=True,
            save_path=overlay_path,
        )
        overlay_img = Image.open(overlay_path).convert("RGB")

        st.image(overlay_img, caption="Parsed overlay", use_container_width=True)


with col2:
    st.subheader("2) Live webcam (improved)")

    try:
        from streamlit_webrtc import webrtc_streamer, VideoProcessorBase
        from av import VideoFrame
        import cv2

        # ---------------------------------------------------------
        # Webcam processor (fixed: now has a `name` attribute)
        # ---------------------------------------------------------
        class FaceParsingProcessor(VideoProcessorBase):
            def __init__(self) -> None:
                # capture model & device from outer scope (already initialised)
                self.model = model
                self.device = device
                self.name = "FaceParsingProcessor"

            def recv(self, frame: VideoFrame) -> VideoFrame:
                img = frame.to_ndarray(format="bgr24")
                rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                pil = Image.fromarray(rgb)

                # run the cached model
                mask = run_cached_model(self.model, self.device, pil)

                # In‑memory blending (fast, no temporary files)
                blended_rgb = create_overlay_array(rgb, mask, alpha=0.5)
                out_bgr = cv2.cvtColor(blended_rgb, cv2.COLOR_RGB2BGR)

                return VideoFrame.from_ndarray(out_bgr, format="bgr24")

        webrtc_ctx = webrtc_streamer(
            key="face-parsing-webcam",
            video_processor_factory=FaceParsingProcessor,
            media_stream_constraints={"video": True, "audio": False},
            async_processing=True,
        )

    except ImportError:
        st.warning("Webcam not available. Install streamlit-webrtc and av.")
    except Exception as e:
        st.error(f"Webcam error: {e}")


