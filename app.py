# app.py – Final Smart Image Caption Generator with Auto Audio (no language dropdown)
# Run: streamlit run app.py

import os
os.environ["DISABLE_TRANSFORMERS_TF"] = "1"  # avoid TF / Keras 3 issues

import time
from io import BytesIO

import streamlit as st
from PIL import Image
import torch
from transformers import pipeline
from gtts import gTTS  # audio

# Try BLIP imports; if unavailable, fall back to ViT-GPT2 pipeline only
try:
    from transformers import BlipProcessor, BlipForConditionalGeneration
    HAVE_BLIP = True
except ImportError:
    HAVE_BLIP = False


# =========================
# Page config + custom CSS
# =========================
st.set_page_config(
    page_title="Caption Generator",
    page_icon="📷",
    layout="centered",
)

st.markdown(
    """
    <style>
    .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
        max-width: 900px;
    }
    .title-block {
        text-align: center;
        margin-bottom: 1.5rem;
    }
    .title-block h1 {
        margin-bottom: 0.3rem;
    }
    .title-subtext {
        font-size: 0.95rem;
        color: #d1d5db;
    }
    .caption-box {
        background-color: #111827;
        border-radius: 0.75rem;
        padding: 1rem 1.25rem;
        border: 1px solid #374151;
        color: #e5e7eb;
        font-size: 1rem;
    }
    .small-label {
        font-size: 0.85rem;
        color: #9ca3af;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# =========================
# Title / Header (centered)
# =========================
st.markdown(
    """
    <div class="title-block">
        <h1>📸 Smart Image Caption Generator</h1>
        <p class="title-subtext">
            Upload any real photo – yourself, friends, pets, trips, or objects – and get a
            clean English caption, ready-to-post social media text, and automatic audio version.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

if not HAVE_BLIP:
    st.info(
        "Running in compatibility mode (ViT-GPT2). "
        "Upgrade the `transformers` library to enable the BLIP model for even better captions."
    )

st.divider()

# =========================
# Sidebar – simple extras
# =========================
st.sidebar.header("✨ Caption Extras")

add_hashtags = st.sidebar.checkbox(
    "Generate hashtags for social media", value=True
)
show_image_info = st.sidebar.checkbox(
    "Show image details (resolution & size)", value=True
)

st.sidebar.markdown("---")
st.sidebar.caption("On phone, open this sidebar with the ☰ button at top-left.")


# =========================
# Load model(s) (cached)
# =========================
@st.cache_resource
def load_model():
    """
    If BLIP is available: use BLIP-base.
    Otherwise: fall back to ViT-GPT2 image captioning pipeline.
    """
    if HAVE_BLIP:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        processor = BlipProcessor.from_pretrained(
            "Salesforce/blip-image-captioning-base"
        )
        model = BlipForConditionalGeneration.from_pretrained(
            "Salesforce/blip-image-captioning-base"
        )
        model.to(device)
        model.eval()
        return {"type": "blip", "processor": processor, "model": model, "device": device}
    else:
        captioner = pipeline(
            "image-to-text",
            model="nlpconnect/vit-gpt2-image-captioning",
            framework="pt",
            device=-1,  # CPU
        )
        return {"type": "vit", "pipeline": captioner}


# =========================
# Helpers
# =========================
def generate_caption(image, bundle, max_tokens=25):
    """Generate a caption using BLIP if available, else ViT-GPT2 pipeline."""
    if bundle["type"] == "blip":
        processor = bundle["processor"]
        model = bundle["model"]
        device = bundle["device"]

        inputs = processor(images=image, return_tensors="pt").to(device)

        with torch.no_grad():
            output_ids = model.generate(
                **inputs,
                max_new_tokens=max_tokens,
                num_beams=3,
                early_stopping=True,
            )

        caption = processor.decode(output_ids[0], skip_special_tokens=True)
    else:
        captioner = bundle["pipeline"]
        outputs = captioner(image, max_new_tokens=max_tokens)
        caption = outputs[0]["generated_text"]

    caption = caption.strip()
    if caption and caption[-1] not in ".!?":
        caption += "."
    if caption:
        caption = caption[0].upper() + caption[1:]
    return caption


STOPWORDS = {
    "the", "a", "an", "and", "of", "on", "in", "with", "to", "for", "at",
    "is", "are", "this", "that", "it", "its", "his", "her", "their", "near",
    "by", "from", "there", "here", "over", "under", "into", "out"
}


def build_hashtags(caption, max_tags=8):
    """Simple hashtag generator from caption words."""
    import re

    text = caption.lower()
    text = re.sub(r"[^\w\s]", "", text)
    words = text.split()

    tags = []
    seen = set()
    for w in words:
        if len(w) < 3:
            continue
        if w in STOPWORDS:
            continue
        if w in seen:
            continue
        seen.add(w)
        tags.append(f"#{w}")
        if len(tags) >= max_tags:
            break
    return tags


# =========================
# Session state for history
# =========================
if "history" not in st.session_state:
    st.session_state.history = []  # list of {caption, time}


# =========================
# Main upload section
# =========================
uploaded_image = st.file_uploader(
    "Choose an image",
    type=["jpg", "jpeg", "png"],
    help="For best results, use clear photos (portraits, pets, scenery, or objects).",
)

if uploaded_image is not None:
    # Show uploaded image
    st.subheader("Your uploaded image")
    image = Image.open(uploaded_image).convert("RGB")
    st.image(image, use_column_width=True)

    # Optional image info
    if show_image_info:
        width, height = image.size
        size_bytes = uploaded_image.size
        size_mb = size_bytes / (1024 * 1024)
        st.markdown(
            f"<p class='small-label'>Resolution: {width}×{height} • File size: {size_mb:.2f} MB</p>",
            unsafe_allow_html=True,
        )

    # Generate caption
    with st.spinner("🔍 Analysing image and generating caption..."):
        start_time = time.perf_counter()
        bundle = load_model()
        try:
            caption = generate_caption(image, bundle, max_tokens=25)
        except Exception as e:
            caption = ""
            st.error(f"Error while generating caption: {e}")
        elapsed = time.perf_counter() - start_time

    if caption:
        # Save to history
        st.session_state.history.insert(
            0, {"caption": caption, "time": f"{elapsed:.1f} sec"}
        )
        st.session_state.history = st.session_state.history[:5]

        st.subheader("Generated Caption 📝")
        st.markdown(
            f"<div class='caption-box'>{caption}</div>",
            unsafe_allow_html=True,
        )
        st.markdown(
            f"<p class='small-label'>Generated in {elapsed:.1f} seconds</p>",
            unsafe_allow_html=True,
        )

        # --- Audio (TTS) with default accent ---
        try:
            tts = gTTS(caption, lang="en-in")
            audio_buffer = BytesIO()
            tts.write_to_fp(audio_buffer)
            audio_buffer.seek(0)
            st.audio(audio_buffer, format="audio/mp3")
        except Exception as e:
            st.warning(f"Audio generation failed: {e}")

        # Hashtags
        hashtags = build_hashtags(caption) if add_hashtags else []
        if hashtags:
            st.markdown("**Suggested hashtags**")
            st.markdown(
                f"<div class='caption-box'>{' '.join(hashtags)}</div>",
                unsafe_allow_html=True,
            )

        # Copy-ready final text (caption + hashtags)
        st.markdown("**Copy-ready text (for Instagram, LinkedIn, etc.)**")
        full_text = caption
        if hashtags:
            full_text += "\n\n" + " ".join(hashtags)

        editable_text = st.text_area(
            "",
            value=full_text,
            height=120,
        )

        # Download as .txt
        txt_bytes = editable_text.encode("utf-8")
        st.download_button(
            label="⬇️ Download caption + hashtags as .txt",
            data=txt_bytes,
            file_name="image_caption.txt",
            mime="text/plain",
        )
    else:
        st.warning("Could not generate a meaningful caption for this image.")


# =========================
# Caption history section
# =========================
if st.session_state.history:
    st.divider()
    st.subheader("🕒 Recent Captions (this session)")

    for item in st.session_state.history:
        st.markdown(
            f"<div class='caption-box'>{item['caption']}</div>",
            unsafe_allow_html=True,
        )
        st.markdown(
            f"<p class='small-label'>Generated in {item['time']}</p>",
            unsafe_allow_html=True,
        )

    if st.button("Clear history"):
        st.session_state.history = []
        st.rerun()
