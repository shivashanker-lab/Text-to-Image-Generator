from __future__ import annotations

import time
import traceback
from io import BytesIO
from pathlib import Path
from urllib.parse import quote

import numpy as np
import pandas as pd
import requests
import streamlit as st
from PIL import Image

# ============================================================
# PATHS
# ============================================================

APP_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = APP_DIR.parent


def _find_comparison_dir() -> Path:
    for base in (PROJECT_ROOT, APP_DIR):
        candidate = base / "outputs" / "comparisons"
        if candidate.is_dir():
            return candidate
    return PROJECT_ROOT / "outputs" / "comparisons"


COMPARISON_DIR = _find_comparison_dir()

# ============================================================
# SETTINGS
# ============================================================

APP_TITLE = "Text-to-Image Studio"
APP_ICON = "🖼️"

DEFAULT_PROMPT = "A cinematic blue tree in a peaceful forest at sunset"

DEFAULT_NEGATIVE_PROMPT = (
    "low quality, worst quality, blurry, out of focus, noisy, grainy, "
    "jpeg artifacts, distorted, deformed, bad anatomy, extra fingers, "
    "extra limbs, cropped, watermark, text, logo, oversaturated"
)

EXAMPLE_PROMPTS = [
    "A cinematic blue tree in a peaceful forest at sunset",
    "A black sports car on a wet city road at night",
    "A child in a pink dress climbing a staircase",
    "A futuristic city skyline at night",
    "A detailed mountain landscape at sunrise",
]

# Hosted models (Hugging Face Inference). You can change these IDs.
# "steps": None -> user slider is used. A number -> fixed value for that model.
MODEL_OPTIONS = {
    "FLUX.1 schnell (fast)": {
        "id": "black-forest-labs/FLUX.1-schnell",
        "negative": False,
        "guidance": False,
        "steps": 4,
    },
    "Stable Diffusion XL": {
        "id": "stabilityai/stable-diffusion-xl-base-1.0",
        "negative": True,
        "guidance": True,
        "steps": None,
    },
}

BACKENDS = [
    "Hugging Face (needs token)",
    "Pollinations (needs free key)",
]

COOLDOWN_SECONDS = 20       # wait between generations per visitor
MAX_PER_SESSION = 25        # protects your quota from one visitor

st.set_page_config(
    page_title=APP_TITLE,
    page_icon=APP_ICON,
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .app-title {font-size: 2.7rem; font-weight: 750;
        letter-spacing: -0.035em; margin-bottom: 0.15rem;}
    .app-subtitle {color: #707070; font-size: 1.05rem; margin-bottom: 1.25rem;}
    .sidebar-heading {font-size: 0.82rem; font-weight: 650;
        text-transform: uppercase; letter-spacing: 0.08em; opacity: 0.58;
        margin-top: 0.7rem; margin-bottom: 0.5rem;}
    </style>
    """,
    unsafe_allow_html=True,
)

# ============================================================
# HELPERS
# ============================================================


def image_to_png_bytes(image: Image.Image) -> bytes:
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def get_secret(name: str, default: str = "") -> str:
    try:
        return str(st.secrets.get(name, default))
    except Exception:
        return default


def initialize_session():
    st.session_state.setdefault("current_page", "converter")
    st.session_state.setdefault("last_call", 0.0)
    st.session_state.setdefault("call_count", 0)


def clear_generated_result():
    for key in [
        "generated_image",
        "generation_details",
        "generation_time",
        "generation_mode",
        "generation_prompt",
    ]:
        st.session_state.pop(key, None)


class GenerationError(Exception):
    """Error with a message that is safe to show to visitors."""


# ============================================================
# IMAGE BACKENDS
# ============================================================


def generate_huggingface(prompt, negative_prompt, steps, guidance, seed, model_cfg):
    token = get_secret("HF_TOKEN")
    if not token:
        raise GenerationError(
            "HF_TOKEN is missing. Add it in Manage app > Settings > Secrets, "
            "or switch the backend to Pollinations."
        )

    from huggingface_hub import InferenceClient

    client = InferenceClient(token=token, timeout=120)

    kwargs = {"model": model_cfg["id"], "seed": int(seed)}
    kwargs["num_inference_steps"] = (
        model_cfg["steps"] if model_cfg["steps"] is not None else int(steps)
    )
    if model_cfg["guidance"]:
        kwargs["guidance_scale"] = float(guidance)
    if model_cfg["negative"] and negative_prompt:
        kwargs["negative_prompt"] = negative_prompt

    last_error = None
    for attempt in range(3):
        try:
            return client.text_to_image(prompt, **kwargs)
        except Exception as exc:  # noqa: BLE001
            last_error = exc
            text = str(exc).lower()
            if "429" in text or "too many" in text or "rate" in text:
                time.sleep(8 * (attempt + 1))
                continue
            if "503" in text or "loading" in text or "timeout" in text:
                time.sleep(10 * (attempt + 1))
                continue
            if "402" in text or "credit" in text or "quota" in text:
                raise GenerationError(
                    "The monthly free quota of the Hugging Face token is used up. "
                    "Try the Pollinations backend or come back later."
                ) from exc
            if "401" in text or "403" in text or "unauthorized" in text:
                raise GenerationError(
                    "Hugging Face rejected the token. Check HF_TOKEN in Secrets "
                    "(it needs permission to call Inference Providers)."
                ) from exc
            raise GenerationError(f"Hugging Face error: {str(exc)[:300]}") from exc

    raise GenerationError(
        "The service is busy (rate limited). Please wait a minute and try again."
    ) from last_error


def generate_pollinations(prompt, seed):
    key = get_secret("POLLINATIONS_KEY")
    if not key:
        raise GenerationError(
            "Pollinations now needs a free API key. Create one at "
            "enter.pollinations.ai and add POLLINATIONS_KEY in Secrets."
        )

    url = f"https://gen.pollinations.ai/image/{quote(prompt)}"
    params = {"model": "flux", "width": 768, "height": 768, "seed": int(seed)}
    headers = {"Authorization": f"Bearer {key}"}

    last_status = None
    for attempt in range(3):
        try:
            r = requests.get(url, params=params, headers=headers, timeout=120)
        except requests.RequestException as exc:
            raise GenerationError(f"Could not reach Pollinations: {exc}") from exc

        last_status = r.status_code
        if r.status_code == 200 and r.headers.get("content-type", "").startswith("image"):
            return Image.open(BytesIO(r.content))
        if r.status_code == 402:
            raise GenerationError(
                "Pollinations has no free credit (pollen) left on this key. "
                "Wait for the daily free credit or use the Hugging Face backend."
            )
        if r.status_code in (401, 403):
            raise GenerationError("Pollinations rejected the key. Check POLLINATIONS_KEY in Secrets.")
        if r.status_code in (429, 502, 503, 504):
            time.sleep(8 * (attempt + 1))
            continue
        raise GenerationError(f"Pollinations returned status {r.status_code}.")

    raise GenerationError(
        f"Pollinations is busy (status {last_status}). Try again in a minute."
    )


def generate_image(prompt, negative_prompt, steps, guidance, seed, backend, model_name):
    if backend.startswith("Hugging Face"):
        cfg = MODEL_OPTIONS[model_name]
        image = generate_huggingface(prompt, negative_prompt, steps, guidance, seed, cfg)
        used_steps = cfg["steps"] if cfg["steps"] is not None else steps
        used_guidance = guidance if cfg["guidance"] else None
        label = model_name
    else:
        image = generate_pollinations(prompt, seed)
        used_steps, used_guidance, label = None, None, "Pollinations (flux)"

    return {
        "image": image,
        "seed": seed,
        "steps": used_steps,
        "guidance_scale": used_guidance,
        "device": f"Cloud API - {label}",
        "lora_active": False,
    }


@st.cache_data(show_spinner=False, ttl=3600, max_entries=50)
def cached_generate(prompt, negative_prompt, steps, guidance, seed, backend, model_name):
    """Same inputs => no new API call, so your quota is not wasted."""
    return generate_image(
        prompt, negative_prompt, steps, guidance, seed, backend, model_name
    )


# ============================================================
# SIDEBAR
# ============================================================


def nav_button(label: str, page: str):
    active = st.session_state["current_page"] == page
    if st.button(label, width="stretch", type="primary" if active else "secondary"):
        st.session_state["current_page"] = page
        st.rerun()


def render_sidebar():
    with st.sidebar:
        st.markdown("## 🖼️ Text-to-Image")
        st.caption("Internship Project")
        st.divider()

        st.markdown('<div class="sidebar-heading">Generation</div>', unsafe_allow_html=True)
        nav_button("🖼️ Text-to-Image Converter", "converter")

        st.markdown(
            '<div class="sidebar-heading">Research & Documentation</div>',
            unsafe_allow_html=True,
        )
        nav_button("🔍 Attention Explorer", "attention")
        nav_button("📘 Project Information", "information")

        st.divider()
        remaining = MAX_PER_SESSION - st.session_state["call_count"]
        st.caption(f"Generations left this session: {max(remaining, 0)}")

        if st.button("Clear Generated Result", width="stretch"):
            clear_generated_result()
            st.rerun()


# ============================================================
# CONVERTER PAGE
# ============================================================


def render_converter():
    st.markdown('<div class="app-title">Text-to-Image Converter</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="app-subtitle">Describe an idea and transform it into an image.</div>',
        unsafe_allow_html=True,
    )
    st.divider()

    st.markdown("### Generation Engine")
    col_a, col_b = st.columns(2)
    with col_a:
        backend = st.radio("Backend", BACKENDS, horizontal=False)
    with col_b:
        if backend.startswith("Hugging Face"):
            model_name = st.selectbox("Model", list(MODEL_OPTIONS.keys()))
        else:
            model_name = ""
            st.caption("Needs a free key from enter.pollinations.ai in Secrets.")

    st.markdown("### Prompt")
    example_choice = st.selectbox(
        "Example prompts",
        ["Custom prompt", *EXAMPLE_PROMPTS],
        label_visibility="collapsed",
    )
    initial_prompt = (
        st.session_state.get("prompt_value", DEFAULT_PROMPT)
        if example_choice == "Custom prompt"
        else example_choice
    )
    prompt = st.text_area(
        "Describe your image",
        value=initial_prompt,
        height=115,
        max_chars=500,
        placeholder="Example: A cinematic portrait of a traveler in the mountains...",
        label_visibility="collapsed",
    )
    st.session_state["prompt_value"] = prompt

    cfg = MODEL_OPTIONS.get(model_name, {"negative": False, "guidance": False, "steps": 0})
    uses_hf = backend.startswith("Hugging Face")

    with st.expander("⚙️ Quality Controls", expanded=False):
        c1, c2 = st.columns(2)
        with c1:
            steps = st.slider(
                "Inference Steps", 20, 40, 30, 1,
                disabled=not uses_hf or cfg["steps"] is not None,
            )
        with c2:
            guidance = st.slider(
                "Guidance Scale", 5.0, 9.0, 7.5, 0.5,
                disabled=not (uses_hf and cfg["guidance"]),
            )
        seed = st.number_input("Seed", 0, 2_147_483_647, 42, 1)
        negative_prompt = st.text_area(
            "Negative Prompt",
            value=DEFAULT_NEGATIVE_PROMPT,
            height=90,
            disabled=not (uses_hf and cfg["negative"]),
        )
        if not uses_hf or not (cfg["negative"] or cfg["guidance"]):
            st.caption("Some controls are disabled because the selected engine does not use them.")

    st.markdown("### Generate")
    if st.button("✨ Generate Image", type="primary", width="stretch"):
        clean_prompt = prompt.strip()
        if not clean_prompt:
            st.warning("Please enter a prompt before generating.")
            return

        wait = COOLDOWN_SECONDS - (time.time() - st.session_state["last_call"])
        if wait > 0:
            st.warning(f"Please wait {int(wait) + 1} more seconds before generating again.")
        elif st.session_state["call_count"] >= MAX_PER_SESSION:
            st.warning("You reached the generation limit for this session. Please come back later.")
        else:
            st.session_state["last_call"] = time.time()
            started = time.perf_counter()
            try:
                with st.spinner("Generating your image... this can take up to a minute."):
                    result = cached_generate(
                        clean_prompt,
                        negative_prompt.strip(),
                        int(steps),
                        float(guidance),
                        int(seed),
                        backend,
                        model_name,
                    )
                elapsed = time.perf_counter() - started
                st.session_state["call_count"] += 1
                st.session_state["generated_image"] = result["image"]
                st.session_state["generation_details"] = result
                st.session_state["generation_time"] = elapsed
                st.session_state["generation_mode"] = model_name or "Pollinations"
                st.session_state["generation_prompt"] = clean_prompt
                st.success(f"Image generated in {elapsed:.1f} seconds.")
            except GenerationError as exc:
                st.error(str(exc))
            except Exception:  # noqa: BLE001
                st.error("The image could not be generated.")
                with st.expander("Technical Details"):
                    st.code(traceback.format_exc(), language="text")

    render_result()


def render_result():
    if "generated_image" not in st.session_state:
        return

    image = st.session_state["generated_image"]
    details = st.session_state.get("generation_details", {})
    elapsed = st.session_state.get("generation_time", 0.0)

    st.divider()
    st.markdown("### Generated Result")
    image_col, detail_col = st.columns([2.25, 1], gap="large")

    with image_col:
        st.image(image, caption="Generated Image", width="stretch")

    with detail_col:
        st.markdown("#### Generation Details")
        st.markdown("**Model**")
        st.write(st.session_state.get("generation_mode", "Unknown"))
        st.markdown("**Prompt**")
        st.write(st.session_state.get("generation_prompt", ""))
        st.markdown("**Resolution**")
        st.write(f"{image.size[0]} × {image.size[1]}")
        if details.get("seed") is not None:
            st.markdown("**Seed**")
            st.write(str(details["seed"]))
        if details.get("steps") is not None:
            st.markdown("**Inference Steps**")
            st.write(str(details["steps"]))
        if details.get("guidance_scale") is not None:
            st.markdown("**Guidance**")
            st.write(str(details["guidance_scale"]))
        st.markdown("**Engine**")
        st.write(details.get("device", "Unknown"))
        st.markdown("**Generation Time**")
        st.write(f"{elapsed:.1f} seconds")
        st.download_button(
            "⬇️ Download PNG",
            data=image_to_png_bytes(image),
            file_name="text_to_image_result.png",
            mime="image/png",
            width="stretch",
        )


# ============================================================
# ATTENTION EXPLORER
# ============================================================


def render_attention_explorer():
    st.markdown('<div class="app-title">Attention Explorer</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="app-subtitle">Explore the attention experiment and saved comparison artifacts.</div>',
        unsafe_allow_html=True,
    )
    st.divider()

    baseline_path = COMPARISON_DIR / "baseline_generator_losses.npy"
    attention_path = COMPARISON_DIR / "attention_generator_losses.npy"

    if baseline_path.is_file() and attention_path.is_file():
        try:
            baseline = np.load(baseline_path)
            attention = np.load(attention_path)
            length = min(len(baseline), len(attention))
            chart_df = pd.DataFrame(
                {
                    "Baseline Generator": baseline[:length],
                    "Attention Generator": attention[:length],
                }
            )
            st.markdown("### Generator Loss Comparison")
            st.line_chart(chart_df, width="stretch")
        except Exception:  # noqa: BLE001
            st.warning("The saved loss files could not be displayed.")
    else:
        st.info("Attention comparison files are not available in this deployment.")

    st.divider()
    st.markdown("### Experiment Artifacts")
    for filename in [
        "baseline_generator_losses.npy",
        "attention_generator_losses.npy",
        "baseline_discriminator_losses.npy",
        "attention_discriminator_losses.npy",
        "baseline_gan_samples.pt",
        "attention_gan_samples.pt",
        "attention_weights.pt",
    ]:
        st.write(("✅ " if (COMPARISON_DIR / filename).is_file() else "⚠️ ") + filename)


# ============================================================
# PROJECT INFORMATION
# ============================================================


def render_project_information():
    st.markdown('<div class="app-title">Project Information</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="app-subtitle">The internship work behind the application.</div>',
        unsafe_allow_html=True,
    )
    st.divider()

    st.markdown(
        """
### Internship Pipeline

**01 · Pretrained Model + LoRA**
Stable Diffusion adaptation using Low-Rank Adaptation.

**02 · Conditional GAN**
Text-conditioned image-generation experiment.

**03 · Text Processing + BERT**
Caption preprocessing and transformer embeddings.

**04 · Dataset Analysis**
Image-caption dataset analysis.

**05 · Attention Mechanism**
Attention-based GAN experiment.

**06 · Integrated Pipeline**
Text → preprocessing → BERT → Conditional GAN → image.
"""
    )
    st.divider()
    st.markdown("### Public Deployment Note")
    st.write(
        "The public version generates images through hosted APIs so it runs on "
        "free cloud hosting. The LoRA fine-tuned pipeline and the BERT + "
        "Conditional GAN research pipeline need local model weights and a GPU, "
        "so they run in the local version of the project."
    )


# ============================================================
# MAIN
# ============================================================


def main():
    initialize_session()
    render_sidebar()

    page = st.session_state["current_page"]
    if page == "converter":
        render_converter()
    elif page == "attention":
        render_attention_explorer()
    elif page == "information":
        render_project_information()

    st.divider()
    st.caption("Internship Project • Text-to-Image Generation Studio")


if __name__ == "__main__":
    main()
