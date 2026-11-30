import base64
import io
import json
import hashlib
import csv
import sqlite3
import shutil
import tempfile
import uuid
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
import torch
from PIL import Image, ImageDraw, ImageFont
from matplotlib.patches import Patch

from src import database as review_database
from src.config import (
    ANOMALY_THRESHOLD_PATH as THRESHOLD_PATH,
    AUTOENCODER_CHECKPOINT_PATH,
    AUTOENCODER_EVALUATION_PATH,
    BATCH_CHUNK_SIZE,
    DATASET_CONFIG_PATH,
    DATASET_ROOT,
    DEFAULT_EVALUATION_OUTPUT_DIR,
    DEFAULT_YOLO_CONFIDENCE,
    LOW_CONFIDENCE_CUTOFF,
    MAX_BATCH_EXPORT_BYTES,
    MAX_BATCH_IMAGES,
    MAX_BATCH_IMAGE_BYTES as MAX_IMAGE_BYTES,
    MAX_BATCH_UPLOAD_BYTES,
    MAX_BATCH_EXPANDED_BYTES as MAX_BATCH_BYTES,
    MAX_IMAGE_PIXELS,
    MAX_SELECTED_EXPORT_IMAGES as MAX_SELECTED_EXPORT,
    ROOT_DIR as ROOT,
    SUPPORTED_IMAGE_SUFFIXES,
    TRAIN_IMAGE_DIR,
    VAL_IMAGE_DIR,
    YOLO_CHECKPOINT_PATH,
    YOLO_EVALUATION_PATH,
    YOLO_IMAGE_SIZE,
    YOLO_NMS_IOU,
)
from src.inference import (
    exceeds_threshold,
    load_autoencoder_model,
    load_threshold as read_threshold,
    load_uploaded_image,
    load_yolo_model,
    preprocess_autoencoder_image,
    reconstruct,
)
from src.batch_processing import (
    inspection_priority_signals,
    process_all_pending,
    review_category,
    stage_uploads,
)
from ui.components import (
    callout,
    metric_card,
    render_chart_card,
    render_empty_state,
    render_footer,
    render_status_badges,
    section_header,
)
from ui.theme import (
    BRAND_COLORS,
    ERROR_CMAP,
    apply_matplotlib_theme,
    class_color,
    theme_css,
)


CLASS_NAMES = {
    0: "crab_pot",
    1: "submarine_pipeline",
    2: "shipwreck",
    3: "ghost_net",
    4: "mine_cylinder",
}
PAGES = (
    "Dashboard",
    "Batch Analysis",
    "Inspection Queue",
    "Inspection History",
    "Detection Analytics",
    "Model Evaluation",
    "Settings / Project Information",
)
PRESENTATION_PAGES = (
    "Dashboard",
    "Batch Analysis",
    "Inspection Queue",
    "Inspection History",
    "Model Evaluation",
)
SUPPORTED_IMAGE_TYPES = tuple(sorted(suffix.lstrip(".") for suffix in SUPPORTED_IMAGE_SUFFIXES))
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
REVIEW_PROJECT_NAME = "MarineScanAI Review Records"
REVIEW_DECISIONS = ("Unreviewed", "Confirmed", "Rejected", "Uncertain")


def ensure_review_project_id() -> str:
    review_database.init_db()
    projects = review_database.list_projects()
    existing = next((project for project in projects if project["name"] == REVIEW_PROJECT_NAME), None)
    if existing:
        return existing["id"]
    try:
        return review_database.create_project(
            REVIEW_PROJECT_NAME,
            "Persistent scan results and human review decisions from MarineScanAI.",
        )["id"]
    except ValueError:
        projects = review_database.list_projects()
        existing = next((project for project in projects if project["name"] == REVIEW_PROJECT_NAME), None)
        if existing:
            return existing["id"]
        raise


def save_scan_record(
    record: dict,
    *,
    project_id: str,
    confidence: float,
    threshold: float | None,
    model_hashes: dict,
) -> dict:
    history_dir = ROOT / "results" / "inspection_history" / record["sha256"]
    history_dir.mkdir(parents=True, exist_ok=True)

    def persist_artifact(source_path: str | None, filename: str) -> str | None:
        if not source_path or not Path(source_path).is_file():
            return None
        destination = history_dir / filename
        if Path(source_path).resolve() != destination.resolve():
            shutil.copyfile(source_path, destination)
        return str(destination)

    original_path = persist_artifact(
        record.get("original_path") or record.get("path"),
        "original.png" if record.get("original_path") else Path(record.get("filename", "image")).name,
    )
    if original_path is None and record.get("image_bytes"):
        original_path = str(history_dir / "original.png")
        Path(original_path).write_bytes(record["image_bytes"])

    annotated_path = persist_artifact(record.get("annotated_path"), "annotated_detection.png")
    reconstruction_path = persist_artifact(record.get("reconstruction_path"), "reconstruction.png")
    heatmap_path = persist_artifact(record.get("heatmap_path"), "reconstruction_error_heatmap.png")
    error_map_path = persist_artifact(record.get("error_path"), "reconstruction_error.npy")
    return review_database.upsert_scan(
        project_id=project_id,
        filename=record["filename"],
        sha256=record["sha256"],
        size_bytes=int(record.get("size_bytes", 0)),
        yolo_conf=confidence,
        mse_threshold=threshold,
        detection_count=int(record.get("detection_count") or 0),
        detections=record.get("detections") or [],
        mse=record.get("mse"),
        review_category=record.get("category", "Processing Failed"),
        model_hashes=model_hashes,
        annotated_path=annotated_path,
        heatmap_path=heatmap_path,
        original_path=original_path,
        reconstruction_path=reconstruction_path,
        error_map_path=error_map_path,
    )


def read_class_names_from_dataset_config() -> dict[int, str]:
    config_path = DATASET_CONFIG_PATH
    if not config_path.is_file():
        return CLASS_NAMES
    try:
        lines = config_path.read_text(encoding="utf-8").splitlines()
        names: dict[int, str] = {}
        in_names = False
        for line in lines:
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            if stripped.startswith("names:"):
                in_names = True
                continue
            if in_names:
                if stripped.startswith(("train:", "val:", "test:")):
                    break
                if ":" in stripped:
                    key, value = stripped.split(":", 1)
                    if key.strip().isdigit():
                        names[int(key.strip())] = value.strip().strip("'\"")
        return names or CLASS_NAMES
    except OSError:
        return CLASS_NAMES


CLASS_NAMES = read_class_names_from_dataset_config()

st.set_page_config(
    page_title="MarineScanAI | Underwater Intelligence",
    page_icon="🌊",
    layout="wide",
    initial_sidebar_state="expanded",
)
st.session_state.setdefault("presentation_mode", False)
presentation_mode = bool(st.session_state["presentation_mode"])
dark_mode = st.context.theme.type == "dark"
apply_matplotlib_theme(dark_mode)

st.markdown(
    """
    <style>
    :root {
        --marine-deep: #2D2924;
        --marine-green: #28736F;
        --marine-laurel: #C9DEE2;
        --marine-cream: #F0F7F8;
        --marine-gold: #F3A51A;
    }
    html, body, [class*="css"], [data-testid="stAppViewContainer"] {
        font-family: Inter, "Segoe UI", Arial, sans-serif;
        color: var(--marine-deep);
    }
    [data-testid="stAppViewContainer"], [data-testid="stMain"] {
        background: var(--marine-cream);
    }
    [data-testid="stHeader"] {
        background: var(--marine-cream);
    }
    [data-testid="stMainBlockContainer"] {
        max-width: 1440px;
        padding-top: 2rem;
        padding-bottom: 3rem;
    }
    [data-testid="stSidebar"] {
        background: var(--marine-deep);
        border-right: 1px solid var(--marine-green);
    }
    [data-testid="stSidebar"] * {
        color: var(--marine-cream);
    }
    [data-testid="stSidebar"] [data-testid="stCaptionContainer"] {
        color: var(--marine-laurel);
    }
    .st-key-nav-batch-group {
        background: #0D3B53;
        border: 1px solid #36525D;
        border-radius: 0.6rem;
        padding: 0.35rem 0.55rem;
        margin: 0.5rem 0;
    }
    .st-key-nav-image-group {
        background: #11445A;
        border: 1px solid #36525D;
        border-radius: 0.6rem;
        padding: 0.35rem 0.55rem;
        margin: 0.5rem 0;
    }
    .st-key-nav-analytics-group {
        background: #16485D;
        border: 1px solid #36525D;
        border-radius: 0.6rem;
        padding: 0.35rem 0.55rem;
        margin: 0.5rem 0;
    }
    code {
        background: var(--marine-laurel);
        color: var(--marine-deep);
        border-radius: 0.25rem;
    }
    [data-testid="stSidebar"] code {
        background: var(--marine-green);
        color: var(--marine-cream);
    }
    h1, h2, h3, h4 {
        color: var(--marine-deep) !important;
        letter-spacing: -0.02em;
    }
    h1 {
        font-size: clamp(1.75rem, 3vw, 2rem) !important;
        font-weight: 700 !important;
    }
    h2 {
        font-size: clamp(1.25rem, 2.2vw, 1.5rem) !important;
        font-weight: 650 !important;
    }
    h3 {
        font-size: 1.05rem !important;
        font-weight: 650 !important;
    }
    p, label, [data-testid="stMarkdownContainer"] {
        color: var(--marine-deep);
    }
    [data-testid="stCaptionContainer"], small {
        color: var(--marine-green);
    }
    [data-testid="stMetric"] {
        background: #FFFFFF;
        border: 1px solid var(--marine-laurel);
        border-top: 3px solid var(--marine-green);
        border-radius: 0.55rem;
        padding: 1rem 1.1rem;
        min-height: 7rem;
    }
    [data-testid="stMetricLabel"] {
        color: var(--marine-green);
        font-size: 0.8rem;
    }
    [data-testid="stMetricValue"] {
        color: var(--marine-deep);
        font-weight: 700;
    }
    [data-testid="stFileUploaderDropzone"] {
        background: #FFFFFF;
        border: 1px dashed var(--marine-green);
        border-radius: 0.55rem;
    }
    [data-testid="stFileUploaderDropzone"] button {
        background: var(--marine-green);
        color: var(--marine-cream);
        border: 1px solid var(--marine-green);
    }
    [data-testid="stBaseButton-primary"], [data-testid="stDownloadButton"] button,
    [data-testid="stFileUploaderDropzone"] button {
        background: var(--marine-deep);
        color: var(--marine-cream);
        border: 1px solid var(--marine-deep);
        border-radius: 0.4rem;
        font-weight: 600;
    }
    [data-testid="stBaseButton-primary"] *,
    [data-testid="stDownloadButton"] button *,
    [data-testid="stFileUploaderDropzone"] button * {
        color: var(--marine-cream) !important;
    }
    [data-testid="stBaseButton-secondary"] {
        background: var(--marine-green);
        color: var(--marine-cream);
        border: 1px solid var(--marine-green);
        border-radius: 0.4rem;
    }
    [data-testid="stBaseButton-primary"]:hover,
    [data-testid="stBaseButton-secondary"]:hover,
    [data-testid="stDownloadButton"] button:hover {
        background: var(--marine-green);
        color: var(--marine-cream);
        border-color: var(--marine-green);
    }
    button:focus-visible, input:focus-visible, textarea:focus-visible {
        outline: 2px solid var(--marine-gold) !important;
        outline-offset: 2px;
    }
    [data-testid="stImage"] img {
        border: 1px solid var(--marine-laurel);
        border-radius: 0.45rem;
    }
    [data-testid="stDataFrame"], [data-testid="stTable"] {
        border: 1px solid var(--marine-laurel);
        border-radius: 0.45rem;
        overflow: hidden;
    }
    [data-testid="stExpander"] {
        background: #FFFFFF;
        border: 1px solid var(--marine-laurel);
        border-radius: 0.45rem;
    }
    [data-testid="stAlert"] {
        background: #FFFFFF;
        border: 1px solid var(--marine-laurel);
    }
    [data-testid="stProgressBar"] > div > div {
        background: var(--marine-green);
    }
    hr {
        border-color: var(--marine-laurel);
    }
    @media (max-width: 760px) {
        [data-testid="stMainBlockContainer"] {
            padding: 1rem 0.8rem 2rem;
        }
        [data-testid="stMetric"] {
            min-height: 6rem;
            padding: 0.8rem;
        }
    }
    @media (prefers-reduced-motion: reduce) {
        *, *::before, *::after {
            transition-duration: 0.01ms !important;
        }
    }
    </style>
    """,
    unsafe_allow_html=True,
)
st.html(theme_css(dark_mode=dark_mode, presentation_mode=presentation_mode))
watermark_data = base64.b64encode((ROOT / "assets" / "marinescanai_watermark.webp").read_bytes()).decode("ascii")
watermark_overlay = "rgba(16, 31, 40, 0.94)" if dark_mode else "rgba(240, 247, 248, 0.88)"
st.html(
    f"""
    <style>
    html:root body main {{
        background-image:
            linear-gradient({watermark_overlay}, {watermark_overlay}),
            url("data:image/webp;base64,{watermark_data}");
        background-size: 100% 100%, 72vw auto;
        background-repeat: no-repeat, no-repeat;
        background-position: center, right center;
        background-attachment: scroll, fixed;
    }}
    </style>
    """
)


@st.cache_resource
def load_yolo():
    if not YOLO_CHECKPOINT_PATH.is_file():
        raise FileNotFoundError(f"Primary YOLO checkpoint not found: {YOLO_CHECKPOINT_PATH}")
    return load_yolo_model(YOLO_CHECKPOINT_PATH)


@st.cache_resource
def load_autoencoder_on(device_name: str):
    if not AUTOENCODER_CHECKPOINT_PATH.is_file():
        raise FileNotFoundError(f"Autoencoder checkpoint not found: {AUTOENCODER_CHECKPOINT_PATH}")
    return load_autoencoder_model(AUTOENCODER_CHECKPOINT_PATH, torch.device(device_name))


def load_autoencoder():
    return load_autoencoder_on(str(DEVICE))


@st.cache_data
def load_threshold():
    if not THRESHOLD_PATH.is_file():
        raise FileNotFoundError(f"Threshold JSON not found: {THRESHOLD_PATH}")
    return read_threshold(THRESHOLD_PATH)


@st.cache_data
def load_evaluation(path_string: str) -> dict:
    path = Path(path_string)
    if not path.is_file():
        raise FileNotFoundError(f"Evaluation results not found: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def page_heading(title: str, subtitle: str) -> None:
    with st.container(key="marine-page-heading"):
        title_column, status_column = st.columns([5, 1.4], vertical_alignment="center")
        with title_column:
            st.markdown(
                "<div class='marine-page-eyebrow'>MarineScanAI · Sonar intelligence</div>",
                unsafe_allow_html=True,
            )
            st.title(title)
            st.caption(subtitle)
        with status_column:
            st.markdown(
                "<div class='marine-live-pill'><span class='marine-live-dot'></span>"
                "MarineScanAI · Active</div>",
                unsafe_allow_html=True,
            )


def ai_explanation_and_action(
    *,
    detections: list[dict] | None = None,
    mse: float | None = None,
    threshold: float | None = None,
    review_reasons: list[str] | None = None,
    review_category: str | None = None,
    detection_count: int | None = None,
    scores: list[float] | None = None,
) -> None:
    """Render an AI-generated explanation of why an image was flagged and what the reviewer should do."""

    # ── Build explanation ──────────────────────────────────────────────────
    reasons: list[str] = []
    actions: list[str] = []
    severity = "info"  # info | warning | error

    det_list = detections or []
    n_det = detection_count if detection_count is not None else len(det_list)
    mse_exceeded = (mse is not None and threshold is not None and mse > threshold)

    # --- Why flagged? ---
    if n_det == 0:
        reasons.append("**No objects were detected** by the YOLO model in this image.")
        actions.append("Visually scan the image for subtle or partially visible objects that the model may have missed (e.g. partially buried pipelines, small debris).")
        actions.append("If the image is clearly empty seafloor, select **Rejected** — no anomaly present.")
    else:
        class_counts: dict[str, int] = {}
        low_conf_det: list[dict] = []
        for det in det_list:
            name = det.get("class_name", "unknown").replace("_", " ")
            class_counts[name] = class_counts.get(name, 0) + 1
            conf = det.get("confidence", 1.0)
            if conf < LOW_CONFIDENCE_CUTOFF:
                low_conf_det.append(det)

        # Summarise what was found
        summary_parts = [f"**{v}× {k}**" for k, v in class_counts.items()]
        reasons.append(f"The YOLO model detected {', '.join(summary_parts)} in this image.")

        # Highlight dangerous classes
        dangerous = [k for k in class_counts if any(w in k for w in ("mine", "shipwreck", "ghost"))]
        if dangerous:
            severity = "warning"
            reasons.append(f"⚠️ Potentially hazardous objects detected: **{', '.join(dangerous)}**.")
            actions.append(f"Prioritise inspection of the detected **{', '.join(dangerous)}** — these require immediate expert verification.")

        if low_conf_det:
            lc_names = [d.get("class_name", "?").replace("_", " ") for d in low_conf_det]
            reasons.append(
                f"**{len(low_conf_det)} detection(s) have confidence below {LOW_CONFIDENCE_CUTOFF:.0%}** "
                f"({', '.join(lc_names)}), which triggers a human-review flag."
            )
            actions.append("Inspect low-confidence detections carefully — the model is uncertain. Compare bounding boxes against the original image.")

        # Confident high-performing classes
        high_conf = [k for k in class_counts if k not in [d.get("class_name", "").replace("_", " ") for d in low_conf_det]]
        if high_conf and not dangerous:
            actions.append(f"Verify that the bounding boxes correctly surround the detected **{', '.join(high_conf)}** in the annotated image.")

    # --- Autoencoder MSE ---
    if mse_exceeded and mse is not None and threshold is not None:
        severity = "warning"
        pct_above = (
            ((mse - threshold) / threshold * 100)
            if threshold > 0
            else None
        )
        threshold_message = (
            f" by **{pct_above:.1f}%**"
            if pct_above is not None
            else ""
        )
        reasons.append(
            f"The autoencoder **reconstruction error (MSE = {mse:.6f})** exceeds the provisional "
            f"review threshold of {threshold:.6f}{threshold_message}. "
            "This means the model struggled to reconstruct the image — a signal of unusual content."
        )
        actions.append("Compare the original image with the **reconstruction and error heatmap**. Bright regions in the heatmap indicate the areas the model found most unusual.")
        actions.append("High reconstruction error combined with object detections strengthens the case for **Confirmed**.")
    elif mse is not None and threshold is not None and not mse_exceeded:
        reasons.append(
            f"The autoencoder reconstruction error (MSE = {mse:.6f}) is **within the normal threshold** "
            f"({threshold:.6f}), suggesting the image texture is typical of training data."
        )

    # --- Review reasons from the app engine ---
    if review_reasons:
        for r in review_reasons:
            if r not in [line for line in reasons]:
                reasons.append(f"ℹ️ {r}")

    # --- Default actions ---
    if not actions:
        actions.append("Review the original and annotated images side by side.")
        actions.append("If no genuine object is present, select **Rejected**. If confirmed, select **Confirmed**.")

    # Always add this
    actions.append("Add a brief note in **Reviewer notes** describing what you observed before saving.")

    # ── Render ─────────────────────────────────────────────────────────────
    with st.expander("🤖 AI Explanation — Why was this image flagged?", expanded=True):
        st.markdown("**What the AI detected:**")
        for r in reasons:
            st.markdown(f"- {r}")

        st.markdown("---")
        st.markdown("**🎯 AI Recommended Action — What you should do:**")
        for i, action in enumerate(actions, 1):
            st.markdown(f"{i}. {action}")

        st.caption(
            "This explanation is generated from model outputs only. "
            "It is a decision-support aid — not a safety determination or ground-truth classification."
        )


def load_model_results() -> tuple[dict, dict]:
    return load_evaluation(str(YOLO_EVALUATION_PATH)), load_evaluation(str(AUTOENCODER_EVALUATION_PATH))


def checkpoint_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as checkpoint:
        for chunk in iter(lambda: checkpoint.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_staged_image(path: Path) -> Image.Image:
    if path.suffix.lower() not in SUPPORTED_IMAGE_SUFFIXES:
        raise ValueError(f"Unsupported image extension: {path.suffix or '(none)'}")
    if path.stat().st_size > MAX_IMAGE_BYTES:
        raise ValueError(f"Image exceeds the {MAX_IMAGE_BYTES // (1024 * 1024)} MiB per-image limit.")
    try:
        with Image.open(path) as source:
            if source.width * source.height > MAX_IMAGE_PIXELS:
                raise ValueError(f"Image exceeds the {MAX_IMAGE_PIXELS:,}-pixel safety limit.")
            source.verify()
        with path.open("rb") as staged_image:
            return load_uploaded_image(staged_image, path.name)
    except (OSError, Image.DecompressionBombError) as exc:
        raise ValueError(f"Staged image is unreadable: {path.name}") from exc


def remove_batch_workspace(workspace: str | None) -> None:
    if not workspace:
        return
    workspace_path = Path(workspace).resolve()
    temp_root = Path(tempfile.gettempdir()).resolve()
    if (
        workspace_path.parent == temp_root
        and workspace_path.name.startswith("marinescanai_batch_")
        and workspace_path.exists()
    ):
        shutil.rmtree(workspace_path, ignore_errors=False)


def get_session_batches() -> dict[str, dict]:
    batches = st.session_state.setdefault("inspection_batches", {})
    previous_batch = st.session_state.get("inspection_batch")
    if previous_batch:
        batches.setdefault(previous_batch["batch_id"], previous_batch)
    if batches and st.session_state.get("active_batch_id") not in batches:
        st.session_state["active_batch_id"] = next(reversed(batches))
    return batches


def set_active_batch_from_selector(selector_key: str) -> None:
    batch_id = st.session_state.get(selector_key)
    batch = get_session_batches().get(batch_id)
    if batch is not None:
        st.session_state["active_batch_id"] = batch_id
        st.session_state["inspection_batch"] = batch


def render_batch_selector(label: str, key: str) -> dict | None:
    batches = get_session_batches()
    if not batches:
        return None

    active_batch_id = st.session_state["active_batch_id"]
    if st.session_state.get(key) != active_batch_id:
        st.session_state[key] = active_batch_id

    def batch_label(batch_id: str) -> str:
        batch = batches[batch_id]
        created_at = batch["created_at"][:19].replace("T", " ")
        return f"{batch_id[:8]} · {len(batch['records'])} images · {created_at}"

    selected_batch_id = st.selectbox(
        label,
        options=list(batches),
        format_func=batch_label,
        key=key,
        on_change=set_active_batch_from_selector,
        args=(key,),
    )
    batch = batches[selected_batch_id]
    st.session_state["active_batch_id"] = selected_batch_id
    st.session_state["inspection_batch"] = batch
    return batch


def create_batch(uploads: list[tuple[str, bytes]], confidence: float, threshold: float) -> None:
    workspace = Path(tempfile.mkdtemp(prefix="marinescanai_batch_"))
    try:
        staged = stage_uploads(uploads, workspace)
        records = []
        for item in staged["items"]:
            records.append(
                {
                    **item,
                    "item_id": uuid.uuid4().hex,
                    "processing_status": "Pending",
                    "category": "Pending",
                    "review_status": "Unreviewed",
                    "review_notes": "",
                    "detection_count": None,
                    "detections": [],
                    "confidence_scores": [],
                    "mse": None,
                    "reasons": [],
                    "yolo_error": None,
                    "autoencoder_error": None,
                    "output_error": None,
                    "persistence_error": None,
                }
            )
        batch_id = uuid.uuid4().hex
        batch = {
            "batch_id": batch_id,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "workspace": str(workspace),
            "records": records,
            "errors": staged["errors"],
            "duplicates": staged["duplicates"],
            "expanded_bytes": staged["expanded_bytes"],
            "uploaded_bytes": staged["uploaded_bytes"],
            "confidence": confidence,
            "threshold": threshold,
            "checkpoint_hashes": {
                "yolo_sha256": checkpoint_sha256(YOLO_CHECKPOINT_PATH),
                "autoencoder_sha256": checkpoint_sha256(AUTOENCODER_CHECKPOINT_PATH),
            },
            "state": "Ready",
            "persistence_errors": [],
        }
    except Exception:
        remove_batch_workspace(str(workspace))
        raise

    batches = get_session_batches()
    batches[batch_id] = batch
    st.session_state["active_batch_id"] = batch_id
    st.session_state["inspection_batch"] = batch


def _write_batch_outputs(
    record: dict,
    detection_result: dict | None,
    auto_result: dict | None,
    workspace: Path,
) -> None:
    item_id = record["item_id"]
    if detection_result is not None:
        annotated_path = workspace / f"{item_id}_annotated.png"
        Image.fromarray(detection_result["annotated"]).save(annotated_path, format="PNG")
        record["annotated_path"] = str(annotated_path)
        record["detections"] = detection_result["detections"]
        record["confidence_scores"] = detection_result["scores"]
        record["detection_count"] = len(detection_result["detections"])
    if auto_result is not None:
        reconstruction = np.clip(auto_result["reconstruction"], 0.0, 1.0)
        reconstruction_path = workspace / f"{item_id}_reconstruction.png"
        Image.fromarray((reconstruction * 255).astype(np.uint8)).save(reconstruction_path, format="PNG")
        error_path = workspace / f"{item_id}_error.npy"
        np.save(error_path, auto_result["error_map"])
        heatmap_path = workspace / f"{item_id}_heatmap.png"
        figure, axis = plt.subplots(figsize=(6, 4), layout="constrained")
        heatmap = axis.imshow(
            auto_result["error_map"],
            cmap=ERROR_CMAP,
            vmin=0,
            vmax=max(float(auto_result["error_map"].max()), 1e-6),
        )
        axis.set_axis_off()
        figure.colorbar(heatmap, ax=axis, label="Absolute pixel error")
        figure.savefig(heatmap_path, dpi=120)
        plt.close(figure)
        record["reconstruction_path"] = str(reconstruction_path)
        record["error_path"] = str(error_path)
        record["heatmap_path"] = str(heatmap_path)
        record["mse"] = float(auto_result["mse"])


def process_batch_chunk(batch: dict, confidence: float, limit: int = BATCH_CHUNK_SIZE) -> None:
    pending = [record for record in batch["records"] if record["processing_status"] == "Pending"]
    for record in pending[:limit]:
        detection_result = None
        auto_result = None
        try:
            image = load_staged_image(Path(record["path"]))
        except Exception as exc:
            record["yolo_error"] = f"Image load failed: {exc}"
            record["autoencoder_error"] = f"Image load failed: {exc}"
        else:
            try:
                detection_result = run_yolo_detection(image, yolo_model, confidence, DEVICE)
            except Exception as exc:
                record["yolo_error"] = str(exc)
            try:
                auto_result = run_autoencoder_analysis(image, autoencoder, DEVICE)
            except Exception as exc:
                record["autoencoder_error"] = str(exc)
        if detection_result is not None or auto_result is not None:
            try:
                _write_batch_outputs(
                    record,
                    detection_result,
                    auto_result,
                    Path(batch["workspace"]),
                )
            except Exception as exc:
                record["output_error"] = str(exc)
        category, reasons = review_category(
            record["detection_count"] or 0,
            record["mse"],
            batch["threshold"],
            record["confidence_scores"],
            yolo_error=record["yolo_error"],
            autoencoder_error=record["autoencoder_error"],
            low_confidence_cutoff=LOW_CONFIDENCE_CUTOFF,
        )
        if record["output_error"]:
            category = "Processing Failed"
            reasons.append(f"Could not save one or more result outputs: {record['output_error']}")
        record["category"] = category
        record["reasons"] = reasons
        record["processing_status"] = "Failed" if category == "Processing Failed" else "Processed"
        try:
            if "review_project_id" not in batch:
                batch["review_project_id"] = ensure_review_project_id()
            saved_scan = save_scan_record(
                record,
                project_id=batch["review_project_id"],
                confidence=confidence,
                threshold=batch["threshold"],
                model_hashes=batch["checkpoint_hashes"],
            )
        except (OSError, sqlite3.Error, TypeError, ValueError) as exc:
            record["persistence_error"] = str(exc)
            record["category"] = "Processing Failed"
            record["reasons"].append(f"Could not save the scan record to SQLite: {exc}")
            record["processing_status"] = "Failed"
            batch.setdefault("persistence_errors", []).append(
                f"Could not save {record['filename']} to the review database: {exc}"
            )
        else:
            record["scan_id"] = saved_scan["id"]
            record["review_status"] = saved_scan["review_status"]
            record["review_notes"] = saved_scan["reviewer_notes"]

    remaining = any(record["processing_status"] == "Pending" for record in batch["records"])
    if not remaining:
        batch["state"] = "Completed"
    elif batch["state"] != "Cancelled":
        batch["state"] = "In progress"


def batch_csv_bytes(records: list[dict]) -> bytes:
    output = io.StringIO(newline="")
    columns = (
        "filename",
        "sha256",
        "scan_id",
        "processing_status",
        "category",
        "detection_count",
        "confidence_scores",
        "reconstruction_mse",
        "provisional_threshold",
        "review_status",
        "review_notes",
        "reasons",
        "yolo_error",
        "autoencoder_error",
        "output_error",
        "persistence_error",
    )
    writer = csv.DictWriter(output, fieldnames=columns)
    writer.writeheader()
    batch = st.session_state["inspection_batch"]
    for record in records:
        writer.writerow(
            {
                "filename": record["filename"],
                "sha256": record["sha256"],
                "scan_id": record.get("scan_id"),
                "processing_status": record["processing_status"],
                "category": record["category"],
                "detection_count": record["detection_count"],
                "confidence_scores": json.dumps(record["confidence_scores"]),
                "reconstruction_mse": record["mse"],
                "provisional_threshold": batch["threshold"],
                "review_status": record["review_status"],
                "review_notes": record["review_notes"],
                "reasons": json.dumps(record["reasons"]),
                "yolo_error": record["yolo_error"],
                "autoencoder_error": record["autoencoder_error"],
                "output_error": record["output_error"],
                "persistence_error": record.get("persistence_error"),
            }
        )
    return output.getvalue().encode("utf-8-sig")


def batch_summary_json(batch: dict) -> bytes:
    records = []
    for record in batch["records"]:
        records.append(
            {
                key: record.get(key)
                for key in (
                    "filename",
                    "sha256",
                    "scan_id",
                    "size_bytes",
                    "processing_status",
                    "category",
                    "detection_count",
                    "confidence_scores",
                    "mse",
                    "review_status",
                    "review_notes",
                    "reasons",
                    "yolo_error",
                    "autoencoder_error",
                    "output_error",
                    "persistence_error",
                )
            }
        )
    payload = {
        "batch_id": batch["batch_id"],
        "created_at": batch["created_at"],
        "state": batch["state"],
        "confidence_threshold": batch["confidence"],
        "provisional_mse_threshold": batch["threshold"],
        "checkpoint_hashes": batch["checkpoint_hashes"],
        "image_count": len(records),
        "processed_count": sum(
            record["processing_status"] in {"Processed", "Failed"} for record in batch["records"]
        ),
        "records": records,
        "staging_warnings": batch["errors"],
        "duplicates_skipped": batch["duplicates"],
        "notice": (
            "YOLO detections and autoencoder reconstruction MSE are independent model outputs. "
            "Review categories are transparent workflow rules, not a combined probability or safety decision."
        ),
    }
    return json.dumps(payload, indent=2, ensure_ascii=False).encode("utf-8")


def selected_results_zip(records: list[dict]) -> bytes:
    with tempfile.TemporaryFile(mode="w+b") as output:
        with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            for record in records:
                folder = record["item_id"]
                original_name = Path(record["filename"].replace("\\", "/").split(" :: ")[-1]).name
                for label, key in (
                    (f"original_{original_name}", "path"),
                    ("annotated_detection.png", "annotated_path"),
                    ("reconstruction.png", "reconstruction_path"),
                    ("reconstruction_error_heatmap.png", "heatmap_path"),
                ):
                    file_path = record.get(key)
                    if file_path and Path(file_path).is_file():
                        archive.write(file_path, arcname=f"{folder}/{label}")
                error_path = record.get("error_path")
                if error_path and Path(error_path).is_file():
                    archive.write(error_path, arcname=f"{folder}/absolute_error.npy")
        output.seek(0, 2)
        if output.tell() > MAX_BATCH_EXPORT_BYTES:
            raise ValueError(
                f"ZIP export exceeds the {MAX_BATCH_EXPORT_BYTES // (1024 * 1024)} MiB download limit; "
                "select fewer or smaller images."
            )
        output.seek(0)
        return output.read()


def batch_progress(batch: dict) -> tuple[int, int, int]:
    records = batch["records"]
    done_count = sum(record["processing_status"] in {"Processed", "Failed"} for record in records)
    failed_count = sum(record["processing_status"] == "Failed" for record in records)
    return done_count, failed_count, len(records)


def render_batch_downloads(batch: dict) -> None:
    st.markdown("#### Export batch")
    download_columns = st.columns(2)
    with download_columns[0]:
        st.download_button(
            "Download results CSV",
            data=batch_csv_bytes(batch["records"]),
            file_name=f"marinescanai_{batch['batch_id'][:8]}_results.csv",
            mime="text/csv",
        )
    with download_columns[1]:
        st.download_button(
            "Download summary JSON",
            data=batch_summary_json(batch),
            file_name=f"marinescanai_{batch['batch_id'][:8]}_summary.json",
            mime="application/json",
        )
    processed_records = [
        record for record in batch["records"] if record["processing_status"] in {"Processed", "Failed"}
    ]
    if processed_records:
        selected_ids = st.multiselect(
            "Images to include in ZIP export",
            options=[record["item_id"] for record in processed_records],
            format_func=lambda item_id: next(
                record["filename"] for record in processed_records if record["item_id"] == item_id
            ),
            key=f"batch_export_selection_{batch['batch_id']}",
        )
        selected_records = [record for record in processed_records if record["item_id"] in selected_ids]
        if selected_records:
            if len(selected_records) > MAX_SELECTED_EXPORT:
                st.error(f"Select no more than {MAX_SELECTED_EXPORT} images per ZIP export.")
            else:
                try:
                    export_data = selected_results_zip(selected_records)
                except (OSError, ValueError, zipfile.BadZipFile) as exc:
                    st.error(f"Could not create ZIP export: {exc}")
                else:
                    st.download_button(
                        "Download selected images and model outputs",
                        data=export_data,
                        file_name=f"marinescanai_{batch['batch_id'][:8]}_images.zip",
                        mime="application/zip",
                    )
        else:
            st.caption(
                f"Select up to {MAX_SELECTED_EXPORT} processed images to enable the ZIP export "
                f"(maximum download size {MAX_BATCH_EXPORT_BYTES // (1024 * 1024)} MiB)."
            )


def batch_record_image(record: dict, key: str) -> np.ndarray | None:
    path = record.get(key)
    if not path or not Path(path).is_file():
        return None
    with Image.open(path) as image:
        return np.asarray(image).copy()


def navigate_to_detection() -> None:
    st.session_state["navigation_page"] = "Image Inspection"


def navigate_to_batch_analysis() -> None:
    st.session_state["navigation_page"] = "Batch Analysis"


def navigate_to_page(page: str) -> None:
    st.session_state["navigation_page"] = page


def run_yolo_detection(
    image: Image.Image,
    yolo_model,
    confidence: float,
    device: torch.device | str | None = None,
) -> dict:
    predict_options = {
        "source": image,
        "conf": confidence,
        "imgsz": YOLO_IMAGE_SIZE,
        "iou": YOLO_NMS_IOU,
        "verbose": False,
    }
    if device is not None:
        predict_options["device"] = str(device)
    predictions = yolo_model.predict(**predict_options)
    detection = predictions[0]
    rows = []
    scores = []
    detection_records = []
    boxes = detection.boxes
    if boxes is not None:
        for box in boxes:
            class_id = int(box.cls.item())
            score = float(box.conf.item())
            coordinates = [float(value) for value in box.xyxy[0].tolist()]
            if not np.isfinite(score) or not 0 <= score <= 1:
                raise ValueError("YOLO returned an invalid detection confidence.")
            if not np.isfinite(coordinates).all():
                raise ValueError("YOLO returned invalid bounding-box coordinates.")
            x1, y1, x2, y2 = coordinates
            scores.append(score)
            detection_records.append(
                {
                    "class_id": class_id,
                    "class_name": CLASS_NAMES.get(class_id, f"class_{class_id}"),
                    "confidence": score,
                    "xyxy": coordinates,
                }
            )
            rows.append(
                {
                    "Object": CLASS_NAMES.get(class_id, f"class_{class_id}"),
                    "Confidence (%)": round(score * 100, 2),
                    "X1": round(x1, 2),
                    "Y1": round(y1, 2),
                    "X2": round(x2, 2),
                    "Y2": round(y2, 2),
                }
            )
    annotated_image = image.convert("RGB").copy()
    draw = ImageDraw.Draw(annotated_image)
    font = ImageFont.load_default()
    line_width = max(2, round(min(annotated_image.size) / 320))
    for item in detection_records:
        x1, y1, x2, y2 = item["xyxy"]
        color = class_color(item["class_name"])
        label = f"{item['class_name'].replace('_', ' ')} {item['confidence']:.2f}"
        text_bounds = draw.textbbox((0, 0), label, font=font)
        text_width = text_bounds[2] - text_bounds[0]
        text_height = text_bounds[3] - text_bounds[1]
        label_top = max(0, y1 - text_height - 6)
        draw.rectangle((x1, y1, x2, y2), outline=color, width=line_width)
        draw.rectangle(
            (x1, label_top, x1 + text_width + 6, label_top + text_height + 4),
            fill=BRAND_COLORS["ink"],
        )
        draw.text((x1 + 3, label_top + 2), label, fill="#FFFFFF", font=font)
    return {
        "annotated": np.asarray(annotated_image).copy(),
        "rows": rows,
        "detections": detection_records,
        "scores": scores,
    }


def run_autoencoder_analysis(
    image: Image.Image,
    autoencoder,
    device: torch.device | str = DEVICE,
) -> dict:
    preprocessed = preprocess_autoencoder_image(image)
    with torch.inference_mode():
        reconstruction, mse, error_map_tensor = reconstruct(autoencoder, preprocessed, device)
    if not np.isfinite(mse) or mse < 0:
        raise ValueError("Autoencoder returned an invalid reconstruction MSE.")
    reconstruction_array = reconstruction[0, 0].cpu().numpy()
    return {
        "reconstruction": reconstruction_array,
        "error_map": error_map_tensor[0, 0].cpu().numpy(),
        "mse": mse,
    }


def run_analysis(
    image: Image.Image,
    yolo_model,
    autoencoder,
    confidence: float,
    threshold: float | None,
    device: torch.device | str | None = None,
) -> dict:
    detection = None
    reconstruction = None
    detection_error = None
    autoencoder_error = None
    try:
        detection = run_yolo_detection(image, yolo_model, confidence, device)
    except Exception as exc:
        detection_error = str(exc)
    try:
        reconstruction = run_autoencoder_analysis(
            image,
            autoencoder,
            DEVICE if device is None else device,
        )
    except Exception as exc:
        autoencoder_error = str(exc)

    detections = detection["detections"] if detection is not None else []
    scores = detection["scores"] if detection is not None else []
    detection_count = len(detections)
    mse = reconstruction["mse"] if reconstruction is not None else None
    category, reasons = review_category(
        detection_count,
        mse,
        threshold,
        scores,
        yolo_error=detection_error,
        autoencoder_error=autoencoder_error,
        low_confidence_cutoff=LOW_CONFIDENCE_CUTOFF,
    )
    return {
        "annotated": detection["annotated"] if detection is not None else None,
        "rows": detection["rows"] if detection is not None else [],
        "detections": detections,
        "scores": scores,
        "detection_count": detection_count,
        "reconstruction": reconstruction["reconstruction"] if reconstruction is not None else None,
        "error_map": reconstruction["error_map"] if reconstruction is not None else None,
        "mse": mse,
        "detection_error": detection_error,
        "autoencoder_error": autoencoder_error,
        "review_category": category,
        "review_reasons": reasons,
        "original": np.asarray(image.convert("RGB")),
        "confidence": confidence,
    }


def render_per_class_chart(yolo_results: dict) -> None:
    classes = [item for item in yolo_results["per_class"] if item["map50"] is not None]
    if not classes:
        render_empty_state(
            "Per-class measurements unavailable",
            "The saved evaluation does not contain valid per-class measurements.",
            icon="query_stats",
        )
        return
    figure, axis = plt.subplots(figsize=(8, 3.8), layout="constrained")
    names = [item["class_name"].replace("_", " ") for item in classes]
    map50 = [item["map50"] for item in classes]
    map50_95 = [item["map50_95"] for item in classes]
    positions = np.arange(len(names))
    bar_width = 0.36
    for index, item in enumerate(classes):
        color = class_color(item["class_name"])
        axis.bar(positions[index] - bar_width / 2, map50[index], width=bar_width, color=color)
        axis.bar(
            positions[index] + bar_width / 2,
            map50_95[index],
            width=bar_width,
            color=color,
            alpha=0.5,
            hatch="///",
        )
    axis.set_xticks(positions, names, rotation=15, ha="right")
    axis.set_ylim(0, 1)
    axis.set_ylabel("Average precision")
    axis.legend(
        handles=(
            Patch(facecolor=BRAND_COLORS["primary"], label="mAP@50"),
            Patch(facecolor=BRAND_COLORS["sepia"], alpha=0.5, hatch="///", label="mAP@50–95"),
        ),
        frameon=False,
    )
    csv_buffer = io.StringIO(newline="")
    fieldnames = ("class_name", "precision", "recall", "map50", "map50_95", "instances")
    writer = csv.DictWriter(csv_buffer, fieldnames=fieldnames)
    writer.writeheader()
    for item in classes:
        writer.writerow({field: item.get(field) for field in fieldnames})
    render_chart_card(
        "Measured per-class detection performance",
        figure,
        caption="Class colors are consistent across the interface; solid bars show mAP@50 and hatched bars show mAP@50–95.",
        csv_data=csv_buffer.getvalue(),
        filename="per_class_detection_performance",
    )
    plt.close(figure)


yolo_model = None
autoencoder = None
default_threshold = None
model_errors = []
for loader, model_name in (
    (load_yolo, "YOLOv8"),
    (load_autoencoder, "Autoencoder"),
    (load_threshold, "Anomaly threshold"),
):
    try:
        loaded = loader()
        if model_name == "YOLOv8":
            yolo_model = loaded
        elif model_name == "Autoencoder":
            autoencoder = loaded
        else:
            default_threshold = loaded
    except Exception as exc:  # pragma: no cover - visible runtime status
        model_errors.append(f"{model_name}: {exc}")
model_error = "; ".join(model_errors) or None

with st.sidebar:
    st.image(ROOT / "assets" / "marinescanai_logo.png", width=210)
    st.markdown("---")
    st.toggle(
        "Presentation mode",
        key="presentation_mode",
        help="Simplifies navigation and enlarges text for a live demonstration.",
    )
    presentation_mode = bool(st.session_state["presentation_mode"])
    visible_pages = PRESENTATION_PAGES if presentation_mode else PAGES
    st.session_state.setdefault("navigation_page", "Dashboard")
    if st.session_state.get("navigation_page", "Dashboard") not in visible_pages:
        st.session_state["navigation_page"] = "Dashboard"
    page_labels = {
        "Dashboard": "◉  Dashboard",
        "Batch Analysis": "▦  Batch Analysis",
        "Inspection Queue": "☷  Inspection Queue",
        "Inspection History": "◷  Inspection History",
        "Detection Analytics": "▤  Detection Analytics",
        "Model Evaluation": "▤  Model Evaluation",
        "Settings / Project Information": "ⓘ  Settings / Project Information",
    }

    def render_navigation_button(page: str) -> None:
        page_key = page.lower().replace(" / ", "_").replace(" ", "_")
        st.button(
            page_labels[page],
            key=f"nav_{page_key}",
            type="primary" if st.session_state["navigation_page"] == page else "secondary",
            width="stretch",
            on_click=navigate_to_page,
            args=(page,),
        )

    if "Dashboard" in visible_pages:
        render_navigation_button("Dashboard")
    navigation_groups = (
        ("nav-batch-group", "Batch review", ("Batch Analysis", "Inspection Queue")),
        ("nav-analytics-group", "Analytics and evaluation", ("Inspection History", "Detection Analytics", "Model Evaluation")),
    )
    for group_key, group_label, group_pages in navigation_groups:
        available_pages = [page for page in group_pages if page in visible_pages]
        if available_pages:
            with st.container(border=True, key=group_key):
                st.caption(group_label)
                for page in available_pages:
                    render_navigation_button(page)
    if "Settings / Project Information" in visible_pages:
        render_navigation_button("Settings / Project Information")

    selected_page = st.session_state["navigation_page"]

if selected_page == "Dashboard":
    render_status_badges(
        (
            ("Detector", yolo_model is not None),
            ("Autoencoder", autoencoder is not None),
            ("Dataset", DATASET_ROOT.is_dir() and TRAIN_IMAGE_DIR.is_dir() and VAL_IMAGE_DIR.is_dir()),
            ("Review threshold", default_threshold is not None),
        ),
    )


if model_error:
    st.error(f"Model loading failed: {model_error}")
    st.stop()

try:
    yolo_evaluation, autoencoder_evaluation = load_model_results()
except (OSError, ValueError, json.JSONDecodeError) as exc:
    yolo_evaluation, autoencoder_evaluation = None, None
    evaluation_error = str(exc)
else:
    evaluation_error = None


if selected_page == "Dashboard":
    page_heading(
        "Dashboard",
        "Independent model benchmarks and quick access to sonar review.",
    )
    if evaluation_error:
        st.error(f"Saved evaluation metrics could not be loaded: {evaluation_error}")
    elif yolo_evaluation and autoencoder_evaluation:
        detector_metrics = yolo_evaluation["aggregate"]
        auto_metrics = autoencoder_evaluation
        dashboard_metrics = (
            ("YOLO precision", f"{detector_metrics['precision']:.6f}", "Share of predicted objects that match labeled objects at the evaluation settings."),
            ("YOLO recall", f"{detector_metrics['recall']:.6f}", "Share of labeled objects found by the detector at the evaluation settings."),
            ("mAP@50", f"{detector_metrics['map50']:.6f}", "Mean average precision at a 0.50 box-overlap threshold."),
            ("mAP@50–95", f"{detector_metrics['map50_95']:.6f}", "Mean average precision averaged over overlap thresholds from 0.50 to 0.95."),
        )
        auto_metrics_to_show = (
            ("Mean validation MSE", f"{auto_metrics['mean_mse']:.10f}", "Average reconstruction error across the saved validation evaluation; it is not a probability."),
            ("Provisional threshold", f"{auto_metrics['threshold']:.10f}", "A validation-set cutoff used only to prompt human review."),
            (
                "Images above threshold",
                f"{auto_metrics['images_above_threshold']} / {auto_metrics['images_evaluated']}",
                "Count of validation images whose reconstruction error exceeded the provisional cutoff.",
            ),
        )
        st.markdown("#### Saved model evaluation results")
        st.warning(
            "The saved YOLO evaluation records a different checkpoint SHA-256 from the configured model. "
            "These metrics are not verified performance for the current YOLO checkpoint."
        )
        with st.container(border=True):
            st.markdown("**YOLOv8 · full test split**")
            for offset in range(0, len(dashboard_metrics), 2):
                for column, (label, value, tooltip) in zip(
                    st.columns(2),
                    dashboard_metrics[offset : offset + 2],
                ):
                    with column:
                        st.metric(label, value, help=tooltip, width="stretch")
        st.caption("Detection quality is measured on the held-out test images.")
        with st.container(border=True):
            st.markdown("**Autoencoder · full validation split**")
            for offset in range(0, len(auto_metrics_to_show), 2):
                for column, (label, value, tooltip) in zip(
                    st.columns(2),
                    auto_metrics_to_show[offset : offset + 2],
                ):
                    with column:
                        st.metric(label, value, help=tooltip, width="stretch")
        st.caption("Reconstruction error is a review signal, not a probability or confirmed anomaly classification.")

    st.markdown("#### Start an inspection")
    with st.container(border=True):
        st.markdown("**Analyze sonar images**")
        st.caption("Upload one image, a folder, or ZIP archives; process images and review the results in one workflow.")
        st.button(
            "Open Batch Analysis",
            type="primary",
            on_click=navigate_to_batch_analysis,
            width="stretch",
        )

elif selected_page == "Batch Analysis":
    page_heading(
        "Batch Analysis",
        "Create independent sonar batches, run model analyses, and switch between their queues.",
    )
    st.info(
        "Images and generated outputs are staged temporarily for this session. Processed scan results "
        "and reviewer decisions are saved in the local SQLite database. "
        "Limits: 1,000 images, 512 MiB expanded content, 25 MiB and 40 million pixels per image, "
        "and 200 MiB total uploaded content."
    )
    upload_generation = st.session_state.setdefault("batch_upload_generation", 0)
    upload_columns = st.columns(2, gap="large")
    with upload_columns[0]:
        direct_uploads = st.file_uploader(
            "Sonar image folder",
            type=SUPPORTED_IMAGE_TYPES,
            accept_multiple_files="directory",
            help="Select a folder to upload supported sonar images from it and its subfolders.",
            key=f"batch_image_uploads_{upload_generation}",
        )
    with upload_columns[1]:
        zip_uploads = st.file_uploader(
            "ZIP archives",
            type=["zip"],
            accept_multiple_files=True,
            help="Archive folders are flattened safely; unsupported and unsafe entries are skipped and reported.",
            key=f"batch_zip_uploads_{upload_generation}",
        )
    single_upload_columns = st.columns(2, gap="large")
    with single_upload_columns[0]:
        single_upload = st.file_uploader(
            "Upload one sonar image",
            type=SUPPORTED_IMAGE_TYPES,
            help="Select one supported sonar image to add to this batch.",
            key=f"batch_single_image_upload_{upload_generation}",
        )
    with st.container(border=True):
        batch_confidence = st.slider(
            "YOLO confidence threshold for this batch",
            min_value=0.05,
            max_value=0.95,
            value=DEFAULT_YOLO_CONFIDENCE,
            step=0.05,
            key="batch_confidence",
        )
    batch_threshold_default = float(default_threshold) if default_threshold is not None else 0.0
    with st.container(border=True):
        batch_threshold = st.number_input(
            "Provisional MSE review threshold for this batch",
            min_value=0.0,
            max_value=1.0,
            value=batch_threshold_default,
            step=0.0005,
            format="%.10f",
            help=(
                "Defaults to anomaly_threshold.json. This remains a provisional review cutoff, not an anomaly classifier."
                if default_threshold is not None
                else "No saved default is available; enter a provisional cutoff manually before processing."
            ),
            key="batch_threshold",
        )
    if default_threshold is None:
        st.warning("The calibrated MSE threshold could not be loaded. Set a provisional threshold manually.")
    upload_objects = [
        *(direct_uploads or []),
        *(zip_uploads or []),
        *([single_upload] if single_upload is not None else []),
    ]
    upload_size = sum(int(getattr(upload, "size", 0) or 0) for upload in upload_objects)
    if upload_size > MAX_BATCH_UPLOAD_BYTES:
        uploaded_sources = []
        st.error(f"Selected uploads exceed the {MAX_BATCH_UPLOAD_BYTES // (1024 * 1024)} MiB total upload limit.")
    else:
        uploaded_sources = [(upload.name, upload.getvalue()) for upload in upload_objects]
    if st.button(
        "Create new batch",
        type="primary",
        disabled=not uploaded_sources,
    ):
        try:
            create_batch(uploaded_sources, batch_confidence, batch_threshold)
        except Exception as exc:
            st.error(f"Could not create batch: {exc}")
        else:
            st.session_state["batch_upload_generation"] = upload_generation + 1
            st.session_state["batch_created_notice"] = True
            st.rerun()
    if st.session_state.pop("batch_created_notice", False):
        st.success("Batch staged. Upload fields are ready for a new batch.")

    batch = render_batch_selector("Select active batch", "batch_analysis_selector")
    if batch:
        done_count, failed_count, total_count = batch_progress(batch)
        st.markdown("---")
        st.markdown(f"#### Batch · `{batch['batch_id'][:12]}`")
        status_columns = st.columns(4)
        status_columns[0].metric("Images staged", total_count)
        status_columns[1].metric("Completed", done_count)
        status_columns[2].metric("Processing failures", failed_count)
        status_columns[3].metric("Queue state", batch["state"])
        st.progress(done_count / total_count if total_count else 0.0, text=f"{done_count} of {total_count} images processed")
        st.caption(
            f"Created {batch['created_at']} · YOLO confidence {batch['confidence']:.2f} · "
            f"provisional MSE threshold {batch['threshold']:.10f}"
        )
        if batch["errors"]:
            with st.expander(f"Staging notes ({len(batch['errors'])})"):
                for message in batch["errors"]:
                    st.warning(message)
        if batch["duplicates"]:
            st.info(f"Skipped {len(batch['duplicates'])} exact duplicate image(s) by SHA-256.")
        if batch.get("persistence_errors"):
            with st.expander(f"Review database save errors ({len(batch['persistence_errors'])})"):
                for message in batch["persistence_errors"]:
                    st.error(message)

        pending_count = sum(record["processing_status"] == "Pending" for record in batch["records"])
        cancelled_count = sum(record["processing_status"] == "Cancelled" for record in batch["records"])
        resumable_count = pending_count + cancelled_count
        process_limit = None
        process_all_requested = False
        if resumable_count:
            selected_count = min(
                int(st.session_state.get("batch_process_count", BATCH_CHUNK_SIZE)),
                resumable_count,
            )
            selected_count = st.number_input(
                "Images to process",
                min_value=1,
                max_value=resumable_count,
                value=selected_count,
                step=1,
                key=f"batch_process_count_{batch['batch_id']}",
            )
            control_columns = st.columns(3)
            with control_columns[0]:
                if st.button("Process selected images", type="primary"):
                    process_limit = int(selected_count)
            with control_columns[1]:
                if st.button("Process all remaining images"):
                    process_all_requested = True
            with control_columns[2]:
                if pending_count and batch["state"] != "Cancelled" and st.button("Cancel remaining images"):
                    for record in batch["records"]:
                        if record["processing_status"] == "Pending":
                            record["processing_status"] = "Cancelled"
                            record["category"] = "Cancelled"
                            record["reasons"] = ["Not processed because the user cancelled the batch."]
                    batch["state"] = "Cancelled"
                    st.rerun()

        if process_limit is not None or process_all_requested:
            if batch["state"] == "Cancelled":
                for record in batch["records"]:
                    if record["processing_status"] == "Cancelled":
                        record["processing_status"] = "Pending"
                        record["category"] = "Pending"
                batch["state"] = "In progress"
            try:
                if process_all_requested:
                    process_all_pending(
                        batch,
                        lambda limit: process_batch_chunk(
                            batch,
                            batch["confidence"],
                            limit=limit,
                        ),
                    )
                elif process_limit is not None:
                    process_batch_chunk(batch, batch["confidence"], limit=process_limit)
                st.rerun()
            except Exception as exc:
                st.error(f"Batch processing stopped unexpectedly: {exc}")

        st.dataframe(
            [
                {
                    "Image": record["filename"],
                    "Processing": record["processing_status"],
                    "Review category": record["category"],
                    "Detections": record["detection_count"],
                    "Reconstruction MSE": record["mse"],
                }
                for record in batch["records"]
            ],
            hide_index=True,
            width="stretch",
        )
        render_batch_downloads(batch)

elif selected_page == "Inspection Queue":
    page_heading(
        "Inspection Queue",
        "Review model signals image by image; human decisions remain separate from model outputs.",
    )
    batch = render_batch_selector("Select active batch", "queue_batch_selector")
    if not batch:
        render_empty_state(
            "No active batch",
            "Create a batch in Batch Analysis to see descriptive counts and distributions.",
        )
    else:
        records = batch["records"]
        table_filter = st.segmented_control(
            "Inspection table",
            options=("High priority", "Mid priority", "Low priority", "All images"),
            default="All images",
            key=f"queue_priority_table_{batch['batch_id']}",
            width="stretch",
        )
        category_filter = st.multiselect(
            "Review categories",
            options=sorted({record["category"] for record in records}),
            default=sorted({record["category"] for record in records}),
            key=f"queue_category_filter_{batch['batch_id']}",
        )
        status_filter = st.multiselect(
            "Human review status",
            options=sorted({record["review_status"] for record in records}),
            default=sorted({record["review_status"] for record in records}),
            key=f"queue_review_filter_{batch['batch_id']}",
        )
        search_text = st.text_input(
            "Search image names",
            key=f"queue_search_{batch['batch_id']}",
        ).strip().casefold()
        filtered = [
            record
            for record in records
            if record["category"] in category_filter
            and record["review_status"] in status_filter
            and search_text in record["filename"].casefold()
        ]
        priority_order = {"High": 0, "Medium": 1, "Low": 2}
        priority_icons = {"High": "🔴", "Medium": "🟠", "Low": "🟢"}
        priorities = {}
        signals = {}
        for record in filtered:
            yolo_signal, autoencoder_signal, priority = inspection_priority_signals(
                record["detection_count"] or 0,
                record["mse"],
                batch.get("threshold"),
                record.get("confidence_scores") or [],
                processing_status=record["processing_status"],
            )
            priorities[record["item_id"]] = priority
            signals[record["item_id"]] = (yolo_signal, autoencoder_signal)
        priority_filter = {
            "High priority": "High",
            "Mid priority": "Medium",
            "Low priority": "Low",
        }.get(table_filter)
        if priority_filter is not None:
            filtered = [
                record
                for record in filtered
                if priorities[record["item_id"]] == priority_filter
            ]
        filtered.sort(
            key=lambda row: (
                priority_order[priorities[row["item_id"]]],
                row["processing_status"] == "Processed",
                row["filename"].casefold(),
            )
        )
        st.caption(f"Showing {len(filtered)} of {len(records)} staged images in {table_filter.lower()}.")
        st.caption(
            "Priority order: High → Medium → Low · YOLO low <0.50, medium 0.50–<0.75, "
            "high ≥0.75 · reconstruction normal <0.5T, medium 0.5T–T, high >T."
        )
        st.caption("Click an image name to open its inspection details.")
        visible_item_ids = tuple(record["item_id"] for record in filtered)

        image_click_key = f"queue_image_click_{batch['batch_id']}"

        def select_queue_image(item_ids: tuple[str, ...], click_key: str) -> None:
            click = st.session_state[click_key]
            if click is not None and 0 <= click.row < len(item_ids):
                st.session_state["queue_selected_item"] = item_ids[click.row]

        if filtered:
            st.dataframe(
                [
                    {
                        "Priority": f"{priority_icons[priorities[record['item_id']]]} "
                        f"{priorities[record['item_id']]}",
                        "Image": record["filename"],
                        "YOLO signal": signals[record["item_id"]][0],
                        "Autoencoder signal": signals[record["item_id"]][1],
                        "Processing": record["processing_status"],
                        "Review category": record["category"],
                        "YOLO detections": record["detection_count"],
                        "Reconstruction MSE": record["mse"],
                        "Human review": record["review_status"],
                    }
                    for record in filtered
                ],
                column_config={
                    "Image": st.column_config.ButtonColumn(
                        "Image",
                        help="Click the filename to inspect this image.",
                        on_click=select_queue_image,
                        args=(visible_item_ids, image_click_key),
                        key=image_click_key,
                        type="tertiary",
                    ),
                },
                hide_index=True,
                width="stretch",
                alt="Inspection queue. Click an image name to inspect its results.",
            )
        else:
            render_empty_state(
                "No images match this table",
                "Choose another priority table or adjust the category, review-status, or search filters.",
                icon="filter_list_off",
            )
        selected_id = st.session_state.get("queue_selected_item")
        record = next((row for row in filtered if row["item_id"] == selected_id), None)
        if record:
            st.markdown(f"#### {record['filename']}")
            st.caption(
                f"Processing: {record['processing_status']} · Rule category: {record['category']} · "
                f"SHA-256: `{record['sha256']}`"
            )
            if record["category"] == "No Model Flag":
                st.info(record["reasons"][0])
            elif record["reasons"]:
                for reason in record["reasons"]:
                    st.warning(reason)
            for label, error_key in (
                ("YOLO", "yolo_error"),
                ("Autoencoder", "autoencoder_error"),
            ):
                if record[error_key]:
                    st.error(f"{label} error: {record[error_key]}")
            original = batch_record_image(record, "path")
            annotated = batch_record_image(record, "annotated_path")
            reconstruction = batch_record_image(record, "reconstruction_path")
            with st.container(border=True):
                top_row = st.columns(2, gap="medium")
                with top_row[0]:
                    st.markdown("**Original sonar image**")
                    if original is not None:
                        st.image(
                            original,
                            width="stretch",
                            alt=f"Original sonar image {record['filename']}",
                        )
                with top_row[1]:
                    st.markdown("**YOLO output**")
                    if annotated is not None:
                        st.image(
                            annotated,
                            width="stretch",
                            alt=f"YOLO detections for {record['filename']}",
                        )
                        st.caption(f"Detection count: {record['detection_count']}")
                    elif record["processing_status"] == "Pending":
                        st.info("Waiting for inference.")

                bottom_row = st.columns(2, gap="medium")
                with bottom_row[0]:
                    st.markdown("**Autoencoder reconstruction**")
                    if reconstruction is not None:
                        st.image(
                            reconstruction,
                            clamp=True,
                            width="stretch",
                            alt=f"Autoencoder reconstruction for {record['filename']}",
                        )
                        st.caption(f"Reconstruction MSE: {record['mse']:.10f}")
                with bottom_row[1]:
                    st.markdown("**Reconstruction heatmap · review signal only**")
                    if record.get("error_path") and Path(record["error_path"]).is_file():
                        error_map = np.load(record["error_path"], allow_pickle=False)
                        if original is not None:
                            image_height, image_width = original.shape[:2]
                            aspect_ratio = image_width / image_height
                        else:
                            aspect_ratio = 4.5 / 2.3
                        figure_height = 2.3
                        figure_width = figure_height * aspect_ratio
                        scale = min(1.0, 6.0 / max(figure_width, figure_height))
                        figure, axis = plt.subplots(
                            figsize=(figure_width * scale, figure_height * scale),
                            layout="constrained",
                        )
                        heatmap = axis.imshow(
                            error_map,
                            cmap=ERROR_CMAP,
                            vmin=0,
                            vmax=max(float(error_map.max()), 1e-6),
                            aspect="auto",
                        )
                        axis.set_axis_off()
                        figure.colorbar(heatmap, ax=axis, label="Absolute pixel error")
                        st.pyplot(
                            figure,
                            width="stretch",
                            alt=f"Reconstruction error heatmap for {record['filename']}",
                        )
                        plt.close(figure)
            if record["detections"]:
                st.markdown("**Independent YOLO detections**")
                st.dataframe(
                    [
                        {
                            "Class": detection["class_name"].replace("_", " "),
                            "Confidence": f"{detection['confidence']:.4f}",
                            "x1": round(detection["xyxy"][0], 2),
                            "y1": round(detection["xyxy"][1], 2),
                            "x2": round(detection["xyxy"][2], 2),
                            "y2": round(detection["xyxy"][3], 2),
                        }
                        for detection in record["detections"]
                    ],
                    hide_index=True,
                    width="stretch",
                )
            if record.get("persistence_error"):
                st.error(f"Could not save this scan record: {record['persistence_error']}")
            if record["processing_status"] in {"Processed", "Failed"} and record.get("scan_id"):
                ai_explanation_and_action(
                    detections=record.get("detections") or [],
                    mse=record.get("mse"),
                    threshold=st.session_state.get("inspection_batch", {}).get("threshold"),
                    review_category=record.get("category"),
                    detection_count=record.get("detection_count"),
                )
                st.markdown("#### Reviewer decision")
                decision_options = REVIEW_DECISIONS
                if record["review_status"] not in decision_options:
                    decision_options = (*decision_options, record["review_status"])
                reviewer_decision = st.selectbox(
                    "Reviewer decision",
                    decision_options,
                    index=decision_options.index(record["review_status"]),
                    key=f"review_status_{record['item_id']}",
                )
                reviewer_notes = st.text_area(
                    "Reviewer notes",
                    value=record["review_notes"],
                    key=f"review_notes_{record['item_id']}",
                )
                if st.button(
                    "Save review record",
                    type="primary",
                    disabled=reviewer_decision == "Unreviewed",
                    key=f"save_review_{record['item_id']}",
                ):
                    try:
                        saved_scan = review_database.update_review(
                            record["scan_id"],
                            review_status=reviewer_decision,
                            reviewer_notes=reviewer_notes.strip(),
                        )
                    except (sqlite3.Error, ValueError) as exc:
                        st.error(f"Could not save reviewer decision: {exc}")
                    else:
                        record["review_status"] = saved_scan["review_status"]
                        record["review_notes"] = saved_scan["reviewer_notes"]
                        st.success("Reviewer decision saved to the scan database.")
            else:
                st.info("Process this image before recording a reviewer decision.")
        else:
            st.info("Select an image row above to inspect its original image, model outputs, and reviewer decision.")

elif selected_page == "Inspection History":
    page_heading(
        "Inspection History",
        "Review every inspected image, filter by human or priority status, and reopen a detailed record.",
    )
    try:
        history_project_id = ensure_review_project_id()
        history_scans = review_database.list_scans(history_project_id)
    except (OSError, sqlite3.Error, ValueError) as exc:
        history_scans = []
        st.error(f"Could not load inspection history: {exc}")

    summary_columns = st.columns(4)
    summary_metrics = (
        ("Total inspected", len(history_scans), "All persistent scan records."),
        ("Confirmed", sum(scan["review_status"] == "Confirmed" for scan in history_scans), "Images confirmed by a reviewer."),
        ("Rejected", sum(scan["review_status"] == "Rejected" for scan in history_scans), "Images rejected by a reviewer."),
        ("Uncertain", sum(scan["review_status"] == "Uncertain" for scan in history_scans), "Images marked uncertain by a reviewer."),
    )
    for column, (label, value, tooltip) in zip(summary_columns, summary_metrics):
        with column:
            metric_card(label, str(value), tooltip=tooltip)

    selected_filter = st.segmented_control(
        "Filter inspected images",
        options=(
            "All inspected images",
            "Confirmed",
            "Rejected",
            "Uncertain",
            "High priority",
            "Medium priority",
            "Low priority",
        ),
        default="All inspected images",
        key="history_filter",
        width="stretch",
    )
    search_text = st.text_input(
        "Search by filename",
        key="history_search",
        placeholder="Type an image name",
    ).strip().casefold()

    priority_order = {"High": 0, "Medium": 1, "Low": 2}
    priority_icons = {"High": "🔴", "Medium": "🟠", "Low": "🟢"}
    priorities: dict[str, str] = {}
    for scan in history_scans:
        scores = [
            float(detection["confidence"])
            for detection in scan["detections"]
            if isinstance(detection.get("confidence"), (int, float))
        ]
        _, _, priority = inspection_priority_signals(
            scan["detection_count"] or 0,
            scan["mse"],
            scan["mse_threshold"],
            scores,
            processing_status="Processed"
            if scan["review_category"] != "Processing Failed"
            else "Failed",
        )
        priorities[scan["id"]] = priority

    filtered_history = []
    for scan in history_scans:
        if search_text and search_text not in scan["filename"].casefold():
            continue
        if selected_filter in {"Confirmed", "Rejected", "Uncertain"}:
            if scan["review_status"] != selected_filter:
                continue
        elif selected_filter.endswith("priority"):
            if priorities[scan["id"]] != selected_filter.split()[0]:
                continue
        filtered_history.append(scan)

    filtered_history.sort(
        key=lambda scan: priority_order[priorities[scan["id"]]],
    )
    st.caption(f"Showing {len(filtered_history)} of {len(history_scans)} inspected images.")

    visible_scan_ids = tuple(scan["id"] for scan in filtered_history)

    def select_history_image(scan_ids: tuple[str, ...]) -> None:
        click = st.session_state["history_image_click"]
        if click is not None and 0 <= click.row < len(scan_ids):
            st.session_state["history_selected_scan"] = scan_ids[click.row]

    table_rows = []
    for scan in filtered_history:
        date_value = str(scan["scanned_at"])
        table_rows.append(
            {
                "Image": scan["filename"],
                "AI Flag": scan["review_category"],
                "Priority": f"{priority_icons[priorities[scan['id']]]} {priorities[scan['id']]}",
                "Human Decision": scan["review_status"],
                "Date": date_value[:10] if date_value else "",
            }
        )
    st.dataframe(
        table_rows,
        column_config={
            "Image": st.column_config.ButtonColumn(
                "Image",
                help="Click the filename to open the inspected image.",
                on_click=select_history_image,
                args=(visible_scan_ids,),
                key="history_image_click",
                type="tertiary",
            ),
        },
        hide_index=True,
        width="stretch",
        alt="Inspection history. Click an image name to open the detailed view.",
    )

    selected_scan_id = st.session_state.get("history_selected_scan")
    selected_scan = next(
        (scan for scan in filtered_history if scan["id"] == selected_scan_id),
        None,
    )
    if not filtered_history:
        render_empty_state(
            "No matching inspection records",
            "Try another filter or search value.",
            icon="history",
        )
    elif selected_scan:
        st.markdown("---")
        st.markdown(f"#### Image Information · {selected_scan['filename']}")
        st.caption(
            f"Inspected: {selected_scan['scanned_at']} · "
            f"AI flag: {selected_scan['review_category']} · "
            f"Human decision: {selected_scan['review_status']}"
        )

        original_path = selected_scan.get("original_path")
        annotated_path = selected_scan.get("annotated_path")
        reconstruction_path = selected_scan.get("reconstruction_path")
        heatmap_path = selected_scan.get("heatmap_path")

        if selected_scan["id"] == st.session_state.get("sonar_analysis", {}).get("scan_id"):
            analysis = st.session_state["sonar_analysis"]
            original_path = original_path or analysis.get("original_path")
            annotated_path = annotated_path or analysis.get("annotated_path")
            reconstruction_path = reconstruction_path or analysis.get("reconstruction_path")
            heatmap_path = heatmap_path or analysis.get("heatmap_path")

        detail_columns = st.columns(3, gap="medium")
        with detail_columns[0]:
            st.markdown("**Original sonar image**")
            if original_path and Path(original_path).is_file():
                original_image = batch_record_image({"original_path": original_path}, "original_path")
                st.image(original_image, width="stretch", alt=f"Original sonar image {selected_scan['filename']}")
            else:
                st.info("Original image is not available for this historical record.")
        with detail_columns[1]:
            st.markdown("**YOLO detections and bounding boxes**")
            if annotated_path and Path(annotated_path).is_file():
                annotated_image = batch_record_image({"annotated_path": annotated_path}, "annotated_path")
                st.image(annotated_image, width="stretch", alt=f"YOLO annotated image {selected_scan['filename']}")
            else:
                st.info("Annotated YOLO image is not available.")
        with detail_columns[2]:
            st.markdown("**Autoencoder reconstruction heatmap**")
            if heatmap_path and Path(heatmap_path).is_file():
                heatmap_image = batch_record_image({"heatmap_path": heatmap_path}, "heatmap_path")
                st.image(heatmap_image, width="stretch", alt=f"Reconstruction error heatmap for {selected_scan['filename']}")
            elif reconstruction_path and Path(reconstruction_path).is_file():
                reconstruction_image = batch_record_image(
                    {"reconstruction_path": reconstruction_path},
                    "reconstruction_path",
                )
                st.image(reconstruction_image, clamp=True, width="stretch", alt=f"Autoencoder reconstruction for {selected_scan['filename']}")
            else:
                st.info("Reconstruction heatmap is not available.")

        metric_columns = st.columns(3)
        metric_values = (
            ("Detection count", str(selected_scan["detection_count"]), "YOLO detections at the recorded confidence."),
            ("YOLO confidence", f"{selected_scan['yolo_conf']:.2f}", "Confidence threshold used for this scan."),
            (
                "Reconstruction MSE",
                f"{selected_scan['mse']:.10f}" if selected_scan["mse"] is not None else "Unavailable",
                "Review signal; not a probability or confirmed anomaly score.",
            ),
        )
        for column, (label, value, tooltip) in zip(metric_columns, metric_values):
            with column:
                metric_card(label, value, tooltip=tooltip)

        if selected_scan["detections"]:
            st.markdown("**YOLO confidence scores**")
            st.dataframe(
                [
                    {
                        "Class": detection["class_name"].replace("_", " "),
                        "Confidence": f"{detection['confidence']:.4f}",
                        "x1": round(detection["xyxy"][0], 2),
                        "y1": round(detection["xyxy"][1], 2),
                        "x2": round(detection["xyxy"][2], 2),
                        "y2": round(detection["xyxy"][3], 2),
                    }
                    for detection in selected_scan["detections"]
                ],
                hide_index=True,
                width="stretch",
            )
        else:
            st.info("No YOLO detections were recorded.")

        st.markdown("#### Human inspection")
        decision_options = REVIEW_DECISIONS
        if selected_scan["review_status"] not in decision_options:
            decision_options = (*decision_options, selected_scan["review_status"])
        history_decision = st.selectbox(
            "Reviewer decision",
            decision_options,
            index=decision_options.index(selected_scan["review_status"]),
            key=f"history_status_{selected_scan['id']}",
        )
        history_notes = st.text_area(
            "Reviewer notes",
            value=selected_scan["reviewer_notes"],
            key=f"history_notes_{selected_scan['id']}",
        )
        if st.button(
            "Save history review",
            type="primary",
            disabled=history_decision == "Unreviewed",
            key=f"history_save_{selected_scan['id']}",
        ):
            try:
                updated = review_database.update_review(
                    selected_scan["id"],
                    review_status=history_decision,
                    reviewer_notes=history_notes.strip(),
                )
            except (sqlite3.Error, ValueError) as exc:
                st.error(f"Could not update the review: {exc}")
            else:
                selected_scan["review_status"] = updated["review_status"]
                selected_scan["reviewer_notes"] = updated["reviewer_notes"]
                st.success("Inspection history review saved.")

elif selected_page == "Detection Analytics":
    page_heading(
        "Detection Analytics",
        "Descriptive summaries of this session's batch only; values are not model performance metrics.",
    )
    batch = st.session_state.get("inspection_batch")
    if not batch:
        st.info("No batch is active in this session. Create one in Batch Analysis.")
    else:
        records = batch["records"]
        processed_records = [record for record in records if record["processing_status"] in {"Processed", "Failed"}]
        category_counts = {
            category: sum(record["category"] == category for record in records)
            for category in sorted({record["category"] for record in records})
        }
        human_reviewed = sum(record["review_status"] != "Unreviewed" for record in records)
        metric_columns = st.columns(4)
        batch_metrics = (
            ("Images in batch", len(records), "All candidate images staged in this session batch."),
            ("Processed", len(processed_records), "Images with either a completed or failed processing attempt."),
            (
                "Needs human review",
                category_counts.get("Review", 0) + category_counts.get("Review First", 0),
                "Images flagged by the transparent queue rules; this is not an accuracy measure.",
            ),
            ("Human decisions saved", human_reviewed, "Images with a saved reviewer decision in this session."),
        )
        for column, (label, value, tooltip) in zip(metric_columns, batch_metrics):
            with column:
                metric_card(label, value, tooltip=tooltip)
        st.markdown("#### Rule-based queue categories")
        if category_counts:
            figure, axis = plt.subplots(figsize=(8, 3.2), layout="constrained")
            category_names = list(category_counts)
            category_values = list(category_counts.values())
            axis.bar(category_names, category_values, color=BRAND_COLORS["primary"])
            axis.set_ylabel("Image count")
            axis.tick_params(axis="x", rotation=12)
            category_csv = io.StringIO(newline="")
            category_writer = csv.writer(category_csv)
            category_writer.writerow(("category", "image_count"))
            category_writer.writerows(category_counts.items())
            render_chart_card(
                "Rule-based queue categories",
                figure,
                caption="Counts describe this session batch; categories are review guidance, not model probabilities.",
                csv_data=category_csv.getvalue(),
                filename="batch_queue_categories",
            )
            plt.close(figure)
        detection_counts: dict[str, int] = {}
        mse_values = []
        confidence_values = []
        for record in processed_records:
            for detection in record["detections"]:
                name = detection["class_name"].replace("_", " ")
                detection_counts[name] = detection_counts.get(name, 0) + 1
                confidence_values.append(detection["confidence"])
            if record["mse"] is not None:
                mse_values.append(record["mse"])
        if detection_counts:
            st.markdown("#### Detected objects by class · this batch")
            figure, axis = plt.subplots(figsize=(8, 3.2), layout="constrained")
            class_labels = list(detection_counts)
            axis.bar(
                class_labels,
                [detection_counts[label] for label in class_labels],
                color=[class_color(label.replace(" ", "_")) for label in class_labels],
            )
            axis.set_ylabel("Detection count")
            axis.tick_params(axis="x", rotation=12)
            class_csv = io.StringIO(newline="")
            class_writer = csv.writer(class_csv)
            class_writer.writerow(("class_name", "detection_count"))
            class_writer.writerows(
                (label.replace(" ", "_"), count) for label, count in detection_counts.items()
            )
            render_chart_card(
                "Detected objects by class",
                figure,
                caption="Detection counts from the active batch; these are not test-set accuracy metrics.",
                csv_data=class_csv.getvalue(),
                filename="batch_detections_by_class",
            )
            plt.close(figure)
        if mse_values:
            st.markdown("#### Reconstruction MSE distribution · this batch")
            figure, axis = plt.subplots(figsize=(8, 3.2), layout="constrained")
            axis.hist(
                mse_values,
                bins=min(20, max(5, len(mse_values))),
                color=BRAND_COLORS["primary"],
                edgecolor=BRAND_COLORS["background"],
            )
            axis.axvline(
                batch["threshold"],
                color=BRAND_COLORS["golden_orange"],
                linewidth=2,
                label="Provisional threshold",
            )
            axis.set_xlabel("Reconstruction MSE")
            axis.set_ylabel("Image count")
            axis.legend(frameon=False)
            mse_csv = io.StringIO(newline="")
            mse_writer = csv.writer(mse_csv)
            mse_writer.writerow(("reconstruction_mse", "provisional_threshold"))
            mse_writer.writerows((value, batch["threshold"]) for value in mse_values)
            render_chart_card(
                "Reconstruction MSE distribution",
                figure,
                caption="Batch reconstruction errors and the configured provisional review cutoff; MSE is not a probability.",
                csv_data=mse_csv.getvalue(),
                filename="batch_reconstruction_mse",
            )
            plt.close(figure)
        if confidence_values:
            st.caption(
                f"Observed detections: {len(confidence_values)} · "
                f"mean YOLO confidence: {np.mean(confidence_values):.4f} "
                "(confidence is not a calibrated probability of correctness)."
            )
        st.warning(
            "These are descriptive counts from this batch. The review categories do not combine model scores "
            "into a probability and are not an anomaly-accuracy measure."
        )
        render_batch_downloads(batch)

elif selected_page == "Image Inspection":
    page_heading("Image Inspection", "Analyze one sonar image with independent YOLO and autoencoder workflows.")
    st.markdown("#### Sonar image")
    left, right = st.columns([1.2, 0.8], gap="large")
    with left:
        uploaded_file = st.file_uploader(
            "Upload sonar image",
            type=SUPPORTED_IMAGE_TYPES,
            help=f"Drag a file here or browse. Supported formats: {', '.join(item.upper() for item in SUPPORTED_IMAGE_TYPES)}.",
            key="sonar_upload",
        )
        if uploaded_file is not None:
            uploaded_bytes = uploaded_file.getvalue()
            if uploaded_bytes != st.session_state.get("sonar_image_bytes"):
                st.session_state.pop("sonar_analysis", None)
            st.session_state["sonar_image_bytes"] = uploaded_bytes
            st.session_state["sonar_image_name"] = uploaded_file.name
        image_bytes = st.session_state.get("sonar_image_bytes")
        image_name = st.session_state.get("sonar_image_name", "uploaded sonar image")
        image = None
        if image_bytes:
            try:
                image = load_uploaded_image(io.BytesIO(image_bytes), image_name)
                st.image(image, caption=f"Original image · {image_name}", width="stretch")
            except Exception as exc:
                st.error(f"Unsupported or unreadable image upload: {exc}")
                st.session_state.pop("sonar_analysis", None)
        else:
            st.info("Upload a sonar image to preview and analyze it.")
    with right:
        st.markdown("#### Detection controls")
        confidence = st.slider(
            "Confidence threshold",
            min_value=0.05,
            max_value=0.95,
            value=DEFAULT_YOLO_CONFIDENCE,
            step=0.05,
            help="Controls which YOLO predictions are shown; a lower value may return more low-confidence detections.",
            key="detection_confidence",
        )
        st.caption(f"Inference size: {YOLO_IMAGE_SIZE} px · NMS IoU: {YOLO_NMS_IOU:.2f}")
        run_button = st.button(
            "Run detection and analysis",
            type="primary",
            disabled=image is None,
            width="stretch",
        )
        if run_button and image is not None:
            with st.spinner("Running YOLO detection and reconstruction analysis independently..."):
                analysis = run_analysis(
                    image,
                    yolo_model,
                    autoencoder,
                    confidence,
                    default_threshold,
                )
            analysis.update(
                {
                    "filename": image_name,
                    "image_name": image_name,
                    "image_bytes": image_bytes,
                    "sha256": hashlib.sha256(image_bytes).hexdigest(),
                    "size_bytes": len(image_bytes),
                    "category": analysis["review_category"],
                    "review_status": "Unreviewed",
                    "review_notes": "",
                }
            )
            history_dir = ROOT / "results" / "inspection_history" / analysis["sha256"]
            history_dir.mkdir(parents=True, exist_ok=True)
            analysis["original_path"] = str(history_dir / "original.png")
            Image.fromarray(analysis["original"]).save(analysis["original_path"], format="PNG")
            if analysis["annotated"] is not None:
                analysis["annotated_path"] = str(history_dir / "annotated_detection.png")
                Image.fromarray(analysis["annotated"]).save(analysis["annotated_path"], format="PNG")
            if analysis["reconstruction"] is not None:
                analysis["reconstruction_path"] = str(history_dir / "reconstruction.png")
                reconstruction_rgb = np.stack([analysis["reconstruction"]] * 3, axis=-1)
                Image.fromarray((reconstruction_rgb * 255).astype(np.uint8)).save(
                    analysis["reconstruction_path"],
                    format="PNG",
                )
                analysis["error_path"] = str(history_dir / "reconstruction_error.npy")
                np.save(analysis["error_path"], analysis["error_map"])
                analysis["heatmap_path"] = str(history_dir / "reconstruction_error_heatmap.png")
                figure, axis = plt.subplots(figsize=(6, 4), layout="constrained")
                heatmap = axis.imshow(
                    analysis["error_map"],
                    cmap=ERROR_CMAP,
                    vmin=0,
                    vmax=max(float(analysis["error_map"].max()), 1e-6),
                )
                axis.set_axis_off()
                figure.colorbar(heatmap, ax=axis, label="Absolute pixel error")
                figure.savefig(analysis["heatmap_path"], dpi=120)
                plt.close(figure)
            try:
                saved_scan = save_scan_record(
                    analysis,
                    project_id=ensure_review_project_id(),
                    confidence=confidence,
                    threshold=default_threshold,
                    model_hashes={
                        "yolo_sha256": checkpoint_sha256(YOLO_CHECKPOINT_PATH),
                        "autoencoder_sha256": checkpoint_sha256(AUTOENCODER_CHECKPOINT_PATH),
                    },
                )
            except (OSError, sqlite3.Error, TypeError, ValueError) as exc:
                analysis["persistence_error"] = str(exc)
                analysis["category"] = "Processing Failed"
                analysis["review_category"] = "Processing Failed"
                analysis["review_reasons"].append(f"Could not save the scan record to SQLite: {exc}")
            else:
                analysis["scan_id"] = saved_scan["id"]
                analysis["review_status"] = saved_scan["review_status"]
                analysis["review_notes"] = saved_scan["reviewer_notes"]
            st.session_state["sonar_analysis"] = analysis
    analysis = st.session_state.get("sonar_analysis")
    if analysis:
        st.markdown("---")
        st.markdown("#### Detection results")
        result_left, result_right = st.columns([1.6, 1], gap="large")
        with result_left:
            if analysis["annotated"] is not None:
                st.image(analysis["annotated"], caption="YOLO annotated result", width="stretch")
            else:
                st.error(f"YOLO analysis failed: {analysis['detection_error']}")
        with result_right:
            metric_card(
                "Detected objects",
                analysis["detection_count"] if analysis["detection_error"] is None else "Unavailable",
                tooltip="Number of boxes returned by the detector at the selected confidence threshold.",
            )
            st.caption(f"Confidence threshold · {analysis['confidence']:.2f}")
            if analysis["detection_error"]:
                st.error(f"YOLO analysis failed: {analysis['detection_error']}")
            if analysis["rows"]:
                st.dataframe(analysis["rows"], hide_index=True, width="stretch")
            elif analysis["detection_error"] is None:
                st.warning("No objects detected at the selected confidence threshold. Manual inspection is recommended.")
        if analysis["autoencoder_error"]:
            st.error(f"Autoencoder analysis failed: {analysis['autoencoder_error']}")
        review_required = analysis["review_category"] in {"Review First", "Review", "Processing Failed"}
        review_columns = st.columns(4)
        review_metrics = (
            (
                "Reconstruction MSE",
                f"{analysis['mse']:.6f}" if analysis["mse"] is not None else "Unavailable",
                "Mean squared reconstruction error; a review signal, not a probability.",
            ),
            (
                "Provisional threshold",
                f"{default_threshold:.6f}" if default_threshold is not None else "Unavailable",
                "Validation-derived cutoff used to prompt optional human review.",
            ),
            ("Review route", "Flag for review" if review_required else "Normal queue", "Rule-based routing; neither route is a safety decision."),
            (
                "Low-confidence boxes",
                sum(score < LOW_CONFIDENCE_CUTOFF for score in analysis["scores"])
                if analysis["detection_error"] is None
                else "Unavailable",
                f"Count of detections below the {LOW_CONFIDENCE_CUTOFF:.2f} human-review cutoff.",
            ),
        )
        for column, (label, value, tooltip) in zip(review_columns, review_metrics):
            with column:
                metric_card(label, value, tooltip=tooltip)
        st.subheader("Human-review guidance")
        if analysis["review_category"] == "No Model Flag":
            st.info(analysis["review_reasons"][0])
        elif analysis["review_reasons"]:
            for reason in analysis["review_reasons"]:
                st.warning(reason)
        else:
            st.info("No configured review trigger was raised. This does not guarantee that the image is free of missed objects or anomalies.")

        if analysis.get("persistence_error"):
            st.error(f"Could not save this scan to the review database: {analysis['persistence_error']}")
        elif analysis.get("scan_id"):
            ai_explanation_and_action(
                detections=analysis.get("detections") or [],
                mse=analysis.get("mse"),
                threshold=default_threshold,
                review_reasons=analysis.get("review_reasons"),
                review_category=analysis.get("review_category"),
                scores=analysis.get("scores"),
            )
            st.markdown("#### Human inspection")
            decision_options = REVIEW_DECISIONS
            if analysis["review_status"] not in decision_options:
                decision_options = (*decision_options, analysis["review_status"])
            reviewer_decision = st.selectbox(
                "Reviewer decision",
                decision_options,
                index=decision_options.index(analysis["review_status"]),
                key=f"single_review_status_{analysis['scan_id']}",
            )
            reviewer_notes = st.text_area(
                "Reviewer notes",
                value=analysis["review_notes"],
                key=f"single_review_notes_{analysis['scan_id']}",
            )
            if st.button(
                "Save review record",
                type="primary",
                disabled=reviewer_decision == "Unreviewed",
                key=f"save_single_review_{analysis['scan_id']}",
            ):
                try:
                    saved_scan = review_database.update_review(
                        analysis["scan_id"],
                        review_status=reviewer_decision,
                        reviewer_notes=reviewer_notes.strip(),
                    )
                except (sqlite3.Error, ValueError) as exc:
                    st.error(f"Could not save reviewer decision: {exc}")
                else:
                    analysis["review_status"] = saved_scan["review_status"]
                    analysis["review_notes"] = saved_scan["reviewer_notes"]
                    st.success("Reviewer decision saved to the scan database.")

        st.markdown("#### Export results")
        download_columns = st.columns(3)
        with download_columns[0]:
            if analysis["annotated"] is not None:
                annotated_buffer = io.BytesIO()
                Image.fromarray(analysis["annotated"]).save(annotated_buffer, format="PNG")
                st.download_button(
                    "Download annotated detection image",
                    data=annotated_buffer.getvalue(),
                    file_name="marine_detection.png",
                    mime="image/png",
                    width="stretch",
                )
        with download_columns[1]:
            if analysis["reconstruction"] is not None:
                reconstructed_buffer = io.BytesIO()
                reconstructed_rgb = np.stack([analysis["reconstruction"]] * 3, axis=-1)
                Image.fromarray((reconstructed_rgb * 255).astype(np.uint8)).save(reconstructed_buffer, format="PNG")
                st.download_button(
                    "Download reconstructed image",
                    data=reconstructed_buffer.getvalue(),
                    file_name="autoencoder_reconstruction.png",
                    mime="image/png",
                    width="stretch",
                )
        with download_columns[2]:
            review_export = {
                "scan_id": analysis.get("scan_id"),
                "filename": analysis["filename"],
                "sha256": analysis["sha256"],
                "review_category": analysis["review_category"],
                "review_reasons": analysis["review_reasons"],
                "yolo": {
                    "detection_count": analysis["detection_count"],
                    "detections": analysis["detections"],
                    "confidence_threshold": analysis["confidence"],
                    "error": analysis["detection_error"],
                },
                "autoencoder": {
                    "reconstruction_mse": analysis["mse"],
                    "provisional_threshold": default_threshold,
                    "error": analysis["autoencoder_error"],
                },
                "review_status": analysis["review_status"],
                "reviewer_notes": analysis["review_notes"],
            }
            st.download_button(
                "Download review record JSON",
                data=json.dumps(review_export, indent=2, ensure_ascii=False).encode("utf-8"),
                file_name=f"{Path(image_name).stem}_review_record.json",
                mime="application/json",
                width="stretch",
            )

elif selected_page == "Reconstruction Analysis":
    page_heading(
        "Reconstruction Analysis",
        "Compare sonar input, autoencoder reconstruction, and pixelwise reconstruction error.",
    )
    analysis = st.session_state.get("sonar_analysis")
    if not analysis:
        st.info("No analyzed image is available. Upload and analyze an image in Image Inspection first.")
        st.button("Go to Object Detection", type="primary", on_click=navigate_to_detection)
    elif analysis["reconstruction"] is None or analysis["mse"] is None:
        st.error(f"Autoencoder analysis is unavailable: {analysis['autoencoder_error'] or 'no result was returned.'}")
    else:
        st.markdown(f"#### Analysis · {analysis.get('image_name', 'Sonar image')}")
        threshold = st.number_input(
            "Provisional review threshold (MSE)",
            min_value=0.0,
            max_value=1.0,
            value=float(default_threshold) if default_threshold is not None else 0.0,
            step=0.0005,
            format="%.10f",
            help=(
                "The default is the provisional 95th-percentile validation MSE. It is not a verified anomaly classifier."
                if default_threshold is not None
                else "No saved threshold is available; enter a provisional value manually."
            ),
            key="anomaly_threshold_override",
        )
        flagged = exceeds_threshold(analysis["mse"], threshold)
        metric_columns = st.columns(3)
        auto_metrics = (
            ("Reconstruction MSE", f"{analysis['mse']:.10f}", "Mean squared reconstruction error; a review signal, not a probability."),
            ("Provisional threshold", f"{threshold:.10f}", "Threshold used to prompt optional human review."),
            ("Review status", "Review recommended" if flagged else "Within threshold", "Comparison of reconstruction MSE with the selected threshold."),
        )
        for column, (label, value, tooltip) in zip(metric_columns, auto_metrics):
            with column:
                metric_card(label, value, tooltip=tooltip)

        image_columns = st.columns(3, gap="medium")
        with image_columns[0]:
            st.markdown("**1 · Original sonar image**")
            st.image(analysis["original"], width="stretch")
        with image_columns[1]:
            st.markdown("**2 · Autoencoder reconstruction**")
            st.image(analysis["reconstruction"], clamp=True, width="stretch")
        with image_columns[2]:
            st.markdown("**3 · Absolute reconstruction error**")
            figure, axis = plt.subplots(figsize=(5, 4), layout="constrained")
            heatmap = axis.imshow(analysis["error_map"], cmap=ERROR_CMAP, vmin=0, vmax=max(float(analysis["error_map"].max()), 1e-6))
            axis.set_axis_off()
            figure.colorbar(heatmap, ax=axis, label="Absolute pixel error")
            st.pyplot(figure, width="stretch")
            plt.close(figure)

        st.markdown("#### Human review")
        if flagged:
            st.warning("Review recommended: reconstruction MSE exceeds the provisional cutoff. This is not a confirmed anomaly classification.")
        else:
            st.info("Within the provisional threshold. This does not guarantee that the image is free of anomalies.")
        st.caption("Reconstruction error is an image-level review signal, not a debris probability. Manual inspection remains necessary.")

elif selected_page == "Model Evaluation":
    page_heading(
        "Model Evaluation",
        "Saved full-split evaluation results; no retraining was performed.",
    )
    if evaluation_error:
        st.error(f"Saved evaluation metrics could not be loaded: {evaluation_error}")
    elif yolo_evaluation and autoencoder_evaluation:
        st.warning(
            "The saved YOLO evaluation records a different checkpoint SHA-256 from the configured model. "
            "These metrics are not verified performance for the current YOLO checkpoint."
        )
        st.markdown("#### YOLOv8 · complete test split")
        detector_metrics = yolo_evaluation["aggregate"]
        metric_columns = st.columns(4)
        evaluation_metrics = (
            ("Precision", f"{detector_metrics['precision']:.6f}", "Share of predicted objects that match labeled objects at the evaluation settings."),
            ("Recall", f"{detector_metrics['recall']:.6f}", "Share of labeled objects found by the detector at the evaluation settings."),
            ("mAP@50", f"{detector_metrics['map50']:.6f}", "Mean average precision at a 0.50 box-overlap threshold."),
            ("mAP@50–95", f"{detector_metrics['map50_95']:.6f}", "Mean average precision averaged over overlap thresholds from 0.50 to 0.95."),
        )
        for column, (label, value, tooltip) in zip(metric_columns, evaluation_metrics):
            with column:
                metric_card(label, value, tooltip=tooltip)
        st.caption("700 test images · validator confidence 0.001 for metric curves · NMS IoU 0.70.")

        class_rows = [
            {
                "Class": item["class_name"].replace("_", " "),
                "Test instances": item["instances"],
                "Precision": item["precision"],
                "Recall": item["recall"],
                "mAP@50": item["map50"],
                "mAP@50–95": item["map50_95"],
            }
            for item in yolo_evaluation["per_class"]
        ]
        st.dataframe(class_rows, hide_index=True, width="stretch")
        render_per_class_chart(yolo_evaluation)
        st.markdown("#### Autoencoder · complete validation split")
        auto_columns = st.columns(3)
        auto_metrics = (
            ("Mean validation MSE", f"{autoencoder_evaluation['mean_mse']:.10f}", "Average reconstruction error across the saved validation evaluation; it is not a probability."),
            ("Provisional threshold", f"{autoencoder_evaluation['threshold']:.10f}", "A validation-set cutoff used only to prompt human review."),
            (
                "Images exceeding threshold",
                f"{autoencoder_evaluation['images_above_threshold']} / {autoencoder_evaluation['images_evaluated']}",
                "Count of validation images whose reconstruction error exceeded the provisional cutoff.",
            ),
        )
        for column, (label, value, tooltip) in zip(auto_columns, auto_metrics):
            with column:
                metric_card(label, value, tooltip=tooltip)
        st.caption("630 validation images. No ground-truth anomaly labels were available; anomaly-detection accuracy is not reported.")
        callout(
            "The autoencoder threshold is a provisional review cutoff. Reconstruction error is not a probability or confirmed anomaly classification.",
            kind="warning",
        )

elif selected_page == "Settings / Project Information":
    page_heading(
        "Settings / Project Information",
        "A human-in-the-loop sonar review prototype built with independent vision models.",
    )
    st.markdown("#### Platform")
    st.write(
        "MarineScanAI presents YOLOv8 object detections alongside an independent convolutional-autoencoder reconstruction analysis. "
        "The interface supports sonar image review, result downloads, and transparent presentation of measured model performance."
    )
    st.markdown("#### Model artifacts")
    model_columns = st.columns(3)
    for column, label, path in zip(
        model_columns,
        ("YOLOv8 checkpoint", "Autoencoder checkpoint", "Threshold calibration"),
        (YOLO_CHECKPOINT_PATH, AUTOENCODER_CHECKPOINT_PATH, THRESHOLD_PATH),
    ):
        with column:
            st.markdown(f"**{label}**")
            if path.is_file():
                st.code(str(path.relative_to(ROOT)), language=None)
                st.success("Available")
            else:
                st.error("Not found")
    st.markdown("#### Scientific interpretation")
    st.info(
        "YOLO outputs are class-specific detections. Autoencoder MSE measures reconstruction difference and only raises a provisional review prompt. "
        "The two scores are not combined, and MSE is not a debris probability."
    )
    st.markdown("#### Evaluation scope")
    st.write("The documented detector evaluation covers the complete 700-image test split; the autoencoder analysis covers 630 validation images.")
    st.write("Dataset limitations include no crab-pot examples in this release, synthetic ghost-net samples, and unverified site-disjoint shipwreck splits.")
    batches = get_session_batches()
    batch = batches.get(st.session_state.get("active_batch_id"))
    st.markdown("#### Active session batch")
    if batch:
        st.caption(
            f"Batch `{batch['batch_id']}` · {batch['state']} · "
            f"{len(batch['records'])} images · created {batch['created_at']}"
        )
        st.code(
            "YOLO SHA-256: " + batch["checkpoint_hashes"]["yolo_sha256"]
            + "\nAutoencoder SHA-256: " + batch["checkpoint_hashes"]["autoencoder_sha256"],
            language=None,
        )
        st.caption(
            "Scan measurements and reviewer decisions persist in the local database. "
            "Batch staging files are temporary; saved original images and model outputs are available in Inspection History."
        )
        if st.button("Clear selected batch and its staged files"):
            try:
                remove_batch_workspace(batch.get("workspace"))
            except OSError as exc:
                st.error(f"Could not remove the temporary staging directory: {exc}")
            else:
                batches.pop(batch["batch_id"], None)
                st.session_state.pop("batch_export_selection", None)
                if batches:
                    next_batch_id = next(reversed(batches))
                    st.session_state["active_batch_id"] = next_batch_id
                    st.session_state["inspection_batch"] = batches[next_batch_id]
                else:
                    st.session_state.pop("active_batch_id", None)
                    st.session_state.pop("inspection_batch", None)
                st.success("Selected batch and its temporary staging directory were cleared.")
    else:
        st.caption("No session batches.")
    st.caption("See README.md and docs/MODEL_EVALUATION.md for full methods, provenance, results, and limitations.")

evaluation_date_token = DEFAULT_EVALUATION_OUTPUT_DIR.name.removeprefix("final_")
try:
    last_evaluated = datetime.strptime(evaluation_date_token, "%Y%m%d").date().isoformat()
except ValueError:
    last_evaluated = "not recorded"
render_footer(version="not declared", last_evaluated=last_evaluated)
