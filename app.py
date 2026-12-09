import io
import json
import hashlib
import csv
import os
import sqlite3
import shutil
import tempfile
import uuid
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import torch
from PIL import Image, ImageDraw, ImageFont
from matplotlib.patches import Patch

os.environ.setdefault(
    "YOLO_CONFIG_DIR",
    str(Path(__file__).resolve().parent / ".ultralytics"),
)

from src import database as review_database
from src.config import (
    ANOMALY_THRESHOLD_PATH as THRESHOLD_PATH,
    AUTOENCODER_CHECKPOINT_PATH,
    AUTOENCODER_EVALUATION_PATH,
    AI4SHIPWRECKS_ROOT,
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
    MODALITY_CLASSIFIER_CHECKPOINT_PATH,
    NOAA_BATHYMETRY_XML_PATH,
    ROOT_DIR as ROOT,
    SHIPWRECK_SEGMENTATION_CHECKPOINT_PATH,
    SHIPWRECK_UNET_EVALUATION_PATH,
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
from src.segmentation import (
    load_segmentation_checkpoint,
    predict_foreground_scores,
    segmentation_overlay,
)
from src.bathymetry import parse_noaa_xml_metadata, parse_noaa_xyz
from src.batch_processing import (
    inspection_priority_signals,
    process_all_pending,
    review_category,
    stage_uploads,
)
from src.modality_detection import (
    SONAR,
    UNDERWATER_CAMERA,
    UNKNOWN_MODALITY,
    load_modality_classifier,
    predict_image_modality,
)
from src.model_routing import (
    ALL_BATCH_MODELS,
    apply_modality_choice,
    models_for_modality,
    validate_selected_models,
)
from ui.components import (
    callout,
    metric_card,
    render_chart_card,
    render_empty_state,
    render_footer,
    section_header,
)
from ui.theme import (
    BRAND_COLORS,
    ERROR_CMAP,
    TABLE_STATUS_COLORS,
    apply_matplotlib_theme,
    class_color,
    theme_css,
)
from ui.bathymetry_visualization import build_bathymetry_terrain_figure
from ui.multimodal_views import (
    draw_camera_detection_overlay,
    draw_detection_reference_boxes,
    render_bathymetry_twin_view,
    render_camera_inspection_page,
    render_sensor_fusion_page,
    run_camera_models,
)
from ui.sonar_visualization import render_sonar_visualizations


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
    "Shipwreck Segmentation",
    "Camera Inspection",
    "Sensor Fusion",
    "3D Bathymetry Twin",
    "Inspection History",
    "Detection Analytics",
    "Model Evaluation",
    "Settings / Project Information",
)
PRESENTATION_PAGES = (
    "Dashboard",
    "Batch Analysis",
    "Inspection Queue",
    "Shipwreck Segmentation",
    "Camera Inspection",
    "Sensor Fusion",
    "3D Bathymetry Twin",
    "Inspection History",
    "Model Evaluation",
)
SUPPORTED_IMAGE_TYPES = tuple(sorted(suffix.lstrip(".") for suffix in SUPPORTED_IMAGE_SUFFIXES))
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
REVIEW_PROJECT_NAME = "MarineScanAI Review Records"
REVIEW_DECISIONS = ("Unreviewed", "Confirmed", "Rejected", "Uncertain")
MODEL_LABELS = {
    "sonar_yolo": "Sonar YOLO",
    "autoencoder": "Sonar autoencoder",
    "camera_yolo": "Camera YOLO",
    "deeplabv3": "DeepLabV3+",
    "resnet18": "ResNet18",
    "efficientnet_b0": "EfficientNet-B0",
}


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


def render_review_history(scan_id: str) -> None:
    try:
        events = review_database.list_review_events(scan_id)
    except sqlite3.Error as exc:
        st.error(f"Could not load reviewer decision history: {exc}")
        return
    if not events:
        st.caption("No reviewer decision changes have been recorded yet.")
        return
    with st.expander(f"Decision history ({len(events)} changes)"):
        st.dataframe(
            [
                {
                    "Changed (UTC)": event["changed_at"],
                    "Reviewer": event["reviewer_identity"],
                    "Previous decision": event["previous_status"],
                    "New decision": event["new_status"],
                    "Previous notes": event["previous_notes"],
                    "New notes": event["new_notes"],
                }
                for event in events
            ],
            hide_index=True,
            width="stretch",
            alt="Chronological record of reviewer decision and note changes.",
        )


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

    original_suffix = (
        Path(
            (record.get("path") or record.get("filename") or "")
            .replace("\\", "/")
            .split(" :: ")[-1]
        ).suffix.lower()
        or ".png"
    )
    original_path = persist_artifact(
        record.get("original_path") or record.get("path"),
        f"original{original_suffix}",
    )
    if original_path is None and record.get("image_bytes"):
        original_path = str(history_dir / "original.png")
        Path(original_path).write_bytes(record["image_bytes"])

    annotated_path = persist_artifact(record.get("annotated_path"), "annotated_detection.png")
    reconstruction_path = persist_artifact(record.get("reconstruction_path"), "reconstruction.png")
    heatmap_path = persist_artifact(record.get("heatmap_path"), "reconstruction_error_heatmap.png")
    error_map_path = persist_artifact(record.get("error_path"), "reconstruction_error.npy")
    camera_annotated_path = persist_artifact(
        record.get("camera_annotated_path"),
        "camera_annotated_detection.png",
    )
    camera_segmentation_path = persist_artifact(
        record.get("camera_segmentation_path"),
        "camera_segmentation_overlay.png",
    )
    unet_overlay_path = persist_artifact(
        record.get("unet_overlay_path"),
        "shipwreck_unet_overlay.png",
    )
    unet_mask_path = persist_artifact(
        record.get("unet_mask_path"),
        "shipwreck_unet_mask.png",
    )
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
        modality=record.get("modality", "Sonar"),
        predicted_modality=record.get("predicted_modality", UNKNOWN_MODALITY),
        modality_confidence=record.get("modality_confidence"),
        modality_override=record.get("modality_override", False),
        selected_models=record.get("selected_models") or [],
        classification_error=record.get("classification_error"),
        camera_outputs=record.get("camera_outputs"),
        camera_annotated_path=camera_annotated_path,
        camera_segmentation_path=camera_segmentation_path,
        model_status=record.get("model_status"),
        unet_overlay_path=unet_overlay_path,
        unet_mask_path=unet_mask_path,
        unet_foreground_coverage=record.get("unet_foreground_coverage"),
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
AUTH_REQUIRED = os.environ.get("MARINESCANAI_AUTH_REQUIRED", "false").strip().casefold() in {
    "1",
    "true",
    "yes",
    "on",
}
REVIEWER_IDENTITY = "local-user"
if AUTH_REQUIRED:
    try:
        auth_settings = st.secrets.get("auth")
    except Exception:
        auth_settings = None
    allowed_reviewer_emails = {
        value.strip().casefold()
        for value in os.environ.get("MARINESCANAI_ALLOWED_EMAILS", "").split(",")
        if value.strip()
    }
    if not auth_settings:
        st.error("Sign-in is required, but the OpenID Connect [auth] settings are not configured.")
        st.stop()
    if not allowed_reviewer_emails:
        st.error("Sign-in is required, but MARINESCANAI_ALLOWED_EMAILS has no permitted reviewers.")
        st.stop()
    if not st.user.is_logged_in:
        st.title("Sign in to MarineScanAI")
        st.caption("Access is limited to reviewers on the configured email allowlist.")
        if st.button("Sign in with your organization", type="primary"):
            st.login()
        st.stop()
    REVIEWER_IDENTITY = str(getattr(st.user, "email", "") or "").strip().casefold()
    if not REVIEWER_IDENTITY or REVIEWER_IDENTITY not in allowed_reviewer_emails:
        st.error("This account is not authorized to access MarineScanAI.")
        st.stop()

st.session_state.setdefault("presentation_mode", False)
presentation_mode = bool(st.session_state["presentation_mode"])
dark_mode = False
apply_matplotlib_theme(dark_mode)
st.html(theme_css(dark_mode=dark_mode, presentation_mode=presentation_mode))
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


@st.cache_resource(max_entries=2)
def load_shipwreck_segmenter(
    checkpoint_path: str,
    checkpoint_size: int,
    checkpoint_mtime_ns: int,
    device_name: str,
):
    return load_segmentation_checkpoint(
        Path(checkpoint_path),
        torch.device(device_name),
    )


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
        st.markdown(
            "<div class='marine-page-eyebrow'>MarineScanAI · Sonar intelligence</div>",
            unsafe_allow_html=True,
        )
        st.title(title, icon=":material/waves:")
        st.caption(subtitle)


def model_review_reasons(record: dict, mse_threshold: float | None) -> list[str]:
    stored_reasons = record.get("reasons")
    if stored_reasons is None:
        stored_reasons = record.get("review_reasons")
    if stored_reasons is not None:
        return [str(reason) for reason in stored_reasons]

    category = record.get("category", record.get("review_category"))
    if category == "Processing Failed":
        failure_details = [
            f"{label}: {record[key]}"
            for key, label in (
                ("yolo_error", "YOLO inference failed"),
                ("detection_error", "YOLO inference failed"),
                ("autoencoder_error", "Autoencoder inference failed"),
                ("output_error", "Saving model outputs failed"),
                ("persistence_error", "Saving the scan record failed"),
            )
            if record.get(key)
        ]
        return failure_details or [
            "Processing failed; the saved history record does not include the specific failure detail."
        ]

    detections = record.get("detections") or []
    confidence_scores = [
        float(detection["confidence"])
        for detection in detections
        if isinstance(detection.get("confidence"), (int, float))
    ]
    _, reasons = review_category(
        int(record.get("detection_count") or len(detections)),
        record.get("mse"),
        mse_threshold,
        confidence_scores,
    )
    return reasons


def render_model_evidence(
    record: dict,
    *,
    yolo_confidence_threshold: float | None,
    mse_threshold: float | None,
) -> None:
    detections = record.get("detections") or []
    detection_count = record.get("detection_count")
    selected_models = record.get("selected_models") or []
    detector_name = (
        "sonar_yolo"
        if record.get("modality", "Sonar") == SONAR
        else "camera_yolo"
    )
    detector_status = (record.get("model_status") or {}).get(detector_name)
    detector_selected = (
        detector_name in selected_models
        if selected_models
        else detector_status == "Processed"
    )
    if detection_count is None and detector_selected:
        detection_count = len(detections)
    if not detector_selected:
        detection_count = "Not selected"
    elif detector_status and detector_status != "Processed":
        detection_count = "Unavailable"
    category = record.get("category", record.get("review_category", "Unavailable"))

    with st.container(border=True):
        st.markdown("#### AI evidence")
        st.caption(
            "Model outputs and rule-based triggers are evidence only. "
            "They do not determine or recommend a human decision."
        )

        evidence_columns = st.columns(4, gap="small")
        evidence_values = (
            (
                "Detector confidence threshold",
                f"{yolo_confidence_threshold:.2f}"
                if yolo_confidence_threshold is not None
                else "Unavailable",
            ),
            (            "Detector output count", str(detection_count)),
            (
                "Reconstruction MSE (sonar only)",
                f"{record['mse']:.10f}" if record.get("mse") is not None else "Unavailable",
            ),
            (
                "Provisional sonar MSE threshold",
                f"{mse_threshold:.10f}" if mse_threshold is not None else "Unavailable",
            ),
        )
        for column, (label, value) in zip(evidence_columns, evidence_values):
            with column:
                st.metric(label, value)

        if record.get("modality", "Sonar") == "Sonar":
            st.caption(
                f"Low-confidence review trigger: sonar YOLO confidence below "
                f"{LOW_CONFIDENCE_CUTOFF:.2f}."
            )
        if detections:
            st.dataframe(
                [
                    {
                        "Class": str(detection.get("class_name") or "unknown").replace("_", " "),
                        "YOLO confidence": f"{float(detection['confidence']):.4f}",
                    }
                    for detection in detections
                ],
                hide_index=True,
                width="stretch",
                alt="Applicable detector classes and confidence scores for this scan.",
            )
        elif record.get("yolo_error") or record.get("detection_error"):
            error = record.get("yolo_error") or record.get("detection_error")
            st.error(f"Detector evidence unavailable: {error}")
        else:
            st.info("The applicable detector returned no detections at the configured confidence threshold.")

        if record.get("autoencoder_error"):
            st.error(f"Autoencoder evidence unavailable: {record['autoencoder_error']}")

        st.markdown(f"**Rule-based category:** {category}")
        st.markdown("**Exact review triggers**")
        reasons = model_review_reasons(record, mse_threshold)
        if reasons:
            for reason in reasons:
                st.markdown(f"- {reason}")
        else:
            st.info("No rule-based trigger details are available for this record.")


def sync_review_state(
    saved_scan: dict,
    *,
    source_page: str,
) -> None:
    scan_id = saved_scan["id"]
    review_status = saved_scan["review_status"]
    reviewer_notes = saved_scan["reviewer_notes"]
    batches = list(st.session_state.get("inspection_batches", {}).values())
    active_batch = st.session_state.get("inspection_batch")
    if active_batch is not None and all(active_batch is not batch for batch in batches):
        batches.append(active_batch)

    for batch in batches:
        for record in batch.get("records", []):
            if record.get("scan_id") != scan_id:
                continue
            record["review_status"] = review_status
            record["review_notes"] = reviewer_notes
            if source_page != "queue":
                status_key = f"review_status_{record['item_id']}"
                notes_key = f"review_notes_{record['item_id']}"
                if status_key in st.session_state:
                    st.session_state[status_key] = review_status
                if notes_key in st.session_state:
                    st.session_state[notes_key] = reviewer_notes

    analysis = st.session_state.get("sonar_analysis")
    if analysis and analysis.get("scan_id") == scan_id:
        analysis["review_status"] = review_status
        analysis["review_notes"] = reviewer_notes

    if source_page != "history":
        status_key = f"history_status_{scan_id}"
        notes_key = f"history_notes_{scan_id}"
        if status_key in st.session_state:
            st.session_state[status_key] = review_status
        if notes_key in st.session_state:
            st.session_state[notes_key] = reviewer_notes
    if source_page != "queue":
        status_key = f"review_status_history_{scan_id}"
        notes_key = f"review_notes_history_{scan_id}"
        if status_key in st.session_state:
            st.session_state[status_key] = review_status
        if notes_key in st.session_state:
            st.session_state[notes_key] = reviewer_notes
    if source_page != "single":
        status_key = f"single_review_status_{scan_id}"
        notes_key = f"single_review_notes_{scan_id}"
        if status_key in st.session_state:
            st.session_state[status_key] = review_status
        if notes_key in st.session_state:
            st.session_state[notes_key] = reviewer_notes


def load_model_results() -> tuple[dict, dict]:
    return load_evaluation(str(YOLO_EVALUATION_PATH)), load_evaluation(str(AUTOENCODER_EVALUATION_PATH))


def checkpoint_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as checkpoint:
        for chunk in iter(lambda: checkpoint.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


@st.cache_resource(max_entries=1)
def _load_cached_modality_classifier(
    checkpoint_path: str,
    file_size: int,
    modified_ns: int,
    device_name: str,
):
    del file_size, modified_ns
    return load_modality_classifier(
        Path(checkpoint_path),
        torch.device(device_name),
    )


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
        classifier = None
        classifier_error = None
        try:
            checkpoint_stat = MODALITY_CLASSIFIER_CHECKPOINT_PATH.stat()
            classifier = _load_cached_modality_classifier(
                str(MODALITY_CLASSIFIER_CHECKPOINT_PATH),
                checkpoint_stat.st_size,
                checkpoint_stat.st_mtime_ns,
                str(DEVICE),
            )
        except (OSError, RuntimeError, ValueError) as exc:
            classifier_error = str(exc)
        records = []
        for item in staged["items"]:
            classification = {
                "predicted_modality": UNKNOWN_MODALITY,
                "modality_confidence": None,
                "modality_scores": {},
                "classification_status": "Failed" if classifier_error else "Uncertain",
            }
            image_error = classifier_error
            if classifier is not None:
                try:
                    image = load_staged_image(Path(item["path"]))
                    model, confidence_threshold, temperature = classifier
                    classification = predict_image_modality(
                        image,
                        model,
                        DEVICE,
                        confidence_threshold=confidence_threshold,
                        temperature=temperature,
                    )
                    image_error = None
                except (OSError, RuntimeError, ValueError) as exc:
                    image_error = str(exc)
                    classification["classification_status"] = "Failed"
            predicted_modality = classification["predicted_modality"]
            selected_modality = (
                predicted_modality
                if predicted_modality in {SONAR, UNDERWATER_CAMERA}
                else UNKNOWN_MODALITY
            )
            records.append(
                {
                    **item,
                    "item_id": uuid.uuid4().hex,
                    "processing_status": "Pending",
                    "predicted_modality": predicted_modality,
                    "modality_confidence": classification["modality_confidence"],
                    "modality_scores": classification["modality_scores"],
                    "classification_status": classification["classification_status"],
                    "classification_error": image_error,
                    "modality": selected_modality,
                    "modality_override": False,
                    "selected_models": list(models_for_modality(selected_modality)),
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
                    "camera_errors": {},
                    "camera_outputs": {},
                    "model_status": {
                        "modality_classifier": classification["classification_status"]
                    },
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
                "yolo_sha256": (
                    checkpoint_sha256(YOLO_CHECKPOINT_PATH)
                    if YOLO_CHECKPOINT_PATH.is_file()
                    else "unavailable"
                ),
                "autoencoder_sha256": (
                    checkpoint_sha256(AUTOENCODER_CHECKPOINT_PATH)
                    if AUTOENCODER_CHECKPOINT_PATH.is_file()
                    else "unavailable"
                ),
                "shipwreck_unet_sha256": (
                    checkpoint_sha256(SHIPWRECK_SEGMENTATION_CHECKPOINT_PATH)
                    if SHIPWRECK_SEGMENTATION_CHECKPOINT_PATH.is_file()
                    else "unavailable"
                ),
                "camera_yolo_sha256": _checkpoint_hash_or_unavailable(
                    ROOT / "models" / "seaclear_camera_yolo.pt"
                ),
                "modality_classifier_sha256": _checkpoint_hash_or_unavailable(
                    MODALITY_CLASSIFIER_CHECKPOINT_PATH
                ),
                "deeplabv3_sha256": _checkpoint_hash_or_unavailable(
                    ROOT / "models" / "camera_deeplabv3.pth"
                ),
                "resnet18_sha256": _checkpoint_hash_or_unavailable(
                    ROOT / "models" / "camera_resnet18.pth"
                ),
                "efficientnet_b0_sha256": _checkpoint_hash_or_unavailable(
                    ROOT / "models" / "camera_efficientnet_b0.pth"
                ),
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
    camera_result: dict | None,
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
    if camera_result is not None:
        camera_outputs = {
            "model_status": camera_result["model_status"],
            "model_errors": camera_result["model_errors"],
            "classifications": camera_result["classifications"],
            "segmentation_coverage": camera_result.get("segmentation_coverage", {}),
        }
        record["camera_outputs"] = camera_outputs
        record["camera_errors"] = camera_result["model_errors"]
        if "camera_yolo" in record.get("selected_models", []):
            record["detections"] = camera_result["detections"]
            record["confidence_scores"] = [
                float(detection["confidence"])
                for detection in camera_result["detections"]
            ]
            record["detection_count"] = len(camera_result["detections"])
        if (
            "camera_yolo" in record.get("selected_models", [])
            and camera_result.get("annotated") is not None
        ):
            annotated_path = workspace / f"{item_id}_camera_annotated.png"
            camera_result["annotated"].save(annotated_path, format="PNG")
            record["annotated_path"] = str(annotated_path)
            record["camera_annotated_path"] = str(annotated_path)
        if camera_result.get("segmentation") is not None:
            segmentation_path = workspace / f"{item_id}_camera_segmentation.png"
            camera_result["segmentation"].save(segmentation_path, format="PNG")
            record["camera_segmentation_path"] = str(segmentation_path)


def _checkpoint_hash_or_unavailable(path: Path) -> str:
    return checkpoint_sha256(path) if path.is_file() else "unavailable"


def process_batch_chunk(batch: dict, confidence: float, limit: int = BATCH_CHUNK_SIZE) -> None:
    pending = [record for record in batch["records"] if record["processing_status"] == "Pending"]
    for record in pending[:limit]:
        modality = record.get("modality", "Not selected")
        applicable_models = models_for_modality(modality)
        if not applicable_models:
            raise ValueError(
                f"Confirm Sonar or Underwater camera for {record['filename']} before processing."
            )
        selected_models = validate_selected_models(
            modality,
            record.get("selected_models") or [],
        )
        record["model_status"] = {
            model_name: (
                "Pending"
                if model_name in selected_models
                else "Not selected by operator"
                if model_name in applicable_models
                else f"Not applicable for {modality}"
            )
            for model_name in ALL_BATCH_MODELS
        }
        record["model_status"]["modality_classifier"] = record.get(
            "classification_status",
            "Uncertain",
        )
        record["model_status"]["shipwreck_unet"] = (
            "Not run in batch: separate task-specific workflow"
        )
        if modality == "Sonar":
            record["model_status"]["camera_yolo"] = f"Not applicable for {modality}"
            record["model_status"]["deeplabv3"] = f"Not applicable for {modality}"
            record["model_status"]["resnet18"] = f"Not applicable for {modality}"
            record["model_status"]["efficientnet_b0"] = f"Not applicable for {modality}"
        else:
            record["model_status"]["sonar_yolo"] = f"Not applicable for {modality}"
            record["model_status"]["autoencoder"] = f"Not applicable for {modality}"
        detection_result = None
        auto_result = None
        camera_result = None
        try:
            image = load_staged_image(Path(record["path"]))
        except Exception as exc:
            for model_name in selected_models:
                record["model_status"][model_name] = "Failed"
            record["yolo_error"] = (
                f"Image load failed: {exc}"
                if "sonar_yolo" in selected_models
                else None
            )
            record["autoencoder_error"] = (
                f"Image load failed: {exc}"
                if "autoencoder" in selected_models
                else None
            )
            record["camera_errors"] = (
                {"image": f"Image load failed: {exc}"}
                if modality == "Underwater camera"
                else {}
            )
        else:
            if modality == "Sonar":
                if "sonar_yolo" in selected_models:
                    try:
                        detection_result = run_yolo_detection(image, yolo_model, confidence, DEVICE)
                        record["model_status"]["sonar_yolo"] = "Processed"
                    except Exception as exc:
                        record["yolo_error"] = str(exc)
                        record["model_status"]["sonar_yolo"] = "Failed"
                if "autoencoder" in selected_models:
                    try:
                        auto_result = run_autoencoder_analysis(image, autoencoder, DEVICE)
                        record["model_status"]["autoencoder"] = "Processed"
                    except Exception as exc:
                        record["autoencoder_error"] = str(exc)
                        record["model_status"]["autoencoder"] = "Failed"
            else:
                camera_result = run_camera_models(
                    image,
                    device=DEVICE,
                    confidence=confidence,
                    selected_models=selected_models,
                )
                record["model_status"].update(camera_result["model_status"])
                record["camera_errors"] = camera_result["model_errors"]

        if any(
            result is not None
            for result in (detection_result, auto_result, camera_result)
        ):
            try:
                _write_batch_outputs(
                    record,
                    detection_result,
                    auto_result,
                    camera_result,
                    Path(batch["workspace"]),
                )
            except Exception as exc:
                record["output_error"] = str(exc)
        if modality == SONAR and set(selected_models) == set(models_for_modality(SONAR)):
            category, reasons = review_category(
                record["detection_count"] or 0,
                record["mse"],
                batch["threshold"],
                record["confidence_scores"],
                yolo_error=record["yolo_error"],
                autoencoder_error=record["autoencoder_error"],
                low_confidence_cutoff=LOW_CONFIDENCE_CUTOFF,
            )
        else:
            successful_models = [
                name
                for name, status in record["model_status"].items()
                if name in selected_models and status == "Processed"
            ]
            category = "Review" if successful_models else "Processing Failed"
            reasons = (
                [
                    "Selected model outputs are independent evidence only; human review is required."
                ]
                if successful_models
                else ["No selected model completed successfully."]
            )
            reasons.extend(
                f"{model_name} failed: {record['model_status'].get(model_name)}"
                for model_name in selected_models
                if record["model_status"].get(model_name) == "Failed"
            )
        if record["output_error"]:
            category = "Processing Failed"
            reasons.append(f"Could not save one or more result outputs: {record['output_error']}")
        record["category"] = category
        record["reasons"] = reasons
        record["processing_status"] = (
            "Failed"
            if category == "Processing Failed"
            or (record["output_error"] and all(
                status != "Processed" for status in record["model_status"].values()
            ))
            else "Processed"
        )
        try:
            if "review_project_id" not in batch:
                batch["review_project_id"] = ensure_review_project_id()
            saved_scan = save_scan_record(
                record,
                project_id=batch["review_project_id"],
                confidence=confidence,
                threshold=batch["threshold"] if modality == "Sonar" else None,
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


def _safe_csv_cell(value: Any) -> Any:
    if isinstance(value, str) and value.startswith(("=", "+", "-", "@", "\t", "\r")):
        return "'" + value
    return value


def batch_csv_bytes(records: list[dict], batch: dict | None = None) -> bytes:
    output = io.StringIO(newline="")
    columns = (
        "filename",
        "sha256",
        "scan_id",
        "predicted_modality",
        "modality_confidence",
        "modality",
        "modality_override",
        "selected_models",
        "processing_status",
        "model_status",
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
    active_batch = batch if batch is not None else st.session_state.get("inspection_batch") or {}
    for record in records:
        writer.writerow(
            {
                "filename": _safe_csv_cell(record["filename"]),
                "sha256": record["sha256"],
                "scan_id": record.get("scan_id"),
                "predicted_modality": record.get("predicted_modality"),
                "modality_confidence": record.get("modality_confidence"),
                "modality": record.get("modality", "Not selected"),
                "modality_override": record.get("modality_override", False),
                "selected_models": json.dumps(record.get("selected_models") or []),
                "processing_status": record["processing_status"],
                "model_status": json.dumps(record.get("model_status") or {}),
                "category": record["category"],
                "detection_count": record["detection_count"],
                "confidence_scores": json.dumps(record["confidence_scores"]),
                "reconstruction_mse": record["mse"],
                "provisional_threshold": active_batch.get("threshold"),
                "review_status": record["review_status"],
                "review_notes": _safe_csv_cell(record["review_notes"]),
                "reasons": json.dumps(record["reasons"]),
                "yolo_error": _safe_csv_cell(record["yolo_error"]),
                "autoencoder_error": _safe_csv_cell(record["autoencoder_error"]),
                "output_error": _safe_csv_cell(record["output_error"]),
                "persistence_error": _safe_csv_cell(record.get("persistence_error")),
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
                    "predicted_modality",
                    "modality_confidence",
                    "modality",
                    "modality_override",
                    "selected_models",
                    "model_status",
                    "camera_outputs",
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
                    ("shipwreck_unet_overlay.png", "unet_overlay_path"),
                    ("shipwreck_unet_mask.png", "unet_mask_path"),
                    ("camera_annotated_detection.png", "camera_annotated_path"),
                    ("camera_segmentation_overlay.png", "camera_segmentation_path"),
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


def render_camera_batch_outputs(record: dict) -> None:
    outputs = record.get("camera_outputs") or {}
    detections = record.get("detections") or []
    annotation = batch_record_image(record, "camera_annotated_path")
    if annotation is None:
        annotation = batch_record_image(record, "annotated_path")
    original = batch_record_image(record, "original_path")
    if detections and original is not None:
        annotation = np.asarray(
            draw_camera_detection_overlay(Image.fromarray(original), detections)
        ).copy()
    if detections:
        st.caption("Camera detection colors: debris coral · animal green · plant teal · ROV blue · unknown gold.")
    if annotation is not None:
        st.image(
            annotation,
            caption="Camera YOLO detections",
            width="stretch",
            alt=f"Camera YOLO detections for {record['filename']}",
        )
    if detections:
        st.dataframe(
            [
                {
                    "Class": detection.get("class_name", "unknown"),
                    "Score": f"{float(detection['confidence']):.4f}",
                }
                for detection in detections
            ],
            hide_index=True,
            width="stretch",
            alt="Camera YOLO detections and scores.",
        )
    elif outputs.get("model_status", {}).get("camera_yolo") == "Processed":
        st.info("Camera YOLO returned no detections at the configured confidence.")

    segmentation = batch_record_image(record, "camera_segmentation_path")
    if segmentation is not None:
        coverage = outputs.get("segmentation_coverage") or {}
        if coverage:
            foreground_coverage = sum(
                float(value)
                for name, value in coverage.items()
                if name.casefold() != "background"
            )
            if foreground_coverage <= 0.05:
                st.warning(
                    "DeepLabV3+ predicted background for nearly every pixel, so no foreground mask is visible. "
                    "This is a model miss, not evidence that the image contains no debris."
                )
            else:
                comparison = draw_detection_reference_boxes(
                    Image.fromarray(segmentation),
                    detections,
                )
                st.image(
                    comparison,
                    caption="DeepLabV3+ mask with YOLO boxes for comparison",
                    width="stretch",
                    alt=f"DeepLabV3+ mask and YOLO detection boxes for {record['filename']}",
                )
            st.caption(
                "Coral/green/teal fill shows DeepLab pixel groups; blue outlines show independent YOLO detections. "
                "The models can disagree and do not share a mask."
            )
            st.caption(
                "This experimental model has weak held-out debris segmentation scores; use the mask as a review aid only."
            )
            st.dataframe(
                [
                    {"Class": name, "Predicted pixel coverage": f"{float(value):.1f}%"}
                    for name, value in coverage.items()
                ],
                hide_index=True,
                width="stretch",
                alt="DeepLabV3+ predicted class pixel coverage.",
            )
        else:
            comparison = draw_detection_reference_boxes(Image.fromarray(segmentation), detections)
            st.image(comparison, caption="DeepLabV3+ mask with YOLO boxes for comparison", width="stretch")

    classifications = outputs.get("classifications") or {}
    if classifications:
        st.dataframe(
            [
                {
                    "Classifier": name,
                    "Top supergroup": result["class_name"],
                    "Score (not calibrated)": f"{float(result['score']):.4f}",
                }
                for name, result in classifications.items()
            ],
            hide_index=True,
            width="stretch",
            alt="Camera classification outputs from available classifiers.",
        )
    for model_name, error in (outputs.get("model_errors") or {}).items():
        st.error(f"{model_name} failed: {error}")


def history_scan_to_queue_record(scan: dict) -> dict:
    detections = scan.get("detections") or []
    model_status = scan.get("model_status") or {}
    selected_models = scan.get("selected_models") or [
        name
        for name, status in model_status.items()
        if status == "Processed" and name in ALL_BATCH_MODELS
    ]
    if not model_status:
        if scan.get("modality", "Sonar") == "Sonar":
            model_status = {
                "sonar_yolo": "Processed" if scan.get("annotated_path") else "Not run",
                "autoencoder": (
                    "Processed" if scan.get("reconstruction_path") else "Not run"
                ),
                "shipwreck_unet": (
                    "Processed" if scan.get("unet_overlay_path") else "Not run"
                ),
            }
        else:
            model_status = (scan.get("camera_outputs") or {}).get("model_status", {})
    if not selected_models and scan.get("modality", "Sonar") == SONAR:
        if scan.get("annotated_path"):
            selected_models.append("sonar_yolo")
        if scan.get("reconstruction_path"):
            selected_models.append("autoencoder")
    if not selected_models and scan.get("modality") == UNDERWATER_CAMERA:
        selected_models = [
            name
            for name, status in model_status.items()
            if status == "Processed" and name in models_for_modality(UNDERWATER_CAMERA)
        ]
    return {
        "item_id": f"history_{scan['id']}",
        "scan_id": scan["id"],
        "filename": scan["filename"],
        "modality": scan.get("modality", "Sonar"),
        "predicted_modality": scan.get("predicted_modality", UNKNOWN_MODALITY),
        "modality_confidence": scan.get("modality_confidence"),
        "modality_override": bool(scan.get("modality_override", False)),
        "selected_models": selected_models,
        "path": scan.get("original_path"),
        "annotated_path": scan.get("annotated_path"),
        "camera_annotated_path": scan.get("camera_annotated_path"),
        "camera_segmentation_path": scan.get("camera_segmentation_path"),
        "reconstruction_path": scan.get("reconstruction_path"),
        "unet_overlay_path": scan.get("unet_overlay_path"),
        "unet_mask_path": scan.get("unet_mask_path"),
        "unet_foreground_coverage": scan.get("unet_foreground_coverage"),
        "error_path": scan.get("error_map_path"),
        "model_status": model_status,
        "classification_status": model_status.get("modality_classifier", "Not recorded"),
        "classification_error": scan.get("classification_error"),
        "camera_outputs": scan.get("camera_outputs") or {},
        "detections": detections,
        "confidence_scores": [
            float(detection["confidence"])
            for detection in detections
            if isinstance(detection.get("confidence"), (int, float))
        ],
        "detection_count": scan.get("detection_count") or 0,
        "mse": scan.get("mse"),
        "mse_threshold": scan.get("mse_threshold"),
        "yolo_confidence_threshold": scan.get("yolo_conf"),
        "category": scan.get("review_category", "Processing Failed"),
        "processing_status": (
            "Failed"
            if scan.get("review_category") == "Processing Failed"
            else "Processed"
        ),
        "review_status": scan.get("review_status", "Unreviewed"),
        "review_notes": scan.get("reviewer_notes") or "",
        "yolo_error": None,
        "autoencoder_error": None,
        "camera_errors": {},
        "persistence_error": None,
    }


def get_selected_queue_image_context() -> tuple[np.ndarray | None, str, str, str | None]:
    """Return the active Inspection Queue or History scan image without requiring re-upload."""
    history_scan_id = st.session_state.get("queue_history_scan_id")
    if history_scan_id:
        try:
            history_scan = review_database.get_scan(history_scan_id)
        except (OSError, sqlite3.Error, ValueError):
            history_scan = None
        if history_scan:
            record = history_scan_to_queue_record(history_scan)
            img = batch_record_image(record, "path")
            if img is not None:
                return img, record["filename"], record["item_id"], record.get("modality", "Sonar")

    batches = st.session_state.get("inspection_batches", {})
    active_batch_id = st.session_state.get("active_batch_id")
    batch = batches.get(active_batch_id) if active_batch_id else None
    if not batch:
        return None, "", "", None

    records = batch.get("records") or []
    selected_id = st.session_state.get("queue_selected_item")
    record = next((row for row in records if row["item_id"] == selected_id), None)
    if record is None and records:
        record = records[0]
    if record is None:
        return None, "", "", None

    img = batch_record_image(record, "path")
    if img is None:
        return None, record["filename"], record["item_id"], record.get("modality")
    return img, record["filename"], record["item_id"], record.get("modality")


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
    with st.container(key="marine-sidebar-brand"):
        st.image(
            ROOT / "assets" / "marinescanai_logo.png",
            width=210,
            caption="SIDE-SCAN SONAR · HUMAN-LED REVIEW",
        )
    st.markdown("---")
    if AUTH_REQUIRED:
        st.caption(f"Signed in as {REVIEWER_IDENTITY}")
        if st.button("Sign out", key="sign_out_reviewer", width="stretch"):
            st.logout()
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
        "Dashboard": ("Dashboard", "space_dashboard"),
        "Batch Analysis": ("Batch analysis", "radar"),
        "Inspection Queue": ("Inspection queue", "fact_check"),
        "Shipwreck Segmentation": ("Experimental shipwreck segmentation", "polyline"),
        "Camera Inspection": ("Underwater camera models", "photo_camera"),
        "Sensor Fusion": ("Sensor pair comparison", "sensors"),
        "3D Bathymetry Twin": ("NOAA bathymetry viewer", "terrain"),
        "Inspection History": ("Inspection history", "history"),
        "Detection Analytics": ("Detection analytics", "query_stats"),
        "Model Evaluation": ("Model evaluation", "monitoring"),
        "Settings / Project Information": ("Project information", "info"),
    }

    def render_navigation_button(page: str) -> None:
        page_key = page.lower().replace(" / ", "_").replace(" ", "_")
        st.button(
            page_labels[page][0],
            key=f"nav_{page_key}",
            type="primary" if st.session_state["navigation_page"] == page else "secondary",
            icon=f":material/{page_labels[page][1]}:",
            width="stretch",
            on_click=navigate_to_page,
            args=(page,),
        )

    if "Dashboard" in visible_pages:
        render_navigation_button("Dashboard")
    with st.container(border=True, key="nav-batch-group"):
        st.caption("Survey workspace")
        for page in ("Batch Analysis", "Inspection Queue"):
            if page in visible_pages:
                render_navigation_button(page)
        other_pages = (
            "Shipwreck Segmentation",
            "Camera Inspection",
            "Sensor Fusion",
            "3D Bathymetry Twin",
        )
        if any(page in visible_pages for page in other_pages):
            with st.expander("Other", expanded=False):
                for page in other_pages:
                    if page in visible_pages:
                        render_navigation_button(page)

    navigation_groups = (
        ("nav-analytics-group", "Records and insights", ("Inspection History", "Detection Analytics", "Model Evaluation")),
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
    try:
        dashboard_project_id = ensure_review_project_id()
        dashboard_stats = review_database.get_project_stats(dashboard_project_id)
        dashboard_recent = review_database.list_scans(dashboard_project_id, limit=5)
        dashboard_db_error = None
    except (OSError, sqlite3.Error) as exc:
        dashboard_stats = {"total_scans": 0, "reviewed": 0, "flagged": 0, "by_class": {}}
        dashboard_recent = []
        dashboard_db_error = str(exc)

    with st.container(border=True, key="marine-dashboard-hero"):
        hero_copy, sonar_visual = st.columns(
            [1.08, 0.92], gap="large", vertical_alignment="center"
        )
        with hero_copy:
            st.markdown(
                "<div class='marine-page-eyebrow'>Marine survey intelligence / Human-led review</div>",
                unsafe_allow_html=True,
            )
            st.title("See more in every sonar pass")
            st.write(
                "Bring survey imagery into one clear workspace. Compare model evidence, "
                "prioritize what needs attention, and keep every final decision with your team."
            )
            st.button(
                "Start a survey review",
                type="primary",
                icon=":material/upload_file:",
                on_click=navigate_to_batch_analysis,
                width="content",
            )
            with st.container(horizontal=True, gap="small"):
                st.badge("Sonar screening", icon=":material/radar:", color="blue")
                st.badge("Human review", icon=":material/fact_check:", color="green")
        with sonar_visual:
            st.markdown(
                """
                <div class="marine-sonar-art" role="img"
                     aria-label="Illustrative sonar sweep with range rings and a highlighted return; this is not live sensor data.">
                  <div class="marine-sonar-art-heading">SONAR FIELD <span>/</span> ILLUSTRATIVE</div>
                  <div class="marine-sonar-art-return"><span></span></div>
                  <div class="marine-sonar-art-footer"><span>RANGE RETURN</span><b>REVIEW</b></div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    if dashboard_db_error:
        st.warning(f"Survey summary is unavailable: {dashboard_db_error}")

    pending_decisions = max(
        int(dashboard_stats["total_scans"]) - int(dashboard_stats["reviewed"]),
        0,
    )
    detection_total = sum(int(value) for value in dashboard_stats["by_class"].values())
    with st.container(key="marine-dashboard-metrics"):
        stat_columns = st.columns(4, gap="medium")
        dashboard_metrics = (
            ("Images", dashboard_stats["total_scans"], "Persisted scans in this workspace"),
            ("Awaiting", pending_decisions, "Scans without a saved human decision"),
            ("Priority", dashboard_stats["flagged"], "Rule-based cues that help focus review"),
            ("Detections", detection_total, "Objects recorded across saved scans"),
        )
        for column, (label, value, help_text) in zip(stat_columns, dashboard_metrics):
            with column:
                st.metric(label, f"{int(value):,}", help=help_text)

    st.subheader("A simple path from survey to decision")
    workflow_columns = st.columns(3, gap="medium")
    workflow = (
        ("01", "Stage imagery", "Upload one image, a survey folder, or a ZIP archive.", "Batch analysis", "upload_file", navigate_to_batch_analysis),
        ("02", "Focus the review", "Open model evidence, compare outputs, and inspect priority signals.", "Inspection queue", "fact_check", lambda: navigate_to_page("Inspection Queue")),
        ("03", "Keep the record", "Save a human decision with notes and a traceable review history.", "Inspection history", "history", lambda: navigate_to_page("Inspection History")),
    )
    for column, (step, title, description, action, icon, callback) in zip(workflow_columns, workflow):
        with column:
            with st.container(border=True, key=f"marine-workflow-{step}"):
                st.caption(f"SURVEY WORKFLOW / {step}")
                st.markdown(f"#### :material/{icon}: {title}")
                st.caption(description)
                st.button(
                    action,
                    key=f"dashboard_workflow_{step}",
                    on_click=callback,
                    width="stretch",
                )

    st.subheader("Recent survey activity")
    if dashboard_recent:
        st.dataframe(
            [
                {
                    "Image": scan["filename"],
                    "Modality": scan.get("modality") or "Not recorded",
                    "Priority": scan.get("review_category") or "Not recorded",
                    "Decision": scan.get("review_status") or "Unreviewed",
                    "Scanned": str(scan.get("scanned_at") or "")[:16].replace("T", " "),
                }
                for scan in dashboard_recent
            ],
            hide_index=True,
            width="stretch",
            alt="Five most recent scans with their modality, priority, human decision, and scan time.",
        )
    else:
        st.caption("Your survey activity will appear here after the first batch is processed.")

elif selected_page == "Batch Analysis":
    page_heading(
        "Batch Analysis",
        "Create independent sonar batches, run model analyses, and switch between their queues.",
    )
    st.info(
        "Images and generated outputs are staged temporarily for this session. "
        "Processed scan results and reviewer decisions are saved in the local database. "
        f"Limits: {MAX_BATCH_IMAGES:,} images, {MAX_BATCH_UPLOAD_BYTES // (1024 * 1024)} MiB total upload size, "
        f"and {MAX_IMAGE_BYTES // (1024 * 1024)} MiB per image.",
        icon=":material/info:",
    )
    upload_generation = st.session_state.setdefault("batch_upload_generation", 0)
    upload_columns = st.columns(3, gap="medium", vertical_alignment="top")
    with upload_columns[0]:
        with st.container(border=True, key="marine-upload-folder"):
            st.markdown("### :material/folder_open: Sonar image folder")
            folder_uploads = st.file_uploader(
                "Upload a folder",
                type=SUPPORTED_IMAGE_TYPES,
                accept_multiple_files="directory",
                help="Choose a folder containing sonar or underwater camera images.",
                key=f"batch_folder_uploads_{upload_generation}",
                label_visibility="collapsed",
            )
            st.caption("Image formats · BMP, JPG, PNG, TIF")
    with upload_columns[1]:
        with st.container(border=True, key="marine-upload-archive"):
            st.markdown("### :material/folder_zip: ZIP archives")
            archive_uploads = st.file_uploader(
                "Upload ZIP archives",
                type=["zip"],
                accept_multiple_files=True,
                help="Upload one or more ZIP archives of scan images.",
                key=f"batch_archive_uploads_{upload_generation}",
                label_visibility="collapsed",
            )
            st.caption("ZIP archives · expanded contents are checked against batch limits")
    with upload_columns[2]:
        with st.container(border=True, key="marine-upload-single"):
            st.markdown("### :material/image: Upload one sonar image")
            image_upload = st.file_uploader(
                "Choose an image",
                type=SUPPORTED_IMAGE_TYPES,
                accept_multiple_files=False,
                help="Upload one sonar or underwater camera image.",
                key=f"batch_image_upload_{upload_generation}",
                label_visibility="collapsed",
            )
            st.caption("Image formats · BMP, JPG, PNG, TIF")

    upload_objects = [
        *list(folder_uploads or []),
        *list(archive_uploads or []),
        *([image_upload] if image_upload is not None else []),
    ]
    upload_size = sum(
        int(getattr(upload, "size", 0) or 0) for upload in upload_objects
    )
    if upload_size > MAX_BATCH_UPLOAD_BYTES:
        uploaded_sources = []
        st.error(
            f"Selected uploads exceed the "
            f"{MAX_BATCH_UPLOAD_BYTES // (1024 * 1024)} MiB total upload limit."
        )
    else:
        uploaded_sources = [
            (upload.name, upload.getvalue()) for upload in upload_objects
        ]

    with st.container(border=True, key="marine-confidence-setting"):
        st.markdown("#### :material/verified_user: Detector confidence threshold for this batch")
        batch_confidence = st.slider(
            "Detector confidence threshold for this batch",
            min_value=0.05,
            max_value=0.95,
            value=DEFAULT_YOLO_CONFIDENCE,
            step=0.05,
            key="batch_confidence",
            label_visibility="collapsed",
        )
    batch_threshold_default = (
        float(default_threshold) if default_threshold is not None else 0.0
    )
    with st.container(border=True, key="marine-threshold-setting"):
        st.markdown("#### :material/settings: Provisional MSE review threshold for this batch")
        threshold_columns = st.columns([10, 1], vertical_alignment="center")
        with threshold_columns[0]:
            batch_threshold = st.number_input(
                "Provisional sonar MSE review threshold for this batch",
                min_value=0.0,
                max_value=1.0,
                value=batch_threshold_default,
                step=0.0005,
                format="%.10f",
                help=(
                    "Used only for sonar images. This remains a provisional review cutoff, not an anomaly classifier."
                    if default_threshold is not None
                    else "Used only for sonar images. No saved default is available; enter a provisional cutoff manually."
                ),
                key="batch_threshold",
                label_visibility="collapsed",
            )
        with threshold_columns[1]:
            st.caption("MSE")
    if default_threshold is None:
        st.warning(
            "The sonar MSE threshold could not be loaded. "
            "Set a provisional threshold manually."
        )

    action_columns = st.columns([1.4, 3.6], vertical_alignment="bottom")
    with action_columns[0]:
        create_batch_requested = st.button(
            "Create new batch",
            type="primary",
            icon=":material/play_arrow:",
            disabled=not uploaded_sources,
            width="stretch",
        )
    with action_columns[1]:
        batch = render_batch_selector(
            "Select active batch",
            "batch_analysis_selector",
        )
        if batch is None:
            st.caption("No batch yet. Add images above to create one.")

    if create_batch_requested:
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

    if batch:
        done_count, failed_count, total_count = batch_progress(batch)
        batch_summary_columns = st.columns(
            [1.65, 1],
            gap="small",
            vertical_alignment="center",
        )
        with batch_summary_columns[0]:
            st.caption(
                f"Batch `{batch['batch_id'][:12]}` · Images staged: {total_count} · "
                f"Completed: {done_count} · Processing failures: {failed_count} · "
                f"Queue: {batch['state']} · Created {batch['created_at']} · "
                f"Detector confidence {batch['confidence']:.2f} · "
                f"Sonar-only MSE threshold {batch['threshold']:.10f}"
            )
        with batch_summary_columns[1]:
            st.progress(
                done_count / total_count if total_count else 0.0,
                text=f"{done_count} of {total_count} images processed",
            )
        if batch["errors"]:
            with st.expander(f"Staging notes ({len(batch['errors'])})"):
                for message in batch["errors"]:
                    st.warning(message)
        if batch["duplicates"]:
            st.caption(
                f"Skipped {len(batch['duplicates'])} exact duplicate image(s) by SHA-256."
            )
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
            pending_records = [
                record
                for record in batch["records"]
                if record["processing_status"] in {"Pending", "Cancelled"}
            ]
            st.markdown("#### Automatic modality predictions")
            st.caption(
                "The classifier predicts image type only; it does not identify objects. "
                "Predictions below the validation-derived confidence threshold are marked Unknown / Uncertain "
                "and require a manual modality choice."
            )
            modality_rows = [
                {
                    "Image": record["filename"],
                    "Automatic prediction": record.get(
                        "predicted_modality",
                        UNKNOWN_MODALITY,
                    ),
                    "Confidence": (
                        f"{record['modality_confidence']:.1%}"
                        if record.get("modality_confidence") is not None
                        else "Unavailable"
                    ),
                    "Use modality": record.get("modality", UNKNOWN_MODALITY),
                }
                for record in pending_records
            ]
            if modality_rows:
                updated_assignments = st.data_editor(
                    pd.DataFrame(modality_rows),
                    column_config={
                        "Image": st.column_config.TextColumn("Image", disabled=True),
                        "Automatic prediction": st.column_config.TextColumn(
                            "Automatic prediction",
                            disabled=True,
                        ),
                        "Confidence": st.column_config.TextColumn(
                            "Confidence",
                            disabled=True,
                        ),
                        "Use modality": st.column_config.SelectboxColumn(
                            "Use modality",
                            options=[SONAR, UNDERWATER_CAMERA, UNKNOWN_MODALITY],
                            required=True,
                        ),
                    },
                    disabled=["Image", "Automatic prediction", "Confidence"],
                    hide_index=True,
                    num_rows="fixed",
                    key=f"batch_modality_assignment_{batch['batch_id']}",
                    width="stretch",
                    height=min(320, 42 * len(modality_rows) + 38),
                    alt="Per-image automatic modality predictions, confidence scores, and operator overrides.",
                )
                for record, chosen_modality in zip(
                    pending_records,
                    updated_assignments["Use modality"].tolist(),
                ):
                    if chosen_modality in {SONAR, UNDERWATER_CAMERA, UNKNOWN_MODALITY}:
                        apply_modality_choice(record, chosen_modality)

            unknown_records = [
                record
                for record in pending_records
                if record.get("modality") not in {SONAR, UNDERWATER_CAMERA}
            ]
            classification_failures = [
                record
                for record in pending_records
                if record.get("classification_error")
            ]
            if classification_failures:
                if not MODALITY_CLASSIFIER_CHECKPOINT_PATH.is_file():
                    st.warning(
                        "Automatic modality prediction is unavailable because "
                        "`models/modality_classifier.pth` is missing from this deployment. "
                        "Add the checkpoint and redeploy; until then, choose each image's "
                        "modality manually.",
                        title="Modality classifier checkpoint missing",
                    )
                else:
                    first_failure = classification_failures[0]
                    st.warning(
                        f"Automatic modality prediction failed for "
                        f"{len(classification_failures)} image(s). Example: "
                        f"{first_failure['filename']}: "
                        f"{first_failure['classification_error']}. Choose modality manually.",
                        title="Modality prediction needs review",
                    )

            invalid_selection_records = []
            st.markdown("#### Automatic model routing")
            st.caption(
                "All algorithms compatible with each image's detected or confirmed type are selected automatically. "
                "To skip an algorithm for one image, double-click that image's Algorithms cell and remove it."
            )
            for modality in (SONAR, UNDERWATER_CAMERA):
                group = [
                    record for record in pending_records
                    if record.get("modality") == modality
                ]
                if not group:
                    continue
                compatible_models = models_for_modality(modality)
                model_keys_by_label = {
                    MODEL_LABELS[model_name]: model_name
                    for model_name in compatible_models
                }
                st.markdown(f"**{modality} images**")
                model_rows = [
                    {
                        "Image": record["filename"],
                        "Algorithms": [
                            MODEL_LABELS.get(model_name, model_name)
                            for model_name in record.get("selected_models", [])
                            if model_name in compatible_models
                        ],
                    }
                    for record in group
                ]
                membership = hashlib.sha1(
                    "|".join(record["item_id"] for record in group).encode("utf-8")
                ).hexdigest()[:10]
                selection_editor = st.data_editor(
                    pd.DataFrame(model_rows),
                    column_config={
                        "Image": st.column_config.TextColumn("Image", disabled=True),
                        "Algorithms": st.column_config.MultiselectColumn(
                            "Algorithms",
                            options=list(model_keys_by_label),
                            help=(
                                "All compatible algorithms are selected automatically. "
                                "Double-click this cell to remove an algorithm for this image."
                            ),
                        ),
                    },
                    disabled=["Image"],
                    hide_index=True,
                    num_rows="fixed",
                    key=(
                        f"batch_model_selection_{batch['batch_id']}_"
                        f"{modality.replace(' ', '_')}_{membership}_labels_v2"
                    ),
                    width="stretch",
                    height=min(250, 42 * len(model_rows) + 38),
                    alt=(
                        f"Automatically selected algorithms for {modality} images. "
                        "Double-click an Algorithms cell to remove a model for that image."
                    ),
                )
                for record, selected in zip(group, selection_editor["Algorithms"].tolist()):
                    selected_models = [
                        model_keys_by_label[label]
                        for label in (selected or [])
                        if label in model_keys_by_label
                    ]
                    try:
                        record["selected_models"] = list(
                            validate_selected_models(modality, selected_models)
                        )
                    except ValueError:
                        record["selected_models"] = selected_models
                        invalid_selection_records.append(record)

            if unknown_records:
                st.warning(
                    f"Manually confirm a modality for all {len(unknown_records)} "
                    "Unknown / Uncertain image(s) before processing."
                )
            if invalid_selection_records:
                st.warning(
                    "Keep at least one compatible algorithm selected for every image before processing."
                )
            count_key = f"batch_process_count_{batch['batch_id']}"
            st.session_state[count_key] = max(
                1,
                min(
                    int(st.session_state.get(count_key, BATCH_CHUNK_SIZE)),
                    resumable_count,
                ),
            )
            control_columns = st.columns(
                [1, 1.15, 1.15, 1],
                gap="small",
                vertical_alignment="bottom",
            )
            with control_columns[0]:
                selected_count = st.number_input(
                    "Images to process",
                    min_value=1,
                    max_value=resumable_count,
                    step=1,
                    key=count_key,
                )
            with control_columns[1]:
                if st.button(
                    "Process selected images",
                    type="primary",
                    disabled=bool(unknown_records or invalid_selection_records),
                    width="stretch",
                ):
                    process_limit = int(selected_count)
            with control_columns[2]:
                if st.button(
                    "Process all remaining images",
                    disabled=bool(unknown_records or invalid_selection_records),
                    width="stretch",
                ):
                    process_all_requested = True
            with control_columns[3]:
                if (
                    pending_count
                    and batch["state"] != "Cancelled"
                    and st.button("Cancel remaining images", width="stretch")
                ):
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
                with st.spinner("Processing images. Please wait...", show_time=True):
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
                        process_batch_chunk(
                            batch,
                            batch["confidence"],
                            limit=process_limit,
                        )
                st.rerun()
            except Exception as exc:
                st.error(f"Batch processing stopped unexpectedly: {exc}")

        st.dataframe(
            [
                {
                    "Image": record["filename"],
                    "Predicted modality": record.get("predicted_modality", UNKNOWN_MODALITY),
                    "Confidence": (
                        record["modality_confidence"]
                        if record.get("modality_confidence") is not None
                        else None
                    ),
                    "Selected modality": record.get("modality", UNKNOWN_MODALITY),
                    "Algorithms": ", ".join(
                        MODEL_LABELS.get(name, name)
                        for name in record.get("selected_models", [])
                    ),
                    "Processing": record["processing_status"],
                    "Review category": record["category"],
                    "Detector outputs": record["detection_count"],
                    "Reconstruction MSE (sonar only)": record["mse"],
                }
                for record in batch["records"]
            ],
            hide_index=True,
            width="stretch",
            height=250,
            row_height=42,
            alt="Images and analysis results for the active batch.",
        )
        render_batch_downloads(batch)

elif selected_page == "Inspection Queue":
    page_heading(
        "Inspection Queue",
        "Review model signals image by image; human decisions remain separate from model outputs.",
    )
    batch = render_batch_selector("Select active batch", "queue_batch_selector")
    history_scan = None
    history_scan_id = st.session_state.get("queue_history_scan_id")
    if history_scan_id:
        try:
            history_scan = review_database.get_scan(history_scan_id)
        except (OSError, sqlite3.Error, ValueError) as exc:
            st.error(f"Could not load the selected history record: {exc}")
        if history_scan is None:
            st.session_state.pop("queue_history_scan_id", None)

    if not batch and not history_scan:
        render_empty_state(
            "No active batch",
            "Create a batch in Batch Analysis to see descriptive counts and distributions.",
        )
    else:
        records = batch["records"] if batch else []
        filtered = list(records)
        priority_order = {"High": 0, "Medium": 1, "Low": 2, "Human review": 3, "Unavailable": 4}
        priorities = {}
        signals = {}
        for record in filtered:
            selected_models = record.get("selected_models") or []
            if record.get("modality", "Sonar") == SONAR:
                has_yolo = "sonar_yolo" in selected_models
                has_autoencoder = "autoencoder" in selected_models
                if has_yolo and has_autoencoder:
                    yolo_signal, autoencoder_signal, priority = inspection_priority_signals(
                        record["detection_count"] or 0,
                        record["mse"],
                        batch.get("threshold") if batch else record.get("mse_threshold"),
                        record.get("confidence_scores") or [],
                        processing_status=record["processing_status"],
                    )
                elif has_yolo:
                    yolo_signal, _, priority = inspection_priority_signals(
                        record["detection_count"] or 0,
                        None,
                        None,
                        record.get("confidence_scores") or [],
                        processing_status=record["processing_status"],
                    )
                    autoencoder_signal = "Not selected"
                elif has_autoencoder:
                    yolo_signal = "Not selected"
                    autoencoder_signal = (
                        "Autoencoder output"
                        if record["processing_status"] == "Processed"
                        else "Unavailable"
                    )
                    priority = (
                        "Human review"
                        if record["processing_status"] == "Processed"
                        else "Unavailable"
                    )
                else:
                    yolo_signal = "Not selected"
                    autoencoder_signal = "Not selected"
                    priority = "Unavailable"
            elif record.get("modality") == UNDERWATER_CAMERA:
                camera_models_selected = any(
                    model_name in selected_models
                    for model_name in models_for_modality(UNDERWATER_CAMERA)
                )
                yolo_signal = (
                    "Camera output"
                    if "camera_yolo" in selected_models
                    and record["processing_status"] == "Processed"
                    else "Not selected"
                    if "camera_yolo" not in selected_models
                    else "Unavailable"
                )
                autoencoder_signal = "Not applicable"
                priority = (
                    "Human review"
                    if camera_models_selected and record["processing_status"] == "Processed"
                    else "Unavailable"
                )
            else:
                yolo_signal, autoencoder_signal, priority = (
                    "Unavailable",
                    "Unavailable",
                    "Unavailable",
                )
            priorities[record["item_id"]] = priority
            signals[record["item_id"]] = (yolo_signal, autoencoder_signal)
        filtered.sort(
            key=lambda row: (
                priority_order.get(priorities[row["item_id"]], 5),
                row["processing_status"] == "Processed",
                row["filename"].casefold(),
            )
        )
        if batch:
            st.caption("Click an image name to open its inspection details.")
        visible_item_ids = tuple(record["item_id"] for record in filtered)

        image_click_key = (
            f"queue_image_click_{batch['batch_id']}"
            if batch
            else "queue_image_click_history"
        )

        def select_queue_image(item_ids: tuple[str, ...], click_key: str) -> None:
            click = st.session_state[click_key]
            if click is not None and 0 <= click.row < len(item_ids):
                st.session_state["queue_selected_item"] = item_ids[click.row]
                st.session_state.pop("queue_history_scan_id", None)

        if batch and filtered:
            queue_table = pd.DataFrame(
                [
                    {
                        "Priority": priorities[record["item_id"]],
                        "Image": record["filename"],
                        "Modality": record.get("modality", "Not selected"),
                        "Detector signal": signals[record["item_id"]][0],
                        "Sonar autoencoder signal": signals[record["item_id"]][1],
                        "Processing": record["processing_status"],
                        "Review category": record["category"],
                        "Detector outputs": record["detection_count"],
                        "Reconstruction MSE (sonar only)": record["mse"],
                        "Human review": record["review_status"],
                    }
                    for record in filtered
                ]
            )
            queue_status_colors = TABLE_STATUS_COLORS["dark" if dark_mode else "light"]

            def style_queue_status(row: pd.Series) -> list[str]:
                styles = []
                for column in row.index:
                    status = (
                        row["Priority"]
                        if column == "Priority"
                        else row["Human review"]
                        if column == "Human review"
                        else None
                    )
                    colors = queue_status_colors.get(status)
                    styles.append(
                        f"background-color: {colors[0]}; color: {colors[1]}; font-weight: 600;"
                        if colors
                        else ""
                    )
                return styles

            queue_table = queue_table.style.apply(style_queue_status, axis=1)
            st.dataframe(
                queue_table,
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
                height=250,
                row_height=42,
                alt="Inspection queue. Click an image name to inspect its results.",
            )
        elif batch:
            render_empty_state(
                "No staged images",
                "Create a batch in Batch Analysis to add images to the inspection queue.",
                icon="filter_list_off",
            )
        else:
            st.info("Showing a saved historical scan. Create a batch to add new staged images.")
        st.markdown("#### Selected scan")
        if history_scan:
            record = history_scan_to_queue_record(history_scan)
            st.caption("Opened from Inspection History.")
        else:
            selected_id = st.session_state.get("queue_selected_item")
            record = next((row for row in filtered if row["item_id"] == selected_id), None)
        if record:
            st.markdown(f"#### {record['filename']}")
            modality = record.get("modality", "Not selected")
            confidence = record.get("modality_confidence")
            confidence_label = f"{float(confidence):.1%}" if confidence is not None else "Unavailable"
            override_label = " · operator override" if record.get("modality_override") else ""
            st.caption(
                f"Detected: {record.get('predicted_modality', UNKNOWN_MODALITY)} "
                f"({confidence_label} confidence) · Routed as: {modality}{override_label}"
            )
            st.caption(
                "Selected algorithms: "
                + (
                    ", ".join(
                        MODEL_LABELS.get(name, name)
                        for name in record.get("selected_models", [])
                    )
                    or "none"
                )
            )
            if record.get("classification_error"):
                st.error(f"Modality classification failed: {record['classification_error']}")
            for label, error_key in (
                ("YOLO", "yolo_error"),
                ("Autoencoder", "autoencoder_error"),
            ):
                if record.get(error_key):
                    st.error(f"{label} error: {record[error_key]}")
            for model_name, error in (record.get("model_errors") or {}).items():
                st.error(f"{model_name} error: {error}")
            original = batch_record_image(record, "path")
            annotated = batch_record_image(record, "annotated_path")
            reconstruction = batch_record_image(record, "reconstruction_path")
            unet_overlay = batch_record_image(record, "unet_overlay_path")
            unet_mask = batch_record_image(record, "unet_mask_path")
            error_map = None
            if record.get("error_path") and Path(record["error_path"]).is_file():
                error_map = np.load(record["error_path"], allow_pickle=False)

            model_status = record.get("model_status") or {}
            def processed(model_names: tuple[str, ...]) -> bool:
                return any(model_status.get(name) == "Processed" for name in model_names)

            sonar_processed = processed(("sonar_yolo", "autoencoder"))
            camera_processed = processed(("camera_yolo", "deeplabv3", "resnet18", "efficientnet_b0"))
            bathymetry_image_match = False  # Queue records have no verified navigation-to-survey registration yet.
            sensor_pair_linked = False  # Sensor-pair uploads belong to the separate fusion workspace.
            tab_processed = (
                sonar_processed if modality == "Sonar" else camera_processed,
                processed(("shipwreck_unet",)) or (unet_overlay is not None and unet_mask is not None),
                camera_processed or bool(record.get("camera_outputs")),
                sensor_pair_linked,
                bathymetry_image_match,
                modality == "Sonar" and original is not None and sonar_processed,
                processed(("sonar_yolo",)) if modality == "Sonar" else processed(("camera_yolo",)),
                bool(record.get("review_status") and record.get("review_status") not in {"Pending", "Not reviewed"}),
            )
            st.caption(
                "Section color: green = image-specific evidence is available; "
                "red = no valid image-specific output is available. Separate survey examples are not image-specific evidence."
            )
            section_names = (
                "Image Evidence",
                "Experimental shipwreck segmentation",
                "Underwater camera models",
                "Sensor pair comparison",
                "NOAA Bathymetry",
                "Sonar Visualizations",
                "YOLO Detections",
                "Human Review",
            )
            section_state_key = f"queue_detail_section_{record['item_id']}"
            default_section = 2 if modality == "Underwater camera" else 0
            st.session_state.setdefault(section_state_key, default_section)
            visible_section_indices = tuple(
                index
                for index in range(len(section_names))
                if index not in {1, 3, 4}
                and not (modality == "Underwater camera" and index == 0)
            )
            if st.session_state[section_state_key] not in visible_section_indices:
                st.session_state[section_state_key] = default_section
            for row_start in range(0, len(visible_section_indices), 4):
                section_columns = st.columns(4, gap="small")
                row_indices = visible_section_indices[row_start : row_start + 4]
                for column_index, index in enumerate(row_indices):
                    with section_columns[column_index]:
                        if st.button(
                            section_names[index],
                            key=f"queue-section-status-{index}",
                            type="primary" if tab_processed[index] else "secondary",
                            width="stretch",
                        ):
                            st.session_state[section_state_key] = index
            selected_section = int(st.session_state[section_state_key])

            if selected_section == 0:
                if modality == "Sonar":
                    with st.container(border=True):
                        st.markdown("#### Original image and Sonar YOLO output")
                        yolo_comparison = st.columns(2, gap="medium")
                        with yolo_comparison[0]:
                            if original is not None:
                                st.image(
                                    original,
                                    caption=f"Original sonar image ? {record['filename']}",
                                    width="stretch",
                                    alt=f"Original sonar image {record['filename']}",
                                )
                            else:
                                st.warning("The staged image is no longer available.")
                        with yolo_comparison[1]:
                            st.markdown("##### Sonar YOLO output")
                            if annotated is not None:
                                st.image(
                                    annotated,
                                    width="stretch",
                                    alt=f"Sonar YOLO detections for {record['filename']}",
                                )
                                st.caption(f"Detection count: {record['detection_count']}")
                            elif "sonar_yolo" not in record.get("selected_models", []):
                                st.info("Sonar YOLO was not selected for this image.")
                            elif record["processing_status"] == "Pending":
                                st.info("Waiting for sonar YOLO inference.")
                            else:
                                st.info("Sonar YOLO output is unavailable.")
                    with st.container(border=True):
                        st.markdown("#### Autoencoder reconstruction and original image")
                        autoencoder_comparison = st.columns(2, gap="medium")
                        with autoencoder_comparison[0]:
                            st.markdown("##### Sonar autoencoder reconstruction")
                            if reconstruction is not None:
                                st.image(
                                    reconstruction,
                                    clamp=True,
                                    width="stretch",
                                    alt=f"Trained sonar autoencoder reconstruction for {record['filename']}",
                                )
                                st.caption(f"Model reconstruction · MSE: {record['mse']:.10f}")
                            elif "autoencoder" not in record.get("selected_models", []):
                                st.info("The sonar autoencoder was not selected for this image.")
                            elif record["processing_status"] == "Pending":
                                st.info("Waiting for sonar autoencoder inference.")
                            else:
                                st.info("The trained sonar autoencoder output is unavailable.")
                        with autoencoder_comparison[1]:
                            st.markdown("##### Original sonar image")
                            if original is not None:
                                st.image(
                                    original,
                                    caption=f"Original sonar image · {record['filename']}",
                                    width="stretch",
                                    alt=f"Original sonar image {record['filename']}",
                                )
                            else:
                                st.warning("The staged original image is no longer available.")
                        if error_map is not None:
                            st.caption("Pixelwise reconstruction error is available under Sonar visualizations → Reconstruction Error Map.")
                elif modality == "Underwater camera":
                    if original is not None:
                        st.image(
                            original,
                            caption=f"Original underwater camera image ? {record['filename']}",
                            width="stretch",
                            alt=f"Original underwater camera image {record['filename']}",
                        )
                    else:
                        st.warning("The staged image is no longer available.")
                    render_camera_batch_outputs(record)
                else:
                    if original is not None:
                        st.image(
                            original,
                            caption=f"Original {modality.lower()} image",
                            width="stretch",
                            alt=f"Original image {record['filename']}",
                        )
                    else:
                        st.warning("The staged image is no longer available.")
                    st.info("Select an image modality before processing.")
            if selected_section == 1:
                if modality != "Sonar":
                    st.error("Shipwreck U-Net: not run; this model is reserved for sonar imagery.")
                elif unet_overlay is not None and unet_mask is not None:
                    st.warning(
                        "This experimental segmentation has low held-out scores and reduced recall; "
                        "treat it as a review aid, not a confirmed shipwreck boundary."
                    )
                    unet_columns = st.columns(2)
                    with unet_columns[0]:
                        st.image(unet_overlay, caption="Active U-Net overlay", width="stretch")
                    with unet_columns[1]:
                        st.image(unet_mask, caption="Thresholded U-Net mask", width="stretch")
                    coverage = record.get("unet_foreground_coverage")
                    if coverage is not None:
                        st.caption(f"Foreground coverage: {100 * float(coverage):.2f}%")
                elif record.get("model_status", {}).get("shipwreck_unet") == "Failed":
                    st.error("Shipwreck U-Net failed; no segmentation was saved.")
                else:
                    st.error("Shipwreck U-Net: not processed for this image.")
            if selected_section == 2:
                if modality != "Underwater camera":
                    st.error("Camera models: not run; this image is not labeled as underwater camera imagery.")
                elif record.get("model_status", {}).get("camera_yolo") == "Processed" or record.get("camera_outputs"):
                    st.warning(
                        "Camera model outputs are experimental and may be weak across locations; "
                        "review the image rather than treating scores as confirmed findings."
                    )
                    render_camera_batch_outputs(record)
                else:
                    st.error("Camera models were not processed for this image.")
            if selected_section == 4:
                st.warning(
                    "The queue has no verified bathymetry survey linked to this image.",
                    title="No image-specific bathymetry",
                )
                st.write(
                    "The NOAA RB1601 terrain is a single, separate survey and was being reused for every image. "
                    "This sonar image has no verified GPS position or matching survey link, so showing that terrain here "
                    "would falsely imply the seabed belongs to this image."
                )
                st.caption(
                    "To build a real per-image twin, provide the image's navigation coordinates and bathymetry soundings "
                    "from the same survey. The separate NOAA Bathymetry Viewer lets you inspect the NOAA sample."
                )
            if selected_section == 5:
                if modality == "Sonar" and original is not None:
                    render_sonar_visualizations(
                        original,
                        record.get("detections") or [],
                        error_map,
                        key_prefix=f"queue_{record['item_id']}",
                        dark_mode=dark_mode,
                    )
                else:
                    st.error("3D sonar visualization is not available for this modality.")
            if selected_section == 6:
                if record["detections"]:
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
                        alt=f"YOLO detection labels and bounding boxes for {record['filename']}.",
                    )
                else:
                    st.info("No detections were returned by the applicable detector.")
            if selected_section == 7:
                if record.get("persistence_error"):
                    st.error(f"Could not save this scan record: {record['persistence_error']}")
                if record["processing_status"] in {"Processed", "Failed"}:
                    if modality == "Sonar":
                        mse_threshold = (
                            record.get("mse_threshold")
                            if record.get("mse_threshold") is not None
                            else (batch or {}).get("threshold")
                        )
                        yolo_confidence_threshold = (
                            record.get("yolo_confidence_threshold")
                            if record.get("yolo_confidence_threshold") is not None
                            else (batch or {}).get("confidence")
                        )
                        render_model_evidence(
                            record,
                            yolo_confidence_threshold=yolo_confidence_threshold,
                            mse_threshold=mse_threshold,
                        )
                    else:
                        st.markdown("#### Camera model evidence")
                        st.caption(
                            "Camera YOLO, DeepLabV3+, ResNet18, and EfficientNet-B0 outputs are independent. "
                            "They are experimental and do not assign a combined risk score."
                        )
                        for reason in record.get("reasons") or []:
                            st.markdown(f"- {reason}")
                    if record.get("scan_id"):
                        st.markdown("#### Human decision")
                        st.caption(
                            "Choose a decision from your inspection of the image and evidence; "
                            "model outputs do not choose it for you."
                        )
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
                                    reviewer_identity=REVIEWER_IDENTITY,
                                )
                            except (sqlite3.Error, ValueError) as exc:
                                st.error(f"Could not save reviewer decision: {exc}")
                            else:
                                sync_review_state(saved_scan, source_page="queue")
                                record["review_status"] = saved_scan["review_status"]
                                record["review_notes"] = saved_scan["reviewer_notes"]
                                st.success("Reviewer decision saved to the scan database.")
                        render_review_history(record["scan_id"])
                    else:
                        st.info(
                            "A human decision cannot be saved until this scan has a persistent database record."
                        )
                else:
                    st.info("Process this image before recording a reviewer decision.")
        else:
            st.info("Select an image row above to inspect its original image, model outputs, and reviewer decision.")

elif selected_page == "Inspection History":
    page_heading(
        "Inspection History",
        "Review inspected images and decisions, then open a record in the Inspection Queue.",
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
            st.session_state["queue_history_scan_id"] = scan_ids[click.row]
            st.session_state.pop("history_selected_scan", None)
            st.session_state.pop("history_pending_delete", None)
            st.session_state["navigation_page"] = "Inspection Queue"

    def request_history_delete(scan_ids: tuple[str, ...]) -> None:
        click = st.session_state.get("history_delete_click")
        if (
            click is not None
            and click.label == "Delete"
            and 0 <= click.row < len(scan_ids)
        ):
            st.session_state["history_pending_delete"] = scan_ids[click.row]

    table_rows = []
    for scan in filtered_history:
        date_value = str(scan["scanned_at"])
        table_rows.append(
            {
                "Image": scan["filename"],
                "AI Flag": scan["review_category"],
                "Priority": priorities[scan["id"]],
                "Human Decision": scan["review_status"],
                "Date": date_value[:10] if date_value else "",
                "Time (UTC)": f"{date_value[11:19]} UTC" if len(date_value) >= 19 else "",
                "Delete": "Delete",
            }
        )
    history_table = pd.DataFrame(
        table_rows,
        columns=(
            "Image",
            "AI Flag",
            "Priority",
            "Human Decision",
            "Date",
            "Time (UTC)",
            "Delete",
        ),
    )
    if not history_table.empty:
        status_colors = TABLE_STATUS_COLORS["dark" if dark_mode else "light"]

        def style_history_status(row: pd.Series) -> list[str]:
            styles = []
            for column in row.index:
                status = (
                    row["Human Decision"]
                    if column in {"Image", "Human Decision"}
                    else row["Priority"]
                    if column == "Priority"
                    else None
                )
                colors = status_colors.get(status)
                styles.append(
                    f"background-color: {colors[0]}; color: {colors[1]}; font-weight: 600;"
                    if colors
                    else ""
                )
            return styles

        history_table = history_table.style.apply(style_history_status, axis=1)
    st.dataframe(
        history_table,
        column_config={
            "Image": st.column_config.ButtonColumn(
                "Image",
                help="Open this image in the Inspection Queue.",
                on_click=select_history_image,
                args=(visible_scan_ids,),
                key="history_image_click",
                type="tertiary",
            ),
            "Delete": st.column_config.ButtonColumn(
                "Delete",
                help="Request deletion of this history record.",
                on_click=request_history_delete,
                args=(visible_scan_ids,),
                key="history_delete_click",
                type="secondary",
            ),
        },
        hide_index=True,
        width="stretch",
        height=250,
        row_height=42,
        alt="Inspection history. Click an image name to open it in the Inspection Queue.",
    )

    pending_delete_id = st.session_state.get("history_pending_delete")
    pending_delete_scan = next(
        (scan for scan in history_scans if scan["id"] == pending_delete_id),
        None,
    )
    if pending_delete_scan:
        @st.dialog(
            "Confirm history deletion",
            dismissible=False,
            icon=":material/delete:",
        )
        def confirm_history_delete(scan_id: str, filename: str) -> None:
            st.warning(
                f"Remove **{filename}** from Inspection History? "
                "Unreferenced saved image and model-output files will be removed; "
                "files still referenced by another scan will be preserved."
            )
            delete_columns = st.columns(2)
            if delete_columns[0].button(
                "Delete history record",
                type="primary",
                key=f"history_confirm_delete_{scan_id}",
            ):
                try:
                    deleted = review_database.delete_scan_and_unreferenced_artifacts(
                        scan_id,
                        artifact_root=ROOT / "results" / "inspection_history",
                    )
                except sqlite3.Error as exc:
                    st.error(f"Could not delete the history record: {exc}")
                else:
                    if not deleted:
                        st.error("The history record was not found or was already deleted.")
                    else:
                        if st.session_state.get("history_selected_scan") == scan_id:
                            st.session_state.pop("history_selected_scan", None)
                        if st.session_state.get("queue_history_scan_id") == scan_id:
                            st.session_state.pop("queue_history_scan_id", None)
                        st.session_state.pop("history_pending_delete", None)
                        st.toast(
                            "History record deleted. Saved files were retained.",
                            icon=":material/check:",
                        )
                        st.rerun()
            if delete_columns[1].button(
                "Cancel",
                key=f"history_cancel_delete_{scan_id}",
            ):
                st.session_state.pop("history_pending_delete", None)
                st.rerun()

        confirm_history_delete(pending_delete_id, pending_delete_scan["filename"])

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
            f"Modality: {selected_scan.get('modality', 'Sonar')} · "
            f"Predicted: {selected_scan.get('predicted_modality', UNKNOWN_MODALITY)} · "
            f"Classifier confidence: "
            f"{float(selected_scan['modality_confidence']):.1%}"
            if selected_scan.get("modality_confidence") is not None
            else (
                f"Inspected: {selected_scan['scanned_at']} · "
                f"Modality: {selected_scan.get('modality', 'Sonar')} · "
                "Classifier confidence: not recorded for this historical scan · "
                f"AI flag: {selected_scan['review_category']} · "
                f"Human decision: {selected_scan['review_status']}"
            )
        )
        if selected_scan.get("modality_confidence") is not None:
            st.caption(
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

        history_record = history_scan_to_queue_record(selected_scan)
        if selected_scan.get("modality", "Sonar") == "Underwater camera":
            if original_path and Path(original_path).is_file():
                original_image = batch_record_image({"original_path": original_path}, "original_path")
                st.image(
                    original_image,
                    caption="Original underwater camera image",
                    width="stretch",
                    alt=f"Original underwater camera image {selected_scan['filename']}",
                )
            render_camera_batch_outputs(history_record)
            st.warning(
                "Camera models are independent and experimental; their outputs require human review."
            )
        else:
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
            render_model_evidence(
                history_record,
                yolo_confidence_threshold=history_record.get("yolo_confidence_threshold"),
                mse_threshold=history_record.get("mse_threshold"),
            )

        st.markdown("#### Human inspection")
        st.caption(
            "The saved decision and notes are separate from the model evidence above."
        )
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
                    reviewer_identity=REVIEWER_IDENTITY,
                )
            except (sqlite3.Error, ValueError) as exc:
                st.error(f"Could not update the review: {exc}")
            else:
                sync_review_state(updated, source_page="history")
                selected_scan["review_status"] = updated["review_status"]
                selected_scan["reviewer_notes"] = updated["reviewer_notes"]
                st.success("Inspection history review saved.")
        render_review_history(selected_scan["id"])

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
            st.markdown("#### Detector outputs by class · this batch")
            figure, axis = plt.subplots(figsize=(8, 3.2), layout="constrained")
            class_labels = list(detection_counts)
            axis.bar(
                class_labels,
                [detection_counts[label] for label in class_labels],
                color=[
                    class_color(label.replace(" ", "_"))
                    if any(
                        record.get("modality", "Sonar") == "Sonar"
                        and any(d.get("class_name", "").replace("_", " ") == label for d in record.get("detections", []))
                        for record in processed_records
                    )
                    else BRAND_COLORS["cyan"]
                    for label in class_labels
                ],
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
                caption=                "Applicable detector counts from the active batch; these are not test-set accuracy metrics.",
                csv_data=class_csv.getvalue(),
                filename="batch_detections_by_class",
            )
            plt.close(figure)
        if mse_values:
            st.markdown("#### Sonar-only reconstruction MSE distribution · this batch")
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
        st.markdown("#### Interactive 3D sonar & linked detection scene")
        render_sonar_visualizations(
            analysis["original"],
            analysis.get("detections") or [],
            analysis.get("error_map"),
            key_prefix=f"single_{analysis.get('scan_id') or analysis['sha256']}",
            dark_mode=dark_mode,
        )
        if analysis["autoencoder_error"]:
            st.error(f"Autoencoder analysis failed: {analysis['autoencoder_error']}")
        render_model_evidence(
            analysis,
            yolo_confidence_threshold=analysis.get("confidence"),
            mse_threshold=default_threshold,
        )

        if analysis.get("persistence_error"):
            st.error(f"Could not save this scan to the review database: {analysis['persistence_error']}")
        elif analysis.get("scan_id"):
            st.markdown("#### Human decision")
            st.caption(
                "The reviewer decision and notes are separate from the model evidence above."
            )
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
                        reviewer_identity=REVIEWER_IDENTITY,
                    )
                except (sqlite3.Error, ValueError) as exc:
                    st.error(f"Could not save reviewer decision: {exc}")
                else:
                    sync_review_state(saved_scan, source_page="single")
                    analysis["review_status"] = saved_scan["review_status"]
                    analysis["review_notes"] = saved_scan["reviewer_notes"]
                    st.success("Reviewer decision saved to the scan database.")
            render_review_history(analysis["scan_id"])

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
        st.info("No analyzed image is available. Stage a sonar image in Batch Analysis to begin.")
        st.button("Go to Batch Analysis", type="primary", on_click=navigate_to_batch_analysis)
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

elif selected_page == "Shipwreck Segmentation":
    page_heading(
        "Experimental Shipwreck Segmentation",
        "Generate a separate binary foreground mask with the AI4Shipwrecks U-Net; validation results are weak, so treat it as exploratory review evidence.",
    )
    st.info(
        "Segmentation is an independent model path. Its sigmoid scores are not calibrated probabilities, "
        "and the mask is evidence for human review rather than a confirmed shipwreck label."
    )
    st.caption(
        f"AI4Shipwrecks data root: {AI4SHIPWRECKS_ROOT.relative_to(ROOT)} · "
        "training and test splits remain separate."
    )

    segmenter = None
    segmenter_metadata = {"tile_size": 256}
    if not SHIPWRECK_SEGMENTATION_CHECKPOINT_PATH.is_file():
        st.warning(
            "The U-Net checkpoint is not trained yet. The dataset is retained locally, but its redistribution "
            "license was not found in the audited files."
        )
        st.code(
            "python -m src.train_unet\n"
            "python -m src.evaluate_unet --output results/evaluations/shipwreck_unet_test.json",
            language="powershell",
        )
    else:
        checkpoint_stats = SHIPWRECK_SEGMENTATION_CHECKPOINT_PATH.stat()
        try:
            segmenter, segmenter_metadata = load_shipwreck_segmenter(
                str(SHIPWRECK_SEGMENTATION_CHECKPOINT_PATH),
                checkpoint_stats.st_size,
                checkpoint_stats.st_mtime_ns,
                str(DEVICE),
            )
        except (OSError, RuntimeError, ValueError) as exc:
            st.error(f"Could not load the shipwreck segmentation model: {exc}")

    uploaded_file = st.file_uploader(
        "Sonar image (optional when an Inspection Queue image is selected)",
        type=SUPPORTED_IMAGE_TYPES,
        key="shipwreck_segmentation_upload",
    )
    image = None
    image_bytes = None
    upload_digest = None
    if uploaded_file is not None:
        image_bytes = uploaded_file.getvalue()
        upload_digest = hashlib.sha256(image_bytes).hexdigest()
        if upload_digest != st.session_state.get("shipwreck_segmentation_upload_sha256"):
            st.session_state.pop("shipwreck_segmentation_result", None)
            st.session_state["shipwreck_segmentation_upload_sha256"] = upload_digest
        try:
            image = load_uploaded_image(io.BytesIO(image_bytes), uploaded_file.name)
        except ValueError as exc:
            st.error(f"Unsupported or unreadable sonar image: {exc}")
        if image is not None and image.width * image.height > MAX_IMAGE_PIXELS:
            st.error(
                f"The image contains more than {MAX_IMAGE_PIXELS:,} pixels. "
                "Reduce its dimensions before segmentation."
            )
            image = None
        if image is not None:
            st.image(
                image,
                caption=f"Source sonar image · {uploaded_file.name}",
                alt="Uploaded side-scan sonar image",
                width="stretch",
            )
    else:
        queue_image, queue_name, queue_key, queue_modality = get_selected_queue_image_context()
        if queue_modality != "Sonar":
            queue_image = None
        if queue_image is not None:
            image = Image.fromarray(queue_image).convert("RGB")
            upload_digest = f"queue:{queue_key}"
            if upload_digest != st.session_state.get("shipwreck_segmentation_upload_sha256"):
                st.session_state.pop("shipwreck_segmentation_result", None)
                st.session_state["shipwreck_segmentation_upload_sha256"] = upload_digest
            if image.width * image.height > MAX_IMAGE_PIXELS:
                st.error(
                    f"The selected image contains more than {MAX_IMAGE_PIXELS:,} pixels. "
                    "Reduce its dimensions before segmentation."
                )
                image = None
            else:
                st.caption(f"Using active Inspection Queue image: `{queue_name}` (no re-upload needed).")
                st.image(
                    image,
                    caption=f"Source sonar image · {queue_name}",
                    alt="Selected side-scan sonar image from Inspection Queue",
                    width="stretch",
                )
        else:
            st.session_state.pop("shipwreck_segmentation_upload_sha256", None)
            st.session_state.pop("shipwreck_segmentation_result", None)

    threshold = st.slider(
        "Foreground score cutoff",
        min_value=0.05,
        max_value=0.95,
        value=0.50,
        step=0.05,
        help="Thresholds the U-Net output for display; the scores are not calibrated probabilities.",
        key="shipwreck_segmentation_threshold",
    )
    run_segmentation = st.button(
        "Generate segmentation",
        type="primary",
        disabled=image is None or segmenter is None,
        width="stretch",
    )
    if run_segmentation and image is not None and segmenter is not None:
        with st.spinner("Running tiled full-resolution segmentation..."):
            try:
                scores = predict_foreground_scores(
                    segmenter,
                    image,
                    device=DEVICE,
                    tile_size=int(segmenter_metadata["tile_size"]),
                    overlap=min(64, int(segmenter_metadata["tile_size"]) // 4),
                )
            except (RuntimeError, ValueError) as exc:
                st.error(f"Could not segment this image: {exc}")
            else:
                st.session_state["shipwreck_segmentation_result"] = {
                    "upload_sha256": upload_digest,
                    "scores": scores,
                }

    result = st.session_state.get("shipwreck_segmentation_result")
    if (
        result
        and image is not None
        and result.get("upload_sha256") == upload_digest
    ):
        foreground = result["scores"] >= threshold
        overlay = segmentation_overlay(image, foreground)
        mask_image = Image.fromarray(foreground.astype(np.uint8) * 255)
        result_columns = st.columns(2, gap="large")
        with result_columns[0]:
            st.image(
                overlay,
                caption="U-Net foreground overlay",
                alt="U-Net binary foreground mask over the sonar image",
                width="stretch",
            )
        with result_columns[1]:
            st.image(
                mask_image,
                caption="Thresholded binary mask",
                alt="Thresholded binary segmentation mask",
                width="stretch",
            )
        st.metric(
            "Foreground coverage",
            f"{100 * float(foreground.mean()):.2f}%",
            help="Share of pixels above the selected U-Net score cutoff; not a confidence or risk estimate.",
        )
        mask_buffer = io.BytesIO()
        mask_image.save(mask_buffer, format="PNG")
        overlay_buffer = io.BytesIO()
        overlay.save(overlay_buffer, format="PNG")
        download_columns = st.columns(2)
        with download_columns[0]:
            st.download_button(
                "Download binary mask",
                data=mask_buffer.getvalue(),
                file_name="shipwreck_segmentation_mask.png",
                mime="image/png",
                width="stretch",
            )
        with download_columns[1]:
            st.download_button(
                "Download overlay",
                data=overlay_buffer.getvalue(),
                file_name="shipwreck_segmentation_overlay.png",
                mime="image/png",
                width="stretch",
            )

elif selected_page == "Camera Inspection":
    page_heading(
        "Underwater Camera Models",
        "Underwater camera debris detection, DeepLabV3+ semantic segmentation, and crop classification.",
    )
    queue_img, queue_name, queue_key, queue_modality = get_selected_queue_image_context()
    if queue_img is not None:
        if queue_modality == "Underwater camera":
            st.info(
                "This image was already processed in the Inspection Queue. "
                "View its saved outputs there; upload an image below to run a separate analysis."
            )
        else:
            st.info(
                "Camera models are not run on this non-camera image. "
                "Upload an underwater camera image to continue."
            )
    render_camera_inspection_page(
        device=DEVICE,
        fallback_image=None,
        fallback_name=queue_name,
        fallback_key=queue_key or "standalone",
        fallback_modality=None,
    )

elif selected_page == "Sensor Fusion":
    page_heading(
        "Sensor Pair Comparison",
        "Upload synchronized camera/sonar or HF/LF frames to compare them side by side; optional navigation data can add context, but this page does not fuse model detections.",
    )
    render_sensor_fusion_page(
        dark_mode=dark_mode,
        fallback_key="standalone",
    )

elif selected_page == "3D Bathymetry Twin":
    page_heading(
        "NOAA Bathymetry Viewer",
        "Real multibeam seabed terrain reconstructed from NOAA RB1601 soundings. This standalone survey is not aligned to the selected image.",
    )
    _, queue_name, queue_key, _ = get_selected_queue_image_context()
    render_bathymetry_twin_view(
        dark_mode=dark_mode,
        key_prefix="standalone_bathy",
        cache_key=queue_key or "default",
        selected_filename=queue_name or None,
        allow_upload=True,
    )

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
        if SHIPWRECK_UNET_EVALUATION_PATH.is_file():
            try:
                unet_eval = load_evaluation(str(SHIPWRECK_UNET_EVALUATION_PATH))
            except (OSError, ValueError, json.JSONDecodeError) as exc:
                st.error(f"Saved U-Net evaluation could not be loaded: {exc}")
            else:
                st.markdown("#### AI4Shipwrecks U-Net · held-out test split")
                unet_metrics = unet_eval["metrics"]
                unet_cols = st.columns(4)
                for column, (label, value, tooltip) in zip(
                    unet_cols,
                    (
                        ("U-Net Precision", f"{unet_metrics['precision']:.4f}", "Aggregate foreground precision on the AI4Shipwrecks test split."),
                        ("U-Net Recall", f"{unet_metrics['recall']:.4f}", "Aggregate foreground recall on the AI4Shipwrecks test split."),
                        ("U-Net Dice", f"{unet_metrics['dice']:.4f}", "Aggregate Dice score across held-out test masks."),
                        ("U-Net IoU", f"{unet_metrics['iou']:.4f}", "Aggregate foreground Intersection-over-Union on held-out test masks."),
                    ),
                ):
                    with column:
                        metric_card(label, value, tooltip=tooltip)
                st.caption(
                    f"{unet_eval['images_evaluated']} test images · cutoff {unet_eval['threshold']:.2f} · "
                    f"checkpoint SHA-256 `{unet_eval['checkpoint_sha256'][:12]}...`"
                )

        cam_eval_rows = []
        for label, fname in (
            ("Camera YOLOv8n", "camera_yolo_eval.json"),
            ("DeepLabV3+ (MobileNetV3)", "camera_deeplabv3_eval.json"),
            ("ResNet18 (crops)", "camera_resnet18_eval.json"),
            ("EfficientNet-B0 (crops)", "camera_efficientnet_b0_eval.json"),
        ):
            eval_file = DEFAULT_EVALUATION_OUTPUT_DIR.parent / fname
            if eval_file.is_file():
                payload = load_evaluation(str(eval_file))
                val_m = payload.get("val_metrics_lokrum_jakljan", {})
                test_m = payload.get("test_metrics_marseille", {})
                cam_eval_rows.append(
                    {
                        "Camera model": label,
                        "Val accuracy / mIoU / mAP50": round(
                            float(val_m.get("accuracy") or val_m.get("mean_iou") or val_m.get("map50") or 0.0),
                            4,
                        ),
                        "Val macro-F1 / Dice": round(
                            float(val_m.get("macro_f1") or val_m.get("mean_dice") or val_m.get("recall") or 0.0),
                            4,
                        ),
                        "Test (Marseille) score": round(
                            float(test_m.get("accuracy") or test_m.get("mean_iou") or test_m.get("map50") or 0.0),
                            4,
                        ),
                    }
                )
        if cam_eval_rows:
            st.markdown("#### SeaClear Underwater Camera AI · location-disjoint evaluation")
            st.dataframe(cam_eval_rows, hide_index=True, width="stretch")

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
    model_columns = st.columns(4)
    for column, label, path in zip(
        model_columns,
        (
            "YOLOv8 checkpoint",
            "Autoencoder checkpoint",
            "Shipwreck U-Net checkpoint",
            "Threshold calibration",
        ),
        (
            YOLO_CHECKPOINT_PATH,
            AUTOENCODER_CHECKPOINT_PATH,
            SHIPWRECK_SEGMENTATION_CHECKPOINT_PATH,
            THRESHOLD_PATH,
        ),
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
        "The U-Net independently produces a binary foreground mask. No model outputs are combined, and neither MSE nor U-Net scores are calibrated probabilities."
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
                st.session_state.pop("queue_selected_item", None)
                st.session_state.pop("queue_unet_scores_cache", None)
                st.session_state.pop("queue_camera_ai_cache", None)
                st.session_state.pop("shipwreck_segmentation_upload_sha256", None)
                st.session_state.pop("shipwreck_segmentation_result", None)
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
    st.caption("See README.md, PROJECT_INFO.md, and results/evaluation_report.md for full methods, provenance, results, and limitations.")

evaluation_date_token = DEFAULT_EVALUATION_OUTPUT_DIR.name.removeprefix("final_")
try:
    last_evaluated = datetime.strptime(evaluation_date_token, "%Y%m%d").date().isoformat()
except ValueError:
    last_evaluated = "not recorded"
if selected_page != "Dashboard":
    render_footer(version="not declared", last_evaluated=last_evaluated)
