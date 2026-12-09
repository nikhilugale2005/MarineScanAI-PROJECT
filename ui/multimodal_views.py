"""Shared Streamlit renderers for Shipwreck U-Net, Camera AI, Sensor Fusion, and 3D Bathymetry."""
from __future__ import annotations

import io
import re
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import plotly.graph_objects as go
import streamlit as st
import torch
from PIL import Image, ImageDraw
from torchvision import models, transforms

from src.bathymetry import parse_noaa_xml_metadata, parse_noaa_xyz
from src.camera_data import CAMERA_CLASSIFIER_CLASSES, CAMERA_SEG_CLASSES
from src.config import (
    MAX_IMAGE_PIXELS,
    NOAA_BATHYMETRY_XML_PATH,
    NOAA_BATHYMETRY_XYZ_PATH,
    ROOT_DIR,
    SHIPWRECK_SEGMENTATION_CHECKPOINT_PATH,
)
from src.dataset_manifests import SUBPIPE1_DATA_DIR, SUBPIPE2_DATA_DIR
from src.segmentation import (
    load_segmentation_checkpoint,
    predict_foreground_scores,
    segmentation_overlay,
)
from src.sensor_fusion import (
    SimpleIsolationForest,
    find_subpipe_hf_lf_pairs,
    load_seaclear2_paired_observations,
)
from src.sonar_processing import (
    apply_clahe_to_sonar,
    load_subpipe_state_records,
    match_sonar_timestamp_to_state,
    summarize_subpipe_trajectory,
)
from ui.bathymetry_visualization import build_bathymetry_terrain_figure
from ui.components import metric_card, render_empty_state
from ui.theme import BRAND_COLORS, plotly_template

CAMERA_SEG_PALETTE = np.array(
    [
        [0, 0, 0],        # background
        [229, 125, 119],  # debris (burnt_sienna)
        [112, 199, 163],  # animal (sea_green)
        [69, 189, 185],   # plant (teal)
        [120, 213, 228],  # rov (cyan)
    ],
    dtype=np.uint8,
)
CAMERA_SEG_COLORS = {
    name: tuple(int(channel) for channel in CAMERA_SEG_PALETTE[index])
    for index, name in enumerate(CAMERA_SEG_CLASSES)
}
CAMERA_DETECTION_COLORS = {
    "debris": "#F07861",
    "animal": "#42B883",
    "plant": "#21A6A1",
    "rov": "#168CC2",
    "unknown": "#B6812F",
}

_TIMESTAMP_RE = re.compile(r"(\d{10}\.\d+)")


@st.cache_resource(max_entries=1)
def _load_camera_yolo(path_str: str):
    from ultralytics import YOLO

    return YOLO(path_str)


@st.cache_resource(max_entries=1)
def _load_camera_deeplab(path_str: str, device_name: str):
    ckpt = torch.load(path_str, map_location=device_name, weights_only=True)
    classes = ckpt.get("classes", list(CAMERA_SEG_CLASSES))
    model = models.segmentation.deeplabv3_mobilenet_v3_large(
        weights=None,
        weights_backbone=None,
        num_classes=len(classes),
    ).to(device_name)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model, classes, tuple(ckpt.get("target_size", (288, 512)))


@st.cache_resource(max_entries=1)
def _load_camera_classifier(path_str: str, arch: str, device_name: str):
    ckpt = torch.load(path_str, map_location=device_name, weights_only=True)
    classes = ckpt.get("classes", list(CAMERA_CLASSIFIER_CLASSES))
    if arch == "resnet18":
        model = models.resnet18(weights=None)
        model.fc = torch.nn.Linear(model.fc.in_features, len(classes))
    else:
        model = models.efficientnet_b0(weights=None)
        model.classifier[1] = torch.nn.Linear(model.classifier[1].in_features, len(classes))
    model.load_state_dict(ckpt["model_state"])
    model.to(device_name)
    model.eval()
    return model, classes


@st.cache_resource(max_entries=1)
def _load_unet_segmenter(path_str: str, size: int, mtime_ns: int, device_name: str):
    return load_segmentation_checkpoint(Path(path_str), torch.device(device_name))


@st.cache_resource
def _load_cached_noaa_bathymetry(xyz_str: str, xml_str: str):
    cloud = parse_noaa_xyz(Path(xyz_str))
    xml_meta = parse_noaa_xml_metadata(Path(xml_str)) if Path(xml_str).is_file() else None
    return cloud, xml_meta


@st.cache_resource
def _cached_seaclear2_observations():
    return load_seaclear2_paired_observations()


@st.cache_resource
def _cached_subpipe_state(csv_str: str):
    return load_subpipe_state_records(Path(csv_str))


@st.cache_data(max_entries=4, show_spinner=False)
def _parse_uploaded_subpipe_state(csv_bytes: bytes) -> list[dict[str, Any]]:
    """Parse an uploaded SubPipe navigation CSV without retaining a temp file."""
    with tempfile.NamedTemporaryFile(suffix=".csv", delete=False) as temp_csv:
        temp_csv.write(csv_bytes)
        temp_path = Path(temp_csv.name)
    try:
        return load_subpipe_state_records(temp_path)
    finally:
        temp_path.unlink(missing_ok=True)


def _uploaded_rgb_image(uploaded_file, label: str) -> Image.Image | None:
    """Read one bounded image upload for the sensor-pair preview."""
    if uploaded_file is None:
        return None
    try:
        with Image.open(io.BytesIO(uploaded_file.getvalue())) as source:
            source.load()
            if source.width * source.height > MAX_IMAGE_PIXELS:
                raise ValueError(f"{label} exceeds the {MAX_IMAGE_PIXELS:,}-pixel limit.")
            return source.convert("RGB")
    except (OSError, ValueError) as exc:
        st.error(f"Could not read the uploaded {label.lower()}: {exc}")
        return None


def _bounded_cache_set(store: dict[str, Any], key: str, value: Any, max_entries: int = 12) -> None:
    if key in store:
        store.pop(key)
    while len(store) >= max_entries:
        oldest_key = next(iter(store))
        store.pop(oldest_key, None)
    store[key] = value


def _to_pil_rgb(image: Image.Image | np.ndarray) -> Image.Image:
    if isinstance(image, Image.Image):
        return image.convert("RGB")
    arr = np.asarray(image)
    if arr.size == 0:
        raise ValueError("Input image array is empty.")
    if arr.dtype != np.uint8:
        if np.issubdtype(arr.dtype, np.integer):
            max_val = max(1.0, float(arr.max()))
            arr = np.clip(arr.astype(np.float32) * (255.0 / max_val if max_val > 255.0 else 1.0), 0, 255).astype(np.uint8)
        else:
            arr = np.clip(arr * (255.0 if float(arr.max()) <= 1.0 else 1.0), 0, 255).astype(np.uint8)
    return Image.fromarray(arr).convert("RGB")


def _draw_yolo_boxes(
    image: Image.Image,
    boxes: list[dict[str, Any]],
    color: str | None = None,
) -> Image.Image:
    canvas = image.convert("RGB").copy()
    draw = ImageDraw.Draw(canvas)
    w, h = canvas.size
    width = max(2, min(w, h) // 250)
    for box in boxes:
        if "xyxy" in box:
            x1, y1, x2, y2 = box["xyxy"]
        else:
            cx, cy, bw, bh = box["cx"], box["cy"], box["w"], box["h"]
            x1 = (cx - bw / 2.0) * w
            y1 = (cy - bh / 2.0) * h
            x2 = (cx + bw / 2.0) * w
            y2 = (cy + bh / 2.0) * h
        label = str(box.get("label") or f"class {box.get('class_id', '?')}")
        box_color = str(box.get("color") or color or BRAND_COLORS["cyan"])
        draw.rectangle((x1, y1, x2, y2), outline="#071521", width=width + 2)
        draw.rectangle((x1, y1, x2, y2), outline=box_color, width=width)
        text_xy = (max(2, int(x1 + 3)), max(2, int(y1 + 3)))
        text_bounds = draw.textbbox(text_xy, label)
        padding = 3
        label_bounds = (
            text_bounds[0] - padding,
            text_bounds[1] - padding,
            text_bounds[2] + padding,
            text_bounds[3] + padding,
        )
        draw.rectangle(label_bounds, fill=box_color)
        draw.text(text_xy, label, fill="#FFFFFF", stroke_width=1, stroke_fill="#071521")
    return canvas


def _camera_detection_color(class_name: str) -> str:
    normalized = class_name.casefold().replace(" ", "_")
    if "animal" in normalized:
        return CAMERA_DETECTION_COLORS["animal"]
    if "plant" in normalized:
        return CAMERA_DETECTION_COLORS["plant"]
    if "rov" in normalized:
        return CAMERA_DETECTION_COLORS["rov"]
    if "unknown" in normalized:
        return CAMERA_DETECTION_COLORS["unknown"]
    return CAMERA_DETECTION_COLORS["debris"]


def draw_camera_detection_overlay(
    image: Image.Image | np.ndarray,
    detections: list[dict[str, Any]],
) -> Image.Image:
    """Render camera detections with a consistent color for each semantic group."""
    pil_image = _to_pil_rgb(image)
    boxes = []
    for detection in detections:
        name = str(detection.get("class_name", "unknown"))
        score = float(detection.get("confidence", 0.0))
        boxes.append(
            {
                "xyxy": detection["xyxy"],
                "label": f"{name} {score:.2f}",
                "color": _camera_detection_color(name),
            }
        )
    return _draw_yolo_boxes(pil_image, boxes)


def draw_detection_reference_boxes(
    image: Image.Image | np.ndarray,
    detections: list[dict[str, Any]],
) -> Image.Image:
    """Add blue YOLO reference boxes over a separate segmentation image."""
    pil_image = _to_pil_rgb(image)
    boxes = [
        {
            "xyxy": detection["xyxy"],
            "label": (
                f"YOLO {detection.get('class_name', 'unknown')} "
                f"{float(detection.get('confidence', 0.0)):.2f}"
            ),
            "color": "#0879D1",
        }
        for detection in detections
    ]
    return _draw_yolo_boxes(pil_image, boxes)


def _camera_segmentation_overlay(
    image: Image.Image,
    prediction: np.ndarray,
    classes: list[str] | tuple[str, ...],
) -> Image.Image:
    """Tint predicted foreground classes while leaving background pixels unchanged."""
    base = image.convert("RGB")
    rgba = np.zeros((prediction.shape[0], prediction.shape[1], 4), dtype=np.uint8)
    for class_id, class_name in enumerate(classes):
        if class_name.casefold() == "background":
            continue
        color = CAMERA_SEG_COLORS.get(class_name, (229, 125, 119))
        selected = prediction == class_id
        rgba[selected, :3] = color
        rgba[selected, 3] = 150
    mask = Image.fromarray(rgba, mode="RGBA").resize(base.size, Image.Resampling.NEAREST)
    return Image.alpha_composite(base.convert("RGBA"), mask).convert("RGB")


def run_camera_models(
    image: Image.Image | np.ndarray,
    *,
    device: torch.device,
    confidence: float,
    selected_models: tuple[str, ...] | list[str] | None = None,
) -> dict[str, Any]:
    """Run available camera models and return outputs without rendering a page."""
    pil_image = _to_pil_rgb(image)
    camera_models = ("camera_yolo", "deeplabv3", "resnet18", "efficientnet_b0")
    selected = set(camera_models if selected_models is None else selected_models)
    if not selected.issubset(camera_models):
        raise ValueError("Camera inference received a model that is not camera-compatible.")
    outputs: dict[str, Any] = {
        "model_status": {
            name: "Pending" if name in selected else "Not selected by operator"
            for name in camera_models
        },
        "model_errors": {},
        "detections": [],
        "classifications": {},
    }
    yolo_ckpt = ROOT_DIR / "models" / "seaclear_camera_yolo.pt"
    deeplab_ckpt = ROOT_DIR / "models" / "camera_deeplabv3.pth"
    classifier_checkpoints = {
        "resnet18": ROOT_DIR / "models" / "camera_resnet18.pth",
        "efficientnet_b0": ROOT_DIR / "models" / "camera_efficientnet_b0.pth",
    }
    for model_name, path in (
        ("camera_yolo", yolo_ckpt),
        ("deeplabv3", deeplab_ckpt),
        *classifier_checkpoints.items(),
    ):
        if model_name in selected and not path.is_file():
            outputs["model_status"][model_name] = "Unavailable"

    if "camera_yolo" in selected and yolo_ckpt.is_file():
        try:
            model = _load_camera_yolo(str(yolo_ckpt))
            prediction = model.predict(
                source=pil_image,
                conf=confidence,
                imgsz=640,
                verbose=False,
            )[0]
            detections = []
            drawn_boxes = []
            if prediction.boxes is not None:
                for box in prediction.boxes:
                    class_id = int(box.cls.item())
                    score = float(box.conf.item())
                    class_name = model.names.get(class_id, f"class_{class_id}")
                    xyxy = [float(value) for value in box.xyxy[0].tolist()]
                    detections.append(
                        {
                            "class_name": class_name,
                            "confidence": score,
                            "xyxy": xyxy,
                        }
                    )
                    drawn_boxes.append(
                        {
                            "xyxy": xyxy,
                            "label": f"{class_name} {score:.2f}",
                            "color": _camera_detection_color(class_name),
                        }
                    )
            outputs["detections"] = detections
            outputs["annotated"] = _draw_yolo_boxes(pil_image, drawn_boxes)
            outputs["model_status"]["camera_yolo"] = "Processed"
        except (AttributeError, KeyError, OSError, RuntimeError, TypeError, ValueError) as exc:
            outputs["model_status"]["camera_yolo"] = "Failed"
            outputs["model_errors"]["camera_yolo"] = str(exc)

    if "deeplabv3" in selected and deeplab_ckpt.is_file():
        try:
            model, classes, target_size = _load_camera_deeplab(
                str(deeplab_ckpt),
                str(device),
            )
            preprocess = transforms.Compose(
                [
                    transforms.Resize(target_size),
                    transforms.ToTensor(),
                    transforms.Normalize(
                        mean=(0.485, 0.456, 0.406),
                        std=(0.229, 0.224, 0.225),
                    ),
                ]
            )
            with torch.inference_mode():
                logits = model(preprocess(pil_image).unsqueeze(0).to(device))["out"][0]
                prediction = logits.argmax(dim=0).cpu().numpy()
            outputs["segmentation"] = _camera_segmentation_overlay(
                pil_image,
                prediction,
                classes,
            )
            outputs["segmentation_coverage"] = {
                name: float(100.0 * (prediction == index).mean())
                for index, name in enumerate(classes)
            }
            outputs["model_status"]["deeplabv3"] = "Processed"
        except (KeyError, OSError, RuntimeError, TypeError, ValueError) as exc:
            outputs["model_status"]["deeplabv3"] = "Failed"
            outputs["model_errors"]["deeplabv3"] = str(exc)

    selected_classifiers = selected.intersection(classifier_checkpoints)
    if selected_classifiers:
        classifier_transform = transforms.Compose(
            [
                transforms.Resize((128, 128)),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=(0.485, 0.456, 0.406),
                    std=(0.229, 0.224, 0.225),
                ),
            ]
        )
        classifier_input = classifier_transform(pil_image).unsqueeze(0).to(device)
    for arch, checkpoint in classifier_checkpoints.items():
        if arch not in selected_classifiers:
            continue
        if not checkpoint.is_file():
            continue
        try:
            model, classes = _load_camera_classifier(
                str(checkpoint),
                arch,
                str(device),
            )
            with torch.inference_mode():
                probabilities = torch.softmax(model(classifier_input), dim=1)[0].cpu().numpy()
            top_index = int(np.argmax(probabilities))
            outputs["classifications"][arch] = {
                "class_name": classes[top_index],
                "score": float(probabilities[top_index]),
            }
            outputs["model_status"][arch] = "Processed"
        except (IndexError, KeyError, OSError, RuntimeError, TypeError, ValueError) as exc:
            outputs["model_status"][arch] = "Failed"
            outputs["model_errors"][arch] = str(exc)

    return outputs


def render_shipwreck_segmentation_view(
    image: Image.Image | np.ndarray | None,
    *,
    image_name: str,
    cache_key: str,
    device: torch.device,
    key_prefix: str = "queue_unet",
    checkpoint_path: Path | None = None,
) -> None:
    """Run and display U-Net shipwreck segmentation directly on an already-loaded image."""
    ckpt_path = checkpoint_path or SHIPWRECK_SEGMENTATION_CHECKPOINT_PATH
    if not ckpt_path.is_file():
        st.warning(
            "The U-Net checkpoint is not trained yet. Train it to inspect foreground shipwreck masks."
        )
        st.code(
            "python -m src.train_unet\n"
            "python -m src.evaluate_unet --output results/evaluations/shipwreck_unet_test.json",
            language="powershell",
        )
        return

    if image is None:
        render_empty_state(
            "No image available",
            "Select an image from the Inspection Queue or upload one to generate shipwreck segmentation.",
            icon="polyline",
        )
        return

    pil_image = _to_pil_rgb(image)
    if pil_image.width * pil_image.height > MAX_IMAGE_PIXELS:
        st.error(f"The image exceeds the {MAX_IMAGE_PIXELS:,}-pixel safety limit.")
        return

    stats = ckpt_path.stat()
    try:
        segmenter, meta = _load_unet_segmenter(
            str(ckpt_path),
            stats.st_size,
            stats.st_mtime_ns,
            str(device),
        )
    except (OSError, RuntimeError, ValueError) as exc:
        st.error(f"Could not load the shipwreck segmentation model: {exc}")
        return

    threshold = st.slider(
        "Foreground score cutoff",
        min_value=0.05,
        max_value=0.95,
        value=0.50,
        step=0.05,
        help="Thresholds the U-Net output for display; scores are not calibrated probabilities.",
        key=f"{key_prefix}_thresh_{cache_key}",
    )

    state_store = st.session_state.setdefault("queue_unet_scores_cache", {})
    cache_id = f"{cache_key}:{stats.st_mtime_ns}"
    if cache_id not in state_store:
        with st.spinner(f"Running U-Net segmentation on {image_name}..."):
            tile_size = int(meta["tile_size"])
            scores = predict_foreground_scores(
                segmenter,
                pil_image,
                device=device,
                tile_size=tile_size,
                overlap=min(64, tile_size // 4),
            )
            _bounded_cache_set(state_store, cache_id, scores, max_entries=12)

    scores = state_store[cache_id]
    foreground = scores >= threshold
    overlay = segmentation_overlay(pil_image, foreground)
    mask_image = Image.fromarray(foreground.astype(np.uint8) * 255)

    cols = st.columns(3, gap="medium")
    with cols[0]:
        st.image(pil_image, caption=f"Original · {image_name}", width="stretch")
    with cols[1]:
        st.image(overlay, caption="U-Net foreground overlay", width="stretch")
    with cols[2]:
        st.image(mask_image, caption="Thresholded binary mask", width="stretch")

    st.metric(
        "Foreground coverage",
        f"{100 * float(foreground.mean()):.2f}%",
        help="Share of pixels above the selected U-Net score cutoff; not a confidence or risk estimate.",
    )

    mask_buf = io.BytesIO()
    mask_image.save(mask_buf, format="PNG")
    overlay_buf = io.BytesIO()
    overlay.save(overlay_buf, format="PNG")
    dl_cols = st.columns(2)
    with dl_cols[0]:
        st.download_button(
            "Download binary mask",
            data=mask_buf.getvalue(),
            file_name=f"{Path(image_name).stem}_shipwreck_mask.png",
            mime="image/png",
            width="stretch",
            key=f"{key_prefix}_dl_mask_{cache_key}",
        )
    with dl_cols[1]:
        st.download_button(
            "Download overlay",
            data=overlay_buf.getvalue(),
            file_name=f"{Path(image_name).stem}_shipwreck_overlay.png",
            mime="image/png",
            width="stretch",
            key=f"{key_prefix}_dl_overlay_{cache_key}",
        )


def render_camera_inspection_view(
    image: Image.Image | np.ndarray | None,
    *,
    image_name: str,
    cache_key: str,
    device: torch.device,
    key_prefix: str = "queue_cam",
) -> None:
    """Run Camera YOLOv8, DeepLabV3+, ResNet18, and EfficientNet-B0 on an already-loaded image."""
    st.info(
        "Camera AI models were trained on SeaClear underwater RGB imagery. "
        "Running them on a side-scan sonar tile is exploratory only; camera and sonar pipelines remain separate."
    )
    st.caption(
        "DeepLabV3+ predicts broad pixel groups (debris, animal, plant, or ROV), not individual items such as a plastic bag. "
        "Its held-out debris segmentation scores are weak, so a missing mask can be a model miss."
    )
    yolo_ckpt = ROOT_DIR / "models" / "seaclear_camera_yolo.pt"
    deeplab_ckpt = ROOT_DIR / "models" / "camera_deeplabv3.pth"
    resnet_ckpt = ROOT_DIR / "models" / "camera_resnet18.pth"
    eff_ckpt = ROOT_DIR / "models" / "camera_efficientnet_b0.pth"

    col_status = st.columns(4)
    for col, label, ckpt in zip(
        col_status,
        ("Camera YOLOv8", "DeepLabV3+", "ResNet18", "EfficientNet-B0"),
        (yolo_ckpt, deeplab_ckpt, resnet_ckpt, eff_ckpt),
    ):
        with col:
            metric_card(label, "Ready" if ckpt.is_file() else "Not trained")

    if image is None:
        render_empty_state(
            "No image selected",
            "Select an image from the Inspection Queue or upload an underwater RGB photo.",
            icon="photo_camera",
        )
        return

    pil_image = _to_pil_rgb(image)
    conf = st.slider(
        "Camera YOLO confidence",
        0.05,
        0.90,
        0.25,
        0.05,
        key=f"{key_prefix}_yolo_conf_{cache_key}",
    )

    state_store = st.session_state.setdefault("queue_camera_ai_cache", {})
    cache_id = f"camera-overlay-v2:{cache_key}:{conf:.2f}"
    if cache_id not in state_store:
        entry: dict[str, Any] = {}
        if yolo_ckpt.is_file():
            model = _load_camera_yolo(str(yolo_ckpt))
            preds = model.predict(source=pil_image, conf=conf, imgsz=640, verbose=False)[0]
            rows = []
            drawn_boxes = []
            yolo_detections = []
            if preds.boxes is not None:
                for b in preds.boxes:
                    cid = int(b.cls.item())
                    score = float(b.conf.item())
                    cname = model.names.get(cid, f"class_{cid}")
                    xyxy = [float(v) for v in b.xyxy[0].tolist()]
                    drawn_boxes.append(
                        {
                            "xyxy": xyxy,
                            "label": f"{cname} {score:.2f}",
                            "color": _camera_detection_color(cname),
                        }
                    )
                    yolo_detections.append(
                        {"xyxy": xyxy, "class_name": cname, "confidence": score}
                    )
                    rows.append({"Category": cname, "Score": round(score, 4)})
            entry["yolo_img"] = _draw_yolo_boxes(pil_image, drawn_boxes)
            entry["yolo_rows"] = rows
            entry["yolo_detections"] = yolo_detections

        if deeplab_ckpt.is_file():
            seg_model, seg_classes, target_size = _load_camera_deeplab(str(deeplab_ckpt), str(device))
            prep = transforms.Compose(
                [
                    transforms.Resize(target_size),
                    transforms.ToTensor(),
                    transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
                ]
            )
            with torch.inference_mode():
                logits = seg_model(prep(pil_image).unsqueeze(0).to(device))["out"][0]
                pred_mask = logits.argmax(dim=0).cpu().numpy()
            entry["deeplab_overlay"] = _camera_segmentation_overlay(
                pil_image,
                pred_mask,
                seg_classes,
            )
            entry["deeplab_cov"] = {
                name: f"{100.0 * float((pred_mask == idx).mean()):.1f}%"
                for idx, name in enumerate(seg_classes)
            }

        clf_tf = transforms.Compose(
            [
                transforms.Resize((128, 128)),
                transforms.ToTensor(),
                transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
            ]
        )
        inp = clf_tf(pil_image).unsqueeze(0).to(device)
        clf_results = {}
        for arch, ckpt in (("resnet18", resnet_ckpt), ("efficientnet_b0", eff_ckpt)):
            if ckpt.is_file():
                clf, clf_classes = _load_camera_classifier(str(ckpt), arch, str(device))
                with torch.inference_mode():
                    probs = torch.softmax(clf(inp), dim=1)[0].cpu().numpy()
                top_idx = int(np.argmax(probs))
                clf_results[arch] = (clf_classes[top_idx], float(probs[top_idx]))
        entry["classifiers"] = clf_results
        _bounded_cache_set(state_store, cache_id, entry, max_entries=12)

    cached = state_store[cache_id]
    cols = st.columns(2, gap="medium")
    with cols[0]:
        st.markdown("#### Camera YOLOv8 detection")
        st.caption("Box colors: debris coral · animal green · plant teal · ROV blue · unknown gold.")
        if "yolo_img" in cached:
            st.image(cached["yolo_img"], caption=f"Camera YOLO · {image_name}", width="stretch")
            if cached["yolo_rows"]:
                st.dataframe(cached["yolo_rows"], hide_index=True, width="stretch")
            else:
                st.info("No camera objects detected at the selected confidence threshold.")
        else:
            st.warning("Camera YOLOv8 checkpoint is not trained yet (`models/seaclear_camera_yolo.pt`).")

    with cols[1]:
        st.markdown("#### DeepLabV3+ semantic segmentation")
        if "deeplab_overlay" in cached:
            comparison = draw_detection_reference_boxes(
                cached["deeplab_overlay"],
                cached.get("yolo_detections", []),
            )
            st.image(comparison, caption="DeepLabV3+ mask with YOLO boxes for comparison", width="stretch")
            st.caption(
                "Coral/green/teal fill shows DeepLab pixel groups; blue outlines show independent YOLO detections. "
                "The models can disagree and do not share a mask."
            )
            foreground_coverage = sum(
                value
                for name, value in cached["deeplab_cov"].items()
                if name.casefold() != "background"
            )
            if foreground_coverage <= 0.05:
                st.warning(
                    "DeepLabV3+ predicted background for nearly every pixel, so no foreground mask is visible. "
                    "This is a model miss, not evidence that the image contains no debris."
                )
            st.caption(
                "This experimental model has weak held-out debris segmentation scores; use the mask as a review aid only."
            )
            st.json(cached["deeplab_cov"])
        else:
            st.warning("DeepLabV3+ checkpoint is not trained yet (`models/camera_deeplabv3.pth`).")

    st.markdown("#### ResNet18 vs EfficientNet-B0 supergroup classification")
    clf_cols = st.columns(2, gap="medium")
    for col, arch in zip(clf_cols, ("resnet18", "efficientnet_b0")):
        with col:
            if arch in cached.get("classifiers", {}):
                cls_name, prob = cached["classifiers"][arch]
                metric_card(f"{arch} top supergroup", cls_name, delta=f"score {prob:.3f}")
            else:
                st.caption(f"{arch} checkpoint not trained yet.")


def render_sensor_fusion_view(
    image: Image.Image | np.ndarray | None = None,
    *,
    image_name: str = "",
    cache_key: str = "standalone",
    dark_mode: bool = True,
    key_prefix: str = "queue_fusion",
) -> None:
    """Show CLAHE enhancement + matched SeaClear2.0 / SubPipe sensor fusion for the active image."""
    st.info(
        "Sensor boundaries stay explicit: CLAHE enhances a copy of the selected image, "
        "while SeaClear2.0 camera-sonar pairs and SubPipe HF/LF + AUV telemetry match by filename/timestamp."
    )

    # 1. Always render Original vs CLAHE enhancement when an image is already loaded
    if image is not None:
        pil_image = _to_pil_rgb(image)
        clahe_img = apply_clahe_to_sonar(pil_image)
        st.markdown(f"#### Selected image enhancement · `{image_name}`")
        c1, c2 = st.columns(2, gap="medium")
        with c1:
            st.image(pil_image, caption="Original image", width="stretch")
        with c2:
            st.image(clahe_img, caption="CLAHE contrast-enhanced copy", width="stretch")

        # Try auto-matching SeaClear2.0 or SubPipe timestamp from the selected image filename
        stem = Path(image_name).stem
        sc2_obs = _cached_seaclear2_observations()
        sc2_match = next((o for o in sc2_obs if o["observation_id"] == stem), None)
        if sc2_match:
            st.success(f"Matched SeaClear2.0 synchronized pair for `{stem}`: {sc2_match['agreement']}")
            mc1, mc2 = st.columns(2, gap="medium")
            with mc1:
                with Image.open(sc2_match["camera_path"]) as cam_im:
                    st.image(
                        _draw_yolo_boxes(cam_im, sc2_match["camera_boxes"], BRAND_COLORS["cyan"]),
                        caption=f"Paired Camera ({sc2_match['camera_count']} boxes)",
                        width="stretch",
                    )
            with mc2:
                with Image.open(sc2_match["sonar_path"]) as son_im:
                    st.image(
                        _draw_yolo_boxes(son_im, sc2_match["sonar_boxes"], BRAND_COLORS["golden_orange"]),
                        caption=f"Paired Sonar ({sc2_match['sonar_count']} boxes)",
                        width="stretch",
                    )
        else:
            st.caption(
                "No verified SeaClear2.0 camera-sonar pair matches this filename. "
                "The paired dataset explorer below remains available."
            )

        ts_match = _TIMESTAMP_RE.search(stem)
        telemetry_match_found = False
        if ts_match:
            ts_token = ts_match.group(1)
            for camp_name, camp_dir in (("SubPipeMini", SUBPIPE1_DATA_DIR), ("SubPipeMini2", SUBPIPE2_DATA_DIR)):
                state_csv = camp_dir / "EstimatedState.csv"
                if state_csv.is_file():
                    records = _cached_subpipe_state(str(state_csv))
                    matched_state = match_sonar_timestamp_to_state(ts_token, records, max_delta_seconds=2.0)
                    if matched_state:
                        telemetry_match_found = True
                        st.success(f"Matched {camp_name} AUV telemetry for timestamp `{ts_token}`:")
                        tcols = st.columns(4)
                        with tcols[0]:
                            metric_card("Depth (m)", f"{matched_state['depth_m']:.2f}")
                        with tcols[1]:
                            metric_card("Altitude (m)", f"{matched_state['alt_m']:.2f}")
                        with tcols[2]:
                            metric_card("Local X / Y (m)", f"{matched_state['x_m']:.1f} / {matched_state['y_m']:.1f}")
                        with tcols[3]:
                            metric_card("Sync delta (s)", f"{matched_state['time_delta_seconds']:.3f}")
                        break
        if not telemetry_match_found:
            st.caption(
                "No verified SubPipe AUV telemetry record matches this image's filename timestamp. "
                "The SubPipe dataset explorer below remains available."
            )

    # 2. Explorer tabs for full dataset pair comparison & Isolation Forest telemetry
    tab_sc2, tab_subpipe = st.tabs(
        ("SeaClear2.0 Paired Camera & Sonar", "SubPipe HF/LF + AUV Telemetry & Isolation Forest"),
        key=f"{key_prefix}_tabs_{cache_key}",
    )

    with tab_sc2:
        observations = _cached_seaclear2_observations()
        if not observations:
            render_empty_state(
                "SeaClear2.0 paired data unavailable",
                "Expected paired imagery under datasets/sc2_marseilles_udod/sc2_marseilles_udod.",
                icon="compare",
            )
        else:
            metric_cols = st.columns(3)
            with metric_cols[0]:
                metric_card("Paired camera-sonar observations", str(len(observations)))
            with metric_cols[1]:
                both = sum(1 for o in observations if o["camera_count"] > 0 and o["sonar_count"] > 0)
                metric_card("Both sensors detect", str(both))
            with metric_cols[2]:
                comp = sum(1 for o in observations if "complementary" in o["agreement"].lower())
                metric_card("Complementary detections", str(comp))

            selected_idx = st.slider(
                "Observation index",
                min_value=0,
                max_value=len(observations) - 1,
                value=0,
                key=f"{key_prefix}_sc2_idx_{cache_key}",
            )
            obs = observations[selected_idx]
            st.markdown(f"**Observation ID `{obs['observation_id']}`** · Status: **{obs['agreement']}**")
            pair_cols = st.columns(2, gap="medium")
            with pair_cols[0]:
                with Image.open(obs["camera_path"]) as cam_im:
                    cam_drawn = _draw_yolo_boxes(cam_im, obs["camera_boxes"], BRAND_COLORS["cyan"])
                st.image(cam_drawn, caption=f"Camera ({obs['camera_count']} boxes)", width="stretch")
            with pair_cols[1]:
                with Image.open(obs["sonar_path"]) as son_im:
                    son_drawn = _draw_yolo_boxes(son_im, obs["sonar_boxes"], BRAND_COLORS["golden_orange"])
                st.image(son_drawn, caption=f"Sonar ({obs['sonar_count']} boxes)", width="stretch")

    with tab_subpipe:
        campaign = st.selectbox(
            "SubPipe campaign",
            ("SubPipeMini", "SubPipeMini2"),
            key=f"{key_prefix}_campaign_{cache_key}",
        )
        data_dir = SUBPIPE1_DATA_DIR if campaign == "SubPipeMini" else SUBPIPE2_DATA_DIR
        pairs = find_subpipe_hf_lf_pairs(data_dir, limit=120) if data_dir.is_dir() else []
        if not pairs:
            render_empty_state(
                "SubPipe sonar pairs unavailable",
                f"Expected HF/LF sonar directories under {data_dir}.",
                icon="radar",
            )
        else:
            apply_clahe = st.checkbox(
                "Apply CLAHE contrast enhancement (copy only)",
                value=False,
                key=f"{key_prefix}_clahe_{cache_key}",
            )
            pair_idx = st.slider(
                "Sonar frame index",
                0,
                len(pairs) - 1,
                0,
                key=f"{key_prefix}_pair_idx_{cache_key}",
            )
            pair = pairs[pair_idx]
            state = pair["state"]
            if state:
                scols = st.columns(4)
                with scols[0]:
                    metric_card("Depth (m)", f"{state['depth_m']:.2f}")
                with scols[1]:
                    metric_card("Altitude (m)", f"{state['alt_m']:.2f}")
                with scols[2]:
                    metric_card("Local X / Y (m)", f"{state['x_m']:.1f} / {state['y_m']:.1f}")
                with scols[3]:
                    metric_card("Sync delta (s)", f"{state['time_delta_seconds']:.3f}")

            fcols = st.columns(2, gap="medium")
            with fcols[0]:
                with Image.open(pair["hf_path"]) as hf_im:
                    hf_disp = apply_clahe_to_sonar(hf_im) if apply_clahe else np.asarray(hf_im.convert("RGB"))
                st.image(hf_disp, caption=f"900 kHz High Frequency · {pair['timestamp_stem']}", width="stretch")
            with fcols[1]:
                with Image.open(pair["lf_path"]) as lf_im:
                    lf_disp = apply_clahe_to_sonar(lf_im) if apply_clahe else np.asarray(lf_im.convert("RGB"))
                st.image(lf_disp, caption=f"455 kHz Low Frequency · {pair['timestamp_stem']}", width="stretch")

            state_csv = data_dir / "EstimatedState.csv"
            if state_csv.is_file():
                records = _cached_subpipe_state(str(state_csv))
                traj_summary = summarize_subpipe_trajectory(records)
                sample = records[:: max(1, len(records) // 600)]
                feats = np.array([[r["depth_m"], r["alt_m"], r["z_m"]] for r in sample], dtype=np.float64)
                iso = SimpleIsolationForest(n_trees=48, sample_size=min(128, len(feats)), seed=42).fit(feats)
                scores = iso.anomaly_scores(feats)
                flagged = scores > 0.62

                fig = go.Figure()
                fig.add_trace(
                    go.Scatter(
                        x=[r["x_m"] for r, f in zip(sample, flagged) if not f],
                        y=[r["y_m"] for r, f in zip(sample, flagged) if not f],
                        mode="markers",
                        marker={"size": 4, "color": BRAND_COLORS["teal"]},
                        name="Nominal AUV track",
                    )
                )
                fig.add_trace(
                    go.Scatter(
                        x=[r["x_m"] for r, f in zip(sample, flagged) if f],
                        y=[r["y_m"] for r, f in zip(sample, flagged) if f],
                        mode="markers",
                        marker={"size": 7, "color": BRAND_COLORS["burnt_sienna"]},
                        name="Isolation Forest telemetry outlier (>0.62)",
                    )
                )
                fig.update_layout(
                    **plotly_template(dark_mode)["layout"],
                    title=f"{campaign} AUV Trajectory ({traj_summary['path_length_m']:.0f} m) & Isolation Forest Outliers",
                    xaxis_title="X (m)",
                    yaxis_title="Y (m)",
                    height=380,
                )
                st.plotly_chart(fig, width="stretch")


def render_bathymetry_twin_view(
    *,
    dark_mode: bool = True,
    key_prefix: str = "queue_bathy",
    cache_key: str = "default",
    selected_filename: str | None = None,
    allow_upload: bool = True,
) -> None:
    """Render NOAA RB1601 real 3D bathymetric seabed terrain (cached for fast switching)."""
    context_note = (
        f"Active queue image: `{selected_filename}` · "
        if selected_filename
        else ""
    )
    st.info(
        f"{context_note}This terrain surface is generated from real NOAA RB1601 bathymetry soundings "
        "(WGS84, depth in meters below sea level). DRISHTI and SubPipe detections are not "
        "overlaid here because they do not share compatible geographic survey coordinates."
    )
    uploaded_xyz = None
    if allow_upload:
        uploaded_xyz = st.file_uploader(
            "Optional bathymetry XYZ file (.xyz / .mb162 / .txt)",
            type=("xyz", "mb162", "txt"),
            key=f"{key_prefix}_xyz_upload_{cache_key}",
        )
    bathy_controls = st.columns([1.2, 1.0, 1.2], gap="medium", vertical_alignment="bottom")
    with bathy_controls[0]:
        grid_size = st.slider(
            "Terrain grid resolution",
            min_value=40,
            max_value=200,
            value=120,
            step=20,
            key=f"{key_prefix}_grid_size_{cache_key}",
        )
    with bathy_controls[1]:
        show_point_cloud = st.checkbox(
            "Overlay sampled XYZ soundings",
            value=False,
            key=f"{key_prefix}_show_points_{cache_key}",
        )
    with bathy_controls[2]:
        if allow_upload and st.button(
            "Reset to NOAA RB1601 sample",
            width="stretch",
            disabled=uploaded_xyz is None,
            key=f"{key_prefix}_reset_{cache_key}",
        ):
            st.session_state.pop(f"{key_prefix}_xyz_upload_{cache_key}", None)
            st.rerun()

    cloud = None
    xml_meta = None
    try:
        if uploaded_xyz is not None:
            with tempfile.NamedTemporaryFile(suffix=".xyz", delete=False) as tmp_xyz:
                tmp_xyz.write(uploaded_xyz.getvalue())
                tmp_path = Path(tmp_xyz.name)
            try:
                cloud = parse_noaa_xyz(
                    tmp_path,
                    crs="Uploaded XYZ (user-supplied coordinates)",
                    vertical_datum="Reported Z values",
                )
            finally:
                tmp_path.unlink(missing_ok=True)
        elif NOAA_BATHYMETRY_XYZ_PATH.is_file():
            cloud, xml_meta = _load_cached_noaa_bathymetry(
                str(NOAA_BATHYMETRY_XYZ_PATH),
                str(NOAA_BATHYMETRY_XML_PATH),
            )
        else:
            st.warning(
                f"NOAA bathymetry sample not found at `{NOAA_BATHYMETRY_XYZ_PATH.relative_to(ROOT_DIR)}`. "
                "Upload an XYZ point-cloud file to inspect seabed terrain."
            )
    except (OSError, ValueError) as exc:
        st.error(f"Could not parse bathymetry XYZ data: {exc}")

    if cloud is not None:
        figure, stats = build_bathymetry_terrain_figure(
            cloud,
            grid_size=grid_size,
            show_point_cloud=show_point_cloud,
            dark_mode=dark_mode,
        )
        metric_cols = st.columns(4)
        for col, (label, val, tip) in zip(
            metric_cols,
            (
                ("XYZ soundings", f"{stats['point_count']:,}", "Validated 3-D bathymetric points."),
                (
                    "Depth range (m)",
                    f"{stats['depth_bounds_m'][0]:.1f} to {stats['depth_bounds_m'][1]:.1f}",
                    "Minimum and maximum seabed elevation relative to sea level.",
                ),
                (
                    "Survey area (km²)",
                    f"{stats['bbox_area_km2']:.1f}",
                    "Approximate geographic bounding-box area at mean latitude.",
                ),
                (
                    "Grid cell coverage",
                    f"{100 * stats['coverage_fraction']:.1f}% direct",
                    "Share of terrain grid cells directly populated by raw soundings before gap filling.",
                ),
            ),
        ):
            with col:
                metric_card(label, val, tooltip=tip)
        st.plotly_chart(figure, width="stretch")
        st.caption(
            f"CRS: {stats['crs']} · Vertical datum: {stats['vertical_datum']} · "
            f"Mean depth: {stats['mean_depth_m']:.2f} m · Relief: {stats['relief_m']:.2f} m · "
            f"Density: {stats['point_density_per_km2']:.0f} pts/km²"
        )
        if xml_meta:
            st.caption(
                f"Metadata ID: {xml_meta.get('file_identifier') or 'unknown'} · "
                f"Date: {xml_meta.get('date_stamp') or 'unknown'} · "
                f"EPSG: {', '.join(xml_meta.get('epsg_identifiers') or ['none'])}"
            )


def render_camera_inspection_page(
    *,
    device: torch.device,
    fallback_image: Image.Image | np.ndarray | None = None,
    fallback_name: str = "",
    fallback_key: str = "standalone",
    fallback_modality: str | None = None,
) -> None:
    """Standalone Camera Inspection page that defaults to the active queue image if present."""
    uploaded = st.file_uploader(
        "Upload underwater camera image (or leave blank to use active queue image)",
        type=("jpg", "jpeg", "png", "bmp"),
        key="camera_inspection_upload",
    )
    if uploaded is not None:
        with Image.open(io.BytesIO(uploaded.getvalue())) as raw:
            active_img = raw.convert("RGB")
        active_name = uploaded.name
        active_key = f"upload_{uploaded.name}_{len(uploaded.getvalue())}"
    elif fallback_image is not None and fallback_modality == "Underwater camera":
        active_img = fallback_image
        active_name = fallback_name
        active_key = fallback_key
        st.caption(f"Using active Inspection Queue image: `{fallback_name}` (no re-upload needed).")
    elif fallback_image is not None:
        active_img = None
        active_name = ""
        active_key = "not-camera"
        st.info("Camera models are not run on the active sonar image. Upload an underwater camera image to continue.")
    else:
        active_img = None
        active_name = ""
        active_key = "none"

    render_camera_inspection_view(
        active_img,
        image_name=active_name,
        cache_key=active_key,
        device=device,
        key_prefix="standalone_cam",
    )


def render_sensor_fusion_page(
    *,
    dark_mode: bool = True,
    fallback_key: str = "standalone",
) -> None:
    """Dedicated workspace for user-uploaded, synchronized sensor pairs."""
    st.info(
        "Uploads here are independent of the Inspection Queue. "
        "Choose the matching files from one observation; the app does not silently reuse bundled samples."
    )

    camera_tab, frequency_tab = st.tabs(
        ("Camera + sonar pair", "HF/LF sonar + navigation"),
        key=f"{fallback_key}_sensor_upload_tabs",
    )

    with camera_tab:
        st.markdown("#### Upload a synchronized camera and sonar pair")
        st.caption("Select two frames from the same observation. They are previewed side by side for human comparison.")
        camera_col, sonar_col = st.columns(2, gap="medium")
        with camera_col:
            camera_upload = st.file_uploader(
                "Underwater camera frame",
                type=("jpg", "jpeg", "png", "bmp", "tif", "tiff"),
                key=f"{fallback_key}_fusion_camera_upload",
            )
        with sonar_col:
            sonar_upload = st.file_uploader(
                "Sonar frame",
                type=("jpg", "jpeg", "png", "bmp", "tif", "tiff"),
                key=f"{fallback_key}_fusion_sonar_upload",
            )
        camera_image = _uploaded_rgb_image(camera_upload, "camera image")
        sonar_image = _uploaded_rgb_image(sonar_upload, "sonar image")
        if camera_image is not None and sonar_image is not None:
            preview_cols = st.columns(2, gap="medium")
            with preview_cols[0]:
                st.image(camera_image, caption=f"Camera · {camera_upload.name}", width="stretch", alt="Uploaded camera frame")
            with preview_cols[1]:
                st.image(sonar_image, caption=f"Sonar · {sonar_upload.name}", width="stretch", alt="Uploaded sonar frame")
            st.caption(
                "These are user-uploaded frames. A side-by-side preview does not verify synchronization or fuse detections."
            )
        elif camera_upload is not None or sonar_upload is not None:
            st.info("Upload both the camera frame and its matching sonar frame to preview the pair.")

    with frequency_tab:
        st.markdown("#### Upload a high- and low-frequency sonar pair")
        st.caption("Optionally include the matching SubPipe EstimatedState.csv navigation log.")
        hf_col, lf_col = st.columns(2, gap="medium")
        with hf_col:
            hf_upload = st.file_uploader(
                "High-frequency sonar frame (HF)",
                type=("jpg", "jpeg", "png", "bmp", "tif", "tiff"),
                key=f"{fallback_key}_fusion_hf_upload",
            )
        with lf_col:
            lf_upload = st.file_uploader(
                "Low-frequency sonar frame (LF)",
                type=("jpg", "jpeg", "png", "bmp", "tif", "tiff"),
                key=f"{fallback_key}_fusion_lf_upload",
            )
        state_upload = st.file_uploader(
            "Optional AUV navigation log (EstimatedState.csv)",
            type=("csv",),
            key=f"{fallback_key}_fusion_state_upload",
        )
        hf_image = _uploaded_rgb_image(hf_upload, "high-frequency sonar image")
        lf_image = _uploaded_rgb_image(lf_upload, "low-frequency sonar image")
        if hf_image is not None and lf_image is not None:
            preview_cols = st.columns(2, gap="medium")
            with preview_cols[0]:
                st.image(hf_image, caption=f"HF · {hf_upload.name}", width="stretch", alt="Uploaded high-frequency sonar frame")
            with preview_cols[1]:
                st.image(lf_image, caption=f"LF · {lf_upload.name}", width="stretch", alt="Uploaded low-frequency sonar frame")
            if state_upload is not None:
                timestamp_match = _TIMESTAMP_RE.search(Path(hf_upload.name).stem)
                if not timestamp_match:
                    st.warning(
                        "Could not match the navigation log: name the HF frame with its survey timestamp "
                        "(for example, 1693569286.759)."
                    )
                else:
                    try:
                        records = _parse_uploaded_subpipe_state(state_upload.getvalue())
                        matched_state = match_sonar_timestamp_to_state(
                            timestamp_match.group(1),
                            records,
                            max_delta_seconds=2.0,
                        )
                    except (OSError, ValueError, KeyError) as exc:
                        matched_state = None
                        st.error(f"Could not read the uploaded navigation log: {exc}")
                    if matched_state:
                        st.success(
                            f"Navigation matched to the uploaded HF filename within "
                            f"{matched_state['time_delta_seconds']:.3f} seconds."
                        )
                        telemetry_cols = st.columns(4)
                        for column, label, value in zip(
                            telemetry_cols,
                            ("Depth (m)", "Altitude (m)", "Local X (m)", "Local Y (m)"),
                            (
                                matched_state["depth_m"],
                                matched_state["alt_m"],
                                matched_state["x_m"],
                                matched_state["y_m"],
                            ),
                        ):
                            with column:
                                metric_card(label, f"{value:.2f}")
                    else:
                        st.caption("No navigation row matched the HF frame timestamp within 2 seconds.")
            st.caption(
                "The app uses only the HF, LF, and navigation files uploaded in this section; "
                "it does not substitute the bundled SubPipe dataset."
            )
        elif hf_upload is not None or lf_upload is not None:
            st.info("Upload both HF and LF frames to preview the pair.")

    st.markdown("#### Optional bundled dataset demonstrations")
    show_bundled = st.checkbox(
        "Browse the bundled SeaClear2.0 and SubPipe examples",
        value=False,
        key=f"{fallback_key}_show_bundled_fusion_data",
        help="This opens the included sample datasets. Leave it unchecked to work only with your uploads.",
    )
    if show_bundled:
        render_sensor_fusion_view(
            None,
            image_name="",
            cache_key=f"bundled_{fallback_key}",
            dark_mode=dark_mode,
            key_prefix="bundled_fusion",
        )
