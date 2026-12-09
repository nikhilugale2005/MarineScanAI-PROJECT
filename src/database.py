"""SQLite persistence layer for MarineScanAI.

All datetime values are stored as ISO-8601 UTC strings.
``detections`` and ``model_hashes`` columns are stored as JSON text.
Thread-safe: WAL journal mode, check_same_thread=False.
"""
from __future__ import annotations

import json
import os
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Generator

from src.config import ROOT_DIR

# ---------------------------------------------------------------------------
# DB_PATH – overridable via environment variable MARINESCANAI_DB
# ---------------------------------------------------------------------------
DB_PATH: Path = Path(os.environ.get("MARINESCANAI_DB", str(ROOT_DIR / "marinescanai.db")))

# ---------------------------------------------------------------------------
# DDL
# ---------------------------------------------------------------------------
_DDL = """
CREATE TABLE IF NOT EXISTS projects (
    id          TEXT PRIMARY KEY,
    name        TEXT NOT NULL UNIQUE,
    description TEXT DEFAULT '',
    created_at  TEXT NOT NULL,
    updated_at  TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS scans (
    id              TEXT PRIMARY KEY,
    project_id      TEXT REFERENCES projects(id) ON DELETE CASCADE,
    filename        TEXT NOT NULL,
    sha256          TEXT NOT NULL,
    size_bytes      INTEGER NOT NULL DEFAULT 0,
    scanned_at      TEXT NOT NULL,
    yolo_conf       REAL NOT NULL DEFAULT 0.25,
    mse_threshold   REAL,
    detection_count INTEGER NOT NULL DEFAULT 0,
    detections      TEXT NOT NULL DEFAULT '[]',
    mse             REAL,
    review_category TEXT NOT NULL DEFAULT 'Pending',
    review_status   TEXT NOT NULL DEFAULT 'Unreviewed',
    reviewer_notes  TEXT NOT NULL DEFAULT '',
    annotated_path  TEXT,
    heatmap_path    TEXT,
    original_path   TEXT,
    reconstruction_path TEXT,
    error_map_path  TEXT,
    model_hashes    TEXT NOT NULL DEFAULT '{}',
    modality        TEXT NOT NULL DEFAULT 'Sonar',
    predicted_modality TEXT NOT NULL DEFAULT 'Unknown / Uncertain',
    modality_confidence REAL,
    modality_override INTEGER NOT NULL DEFAULT 0,
    selected_models TEXT NOT NULL DEFAULT '[]',
    classification_error TEXT,
    model_status    TEXT NOT NULL DEFAULT '{}',
    camera_outputs  TEXT NOT NULL DEFAULT '{}',
    camera_annotated_path TEXT,
    camera_segmentation_path TEXT,
    unet_overlay_path TEXT,
    unet_mask_path TEXT,
    unet_foreground_coverage REAL
);

CREATE INDEX IF NOT EXISTS idx_scans_project  ON scans(project_id);
CREATE INDEX IF NOT EXISTS idx_scans_status   ON scans(review_status);
CREATE INDEX IF NOT EXISTS idx_scans_category ON scans(review_category);

CREATE TABLE IF NOT EXISTS review_events (
    id                      TEXT PRIMARY KEY,
    scan_id                 TEXT NOT NULL,
    scan_sha256             TEXT NOT NULL,
    reviewer_identity       TEXT NOT NULL,
    previous_status         TEXT NOT NULL,
    new_status              TEXT NOT NULL,
    previous_notes          TEXT NOT NULL DEFAULT '',
    new_notes               TEXT NOT NULL DEFAULT '',
    changed_at              TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_review_events_scan
    ON review_events(scan_id, changed_at);
"""


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _now_utc() -> str:
    """Return current UTC time as an ISO-8601 string."""
    return datetime.now(timezone.utc).isoformat()


def _row_to_dict(row: sqlite3.Row) -> dict:
    """Convert a sqlite3.Row to a plain dict."""
    return dict(row)


def _deserialize_scan(row: sqlite3.Row) -> dict:
    """Convert a scan row to a dict, deserialising JSON columns."""
    d = dict(row)
    d["detections"] = json.loads(d["detections"] or "[]")
    d["model_hashes"] = json.loads(d["model_hashes"] or "{}")
    d["model_status"] = json.loads(d.get("model_status") or "{}")
    d["camera_outputs"] = json.loads(d.get("camera_outputs") or "{}")
    d["selected_models"] = json.loads(d.get("selected_models") or "[]")
    return d


# ---------------------------------------------------------------------------
# Connection / cursor
# ---------------------------------------------------------------------------

def get_connection(db_path: Path | None = None) -> sqlite3.Connection:
    """Return a sqlite3 connection configured for thread-safe WAL use.

    Parameters
    ----------
    db_path:
        Path to the SQLite file.  Defaults to :data:`DB_PATH`.

    Returns
    -------
    sqlite3.Connection
        Connection with WAL journal mode, foreign keys enabled, and
        ``row_factory`` set to :class:`sqlite3.Row`.
    """
    path = db_path or DB_PATH
    conn = sqlite3.connect(str(path), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA foreign_keys=ON;")
    return conn


@contextmanager
def db_cursor(db_path: Path | None = None) -> Generator[sqlite3.Cursor, None, None]:
    """Context manager that yields a cursor, commits on success, rolls back on error.

    Parameters
    ----------
    db_path:
        Path to the SQLite file.  Defaults to :data:`DB_PATH`.

    Yields
    ------
    sqlite3.Cursor
    """
    conn = get_connection(db_path)
    try:
        cur = conn.cursor()
        yield cur
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# Schema initialisation
# ---------------------------------------------------------------------------

def init_db(db_path: Path | None = None) -> None:
    """Create all tables and indexes.  Safe to call multiple times.

    Parameters
    ----------
    db_path:
        Path to the SQLite file.  Defaults to :data:`DB_PATH`.
    """
    with db_cursor(db_path) as cur:
        cur.executescript(_DDL)
        cur.execute("PRAGMA table_info(scans)")
        existing_columns = {row["name"] for row in cur.fetchall()}
        for column_name, column_type in (
            ("original_path", "TEXT"),
            ("reconstruction_path", "TEXT"),
            ("error_map_path", "TEXT"),
            ("modality", "TEXT NOT NULL DEFAULT 'Sonar'"),
            ("predicted_modality", "TEXT NOT NULL DEFAULT 'Unknown / Uncertain'"),
            ("modality_confidence", "REAL"),
            ("modality_override", "INTEGER NOT NULL DEFAULT 0"),
            ("selected_models", "TEXT NOT NULL DEFAULT '[]'"),
            ("classification_error", "TEXT"),
            ("model_status", "TEXT NOT NULL DEFAULT '{}'"),
            ("camera_outputs", "TEXT NOT NULL DEFAULT '{}'"),
            ("camera_annotated_path", "TEXT"),
            ("camera_segmentation_path", "TEXT"),
            ("unet_overlay_path", "TEXT"),
            ("unet_mask_path", "TEXT"),
            ("unet_foreground_coverage", "REAL"),
        ):
            if column_name not in existing_columns:
                cur.execute(f"ALTER TABLE scans ADD COLUMN {column_name} {column_type}")


# ---------------------------------------------------------------------------
# Projects
# ---------------------------------------------------------------------------

def create_project(name: str, description: str = "", *, db_path: Path | None = None) -> dict:
    """Insert a new project and return its dict representation.

    Parameters
    ----------
    name:
        Human-readable project name (must be unique).
    description:
        Optional free-text description.
    db_path:
        Path to the SQLite file.  Defaults to :data:`DB_PATH`.

    Returns
    -------
    dict
        The newly created project row.

    Raises
    ------
    ValueError
        If a project with the same *name* already exists.
    """
    project_id = str(uuid.uuid4())
    now = _now_utc()
    try:
        with db_cursor(db_path) as cur:
            cur.execute(
                "INSERT INTO projects (id, name, description, created_at, updated_at) "
                "VALUES (?, ?, ?, ?, ?)",
                (project_id, name, description, now, now),
            )
    except sqlite3.IntegrityError as exc:
        raise ValueError(f"A project named {name!r} already exists.") from exc
    return get_project(project_id, db_path=db_path)  # type: ignore[return-value]


def list_projects(*, db_path: Path | None = None) -> list[dict]:
    """Return all projects ordered by ``updated_at`` DESC.

    Parameters
    ----------
    db_path:
        Path to the SQLite file.  Defaults to :data:`DB_PATH`.
    """
    with db_cursor(db_path) as cur:
        cur.execute("SELECT * FROM projects ORDER BY updated_at DESC")
        return [_row_to_dict(r) for r in cur.fetchall()]


def get_project(project_id: str, *, db_path: Path | None = None) -> dict | None:
    """Return a project dict or ``None`` if not found.

    Parameters
    ----------
    project_id:
        UUID primary key of the project.
    db_path:
        Path to the SQLite file.  Defaults to :data:`DB_PATH`.
    """
    with db_cursor(db_path) as cur:
        cur.execute("SELECT * FROM projects WHERE id = ?", (project_id,))
        row = cur.fetchone()
    return _row_to_dict(row) if row else None


def update_project(
    project_id: str,
    *,
    name: str | None = None,
    description: str | None = None,
    db_path: Path | None = None,
) -> dict:
    """Update mutable project fields and return the updated dict.

    Parameters
    ----------
    project_id:
        UUID primary key of the project.
    name:
        New project name.  If ``None`` the existing name is kept.
    description:
        New description.  If ``None`` the existing description is kept.
    db_path:
        Path to the SQLite file.  Defaults to :data:`DB_PATH`.

    Returns
    -------
    dict
        The updated project row.

    Raises
    ------
    ValueError
        If *name* conflicts with another project, or if *project_id* does
        not exist.
    """
    project = get_project(project_id, db_path=db_path)
    if project is None:
        raise ValueError(f"Project {project_id!r} not found.")

    new_name = name if name is not None else project["name"]
    new_desc = description if description is not None else project["description"]
    now = _now_utc()
    try:
        with db_cursor(db_path) as cur:
            cur.execute(
                "UPDATE projects SET name = ?, description = ?, updated_at = ? WHERE id = ?",
                (new_name, new_desc, now, project_id),
            )
    except sqlite3.IntegrityError as exc:
        raise ValueError(f"A project named {new_name!r} already exists.") from exc
    return get_project(project_id, db_path=db_path)  # type: ignore[return-value]


def delete_project(project_id: str, *, db_path: Path | None = None) -> None:
    """Delete a project and all its scans (via ``ON DELETE CASCADE``).

    Parameters
    ----------
    project_id:
        UUID primary key of the project.
    db_path:
        Path to the SQLite file.  Defaults to :data:`DB_PATH`.
    """
    with db_cursor(db_path) as cur:
        cur.execute("DELETE FROM projects WHERE id = ?", (project_id,))


# ---------------------------------------------------------------------------
# Scans
# ---------------------------------------------------------------------------

def upsert_scan(
    project_id: str,
    filename: str,
    sha256: str,
    size_bytes: int,
    yolo_conf: float,
    mse_threshold: float | None,
    detection_count: int,
    detections: list[dict],
    mse: float | None,
    review_category: str,
    model_hashes: dict,
    annotated_path: str | None = None,
    heatmap_path: str | None = None,
    original_path: str | None = None,
    reconstruction_path: str | None = None,
    error_map_path: str | None = None,
    scan_id: str | None = None,
    *,
    modality: str = "Sonar",
    predicted_modality: str = "Unknown / Uncertain",
    modality_confidence: float | None = None,
    modality_override: bool = False,
    selected_models: list[str] | None = None,
    classification_error: str | None = None,
    camera_outputs: dict | None = None,
    camera_annotated_path: str | None = None,
    camera_segmentation_path: str | None = None,
    model_status: dict | None = None,
    unet_overlay_path: str | None = None,
    unet_mask_path: str | None = None,
    unet_foreground_coverage: float | None = None,
    db_path: Path | None = None,
) -> dict:
    """Insert a new scan or update an existing one (matched by sha256 + project_id).

    Parameters
    ----------
    project_id:
        UUID of the owning project.
    filename:
        Original filename (basename or relative path).
    sha256:
        Hex SHA-256 digest of the image file.
    size_bytes:
        File size in bytes.
    yolo_conf:
        YOLO confidence threshold used during inference.
    mse_threshold:
        Autoencoder MSE threshold, or ``None``.
    detection_count:
        Number of detections returned by the model.
    detections:
        List of detection dicts (serialised to JSON).
    mse:
        Autoencoder MSE value, or ``None``.
    review_category:
        Category string (e.g. ``"Pending"``, ``"Review First"``).
    model_hashes:
        Mapping of model name → SHA-256 hash (serialised to JSON).
    annotated_path:
        Filesystem path to the annotated image, or ``None``.
    heatmap_path:
        Filesystem path to the heatmap image, or ``None``.
    scan_id:
        Explicit UUID to use as the primary key; a new UUID is generated
        when omitted and no existing scan matches.
    db_path:
        Path to the SQLite file.  Defaults to :data:`DB_PATH`.

    Returns
    -------
    dict
        The resulting scan row (with ``detections`` and ``model_hashes``
        deserialised back to Python objects).
    """
    detections_json = json.dumps(detections)
    model_hashes_json = json.dumps(model_hashes)
    camera_outputs_json = json.dumps(camera_outputs or {})
    model_status_json = json.dumps(model_status or {})
    selected_models_json = json.dumps(selected_models or [])
    now = _now_utc()

    with db_cursor(db_path) as cur:
        # Check for an existing scan with the same sha256 + project_id
        cur.execute(
            "SELECT id FROM scans WHERE sha256 = ? AND project_id = ?",
            (sha256, project_id),
        )
        existing = cur.fetchone()

        if existing:
            existing_id: str = existing["id"]
            cur.execute(
                """
                UPDATE scans SET
                    filename        = ?,
                    size_bytes      = ?,
                    scanned_at      = ?,
                    yolo_conf       = ?,
                    mse_threshold   = ?,
                    detection_count = ?,
                    detections      = ?,
                    mse             = ?,
                    review_category = ?,
                    model_hashes    = ?,
                    annotated_path  = ?,
                    heatmap_path    = ?,
                    original_path   = ?,
                    reconstruction_path = ?,
                    error_map_path  = ?,
                    modality        = ?,
                    predicted_modality = ?,
                    modality_confidence = ?,
                    modality_override = ?,
                    selected_models = ?,
                    classification_error = ?,
                    camera_outputs  = ?,
                    camera_annotated_path = ?,
                    camera_segmentation_path = ?,
                    model_status = ?,
                    unet_overlay_path = ?,
                    unet_mask_path = ?,
                    unet_foreground_coverage = ?
                WHERE id = ?
                """,
                (
                    filename,
                    size_bytes,
                    now,
                    yolo_conf,
                    mse_threshold,
                    detection_count,
                    detections_json,
                    mse,
                    review_category,
                    model_hashes_json,
                    annotated_path,
                    heatmap_path,
                    original_path,
                    reconstruction_path,
                    error_map_path,
                    modality,
                    predicted_modality,
                    modality_confidence,
                    int(modality_override),
                    selected_models_json,
                    classification_error,
                    camera_outputs_json,
                    camera_annotated_path,
                    camera_segmentation_path,
                    model_status_json,
                    unet_overlay_path,
                    unet_mask_path,
                    unet_foreground_coverage,
                    existing_id,
                ),
            )
            result_id = existing_id
        else:
            result_id = scan_id or str(uuid.uuid4())
            cur.execute(
                """
                INSERT INTO scans (
                    id, project_id, filename, sha256, size_bytes, scanned_at,
                    yolo_conf, mse_threshold, detection_count, detections, mse,
                    review_category, model_hashes, annotated_path, heatmap_path,
                    original_path, reconstruction_path, error_map_path,
                    modality, predicted_modality, modality_confidence,
                    modality_override, selected_models, classification_error,
                    camera_outputs, camera_annotated_path,
                    camera_segmentation_path, model_status, unet_overlay_path,
                    unet_mask_path, unet_foreground_coverage
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    result_id,
                    project_id,
                    filename,
                    sha256,
                    size_bytes,
                    now,
                    yolo_conf,
                    mse_threshold,
                    detection_count,
                    detections_json,
                    mse,
                    review_category,
                    model_hashes_json,
                    annotated_path,
                    heatmap_path,
                    original_path,
                    reconstruction_path,
                    error_map_path,
                    modality,
                    predicted_modality,
                    modality_confidence,
                    int(modality_override),
                    selected_models_json,
                    classification_error,
                    camera_outputs_json,
                    camera_annotated_path,
                    camera_segmentation_path,
                    model_status_json,
                    unet_overlay_path,
                    unet_mask_path,
                    unet_foreground_coverage,
                ),
            )

    return get_scan(result_id, db_path=db_path)  # type: ignore[return-value]


def get_scan(scan_id: str, *, db_path: Path | None = None) -> dict | None:
    """Return a scan dict (with deserialised JSON fields) or ``None``.

    Parameters
    ----------
    scan_id:
        UUID primary key of the scan.
    db_path:
        Path to the SQLite file.  Defaults to :data:`DB_PATH`.
    """
    with db_cursor(db_path) as cur:
        cur.execute("SELECT * FROM scans WHERE id = ?", (scan_id,))
        row = cur.fetchone()
    return _deserialize_scan(row) if row else None


def delete_scan(scan_id: str, *, db_path: Path | None = None) -> bool:
    """Delete a scan record without removing its saved artifact files."""
    with db_cursor(db_path) as cur:
        cur.execute("DELETE FROM scans WHERE id = ?", (scan_id,))
        return cur.rowcount > 0


def scan_artifact_paths(scan: dict) -> list[Path]:
    """Return unique existing artifact paths referenced by a scan."""
    paths: list[Path] = []
    for key in (
        "original_path",
        "annotated_path",
        "reconstruction_path",
        "heatmap_path",
        "error_map_path",
        "camera_annotated_path",
        "camera_segmentation_path",
        "unet_overlay_path",
        "unet_mask_path",
    ):
        value = scan.get(key)
        if not value:
            continue
        path = Path(value)
        if path not in paths:
            paths.append(path)
    return paths


def delete_scan_and_unreferenced_artifacts(
    scan_id: str,
    *,
    artifact_root: Path,
    db_path: Path | None = None,
) -> bool:
    """Delete a scan and only artifact files not referenced by another scan.

    The artifact_root is the required safety boundary. Files outside that
    directory are never deleted.
    """
    with db_cursor(db_path) as cur:
        cur.execute("SELECT * FROM scans WHERE id = ?", (scan_id,))
        row = cur.fetchone()
        if row is None:
            return False
        scan = _deserialize_scan(row)
        cur.execute("DELETE FROM scans WHERE id = ?", (scan_id,))
        if cur.rowcount == 0:
            return False

        cur.execute(
            "SELECT original_path, annotated_path, reconstruction_path, "
            "heatmap_path, error_map_path, camera_annotated_path, "
            "camera_segmentation_path, unet_overlay_path, unet_mask_path FROM scans"
        )
        referenced = {
            str(value)
            for remaining_row in cur.fetchall()
            for value in remaining_row
            if value
        }

    root = artifact_root.resolve()
    for path in scan_artifact_paths(scan):
        resolved = path.resolve()
        try:
            resolved.relative_to(root)
        except ValueError:
            continue
        if str(path) in referenced or str(resolved) in referenced:
            continue
        if resolved.is_file():
            resolved.unlink(missing_ok=True)
    return True


def list_scans(
    project_id: str,
    *,
    review_status: str | None = None,
    review_category: str | None = None,
    limit: int | None = None,
    db_path: Path | None = None,
) -> list[dict]:
    """Return scans for a project, optionally filtered and limited.

    Parameters
    ----------
    project_id:
        UUID of the owning project.
    review_status:
        Filter to scans with this ``review_status`` value (exact match).
    review_category:
        Filter to scans with this ``review_category`` value (exact match).
    limit:
        Maximum number of newest scans to return, or ``None`` for all scans.
    db_path:
        Path to the SQLite file.  Defaults to :data:`DB_PATH`.
    """
    if limit is not None and limit < 0:
        raise ValueError("Scan limit must be zero or greater.")
    if limit == 0:
        return []

    query = "SELECT * FROM scans WHERE project_id = ?"
    params: list[Any] = [project_id]

    if review_status is not None:
        query += " AND review_status = ?"
        params.append(review_status)
    if review_category is not None:
        query += " AND review_category = ?"
        params.append(review_category)

    query += " ORDER BY scanned_at DESC"
    if limit is not None:
        query += " LIMIT ?"
        params.append(limit)

    with db_cursor(db_path) as cur:
        cur.execute(query, params)
        return [_deserialize_scan(r) for r in cur.fetchall()]


def update_review(
    scan_id: str,
    *,
    review_status: str,
    reviewer_notes: str,
    reviewer_identity: str = "local-user",
    db_path: Path | None = None,
) -> dict:
    """Set a review decision, append a change event, and return the scan.

    Parameters
    ----------
    scan_id:
        UUID primary key of the scan.
    review_status:
        New review status string (e.g. ``"Reviewed"``, ``"Flagged"``).
    reviewer_notes:
        Free-text notes from the reviewer.
    reviewer_identity:
        Authenticated reviewer email, or ``local-user`` in workstation mode.
    db_path:
        Path to the SQLite file.  Defaults to :data:`DB_PATH`.

    Returns
    -------
    dict
        The updated scan row.

    Raises
    ------
    ValueError
        If *scan_id* does not exist.
    """
    with db_cursor(db_path) as cur:
        cur.execute(
            "SELECT sha256, review_status, reviewer_notes FROM scans WHERE id = ?",
            (scan_id,),
        )
        previous = cur.fetchone()
        if previous is None:
            raise ValueError(f"Scan {scan_id!r} not found.")
        cur.execute(
            "UPDATE scans SET review_status = ?, reviewer_notes = ? WHERE id = ?",
            (review_status, reviewer_notes, scan_id),
        )
        if (
            previous["review_status"] != review_status
            or previous["reviewer_notes"] != reviewer_notes
        ):
            cur.execute(
                """
                INSERT INTO review_events (
                    id, scan_id, scan_sha256, reviewer_identity,
                    previous_status, new_status, previous_notes, new_notes, changed_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    str(uuid.uuid4()),
                    scan_id,
                    previous["sha256"],
                    reviewer_identity.strip() or "local-user",
                    previous["review_status"],
                    review_status,
                    previous["reviewer_notes"] or "",
                    reviewer_notes,
                    _now_utc(),
                ),
            )
    return get_scan(scan_id, db_path=db_path)  # type: ignore[return-value]


def list_review_events(scan_id: str, *, db_path: Path | None = None) -> list[dict]:
    """Return recorded reviewer changes in chronological order."""
    with db_cursor(db_path) as cur:
        cur.execute(
            "SELECT * FROM review_events WHERE scan_id = ? ORDER BY changed_at, id",
            (scan_id,),
        )
        return [_row_to_dict(row) for row in cur.fetchall()]


def get_project_stats(project_id: str, *, db_path: Path | None = None) -> dict:
    """Return aggregate statistics for all scans in a project.

    Parameters
    ----------
    project_id:
        UUID of the owning project.
    db_path:
        Path to the SQLite file.  Defaults to :data:`DB_PATH`.

    Returns
    -------
    dict with keys:
        - ``total_scans`` (int)
        - ``flagged`` (int) – scans whose ``review_category`` is
          ``"Review First"`` or ``"Review"``
        - ``reviewed`` (int) – scans whose ``review_status`` is not
          ``"Unreviewed"``
        - ``by_category`` (dict[str, int])
        - ``by_class`` (dict[str, int]) – detection class name counts
        - ``mean_mse`` (float | None)
        - ``mean_detections`` (float | None)
    """
    with db_cursor(db_path) as cur:
        cur.execute(
            """
            SELECT
                COUNT(*)                                            AS total_scans,
                SUM(CASE WHEN review_category IN ('Review First','Review')
                         THEN 1 ELSE 0 END)                       AS flagged,
                SUM(CASE WHEN review_status != 'Unreviewed'
                         THEN 1 ELSE 0 END)                       AS reviewed,
                AVG(mse)                                           AS mean_mse,
                AVG(detection_count)                               AS mean_detections
            FROM scans
            WHERE project_id = ?
            """,
            (project_id,),
        )
        agg = cur.fetchone()

        cur.execute(
            "SELECT review_category, COUNT(*) AS cnt FROM scans WHERE project_id = ? "
            "GROUP BY review_category",
            (project_id,),
        )
        by_category = {r["review_category"]: r["cnt"] for r in cur.fetchall()}

        # Tally detection classes from the JSON arrays
        cur.execute(
            "SELECT detections FROM scans WHERE project_id = ?",
            (project_id,),
        )
        by_class: dict[str, int] = {}
        for row in cur.fetchall():
            try:
                dets = json.loads(row["detections"] or "[]")
            except (json.JSONDecodeError, TypeError):
                dets = []
            for det in dets:
                cls = det.get("class_name") or det.get("class") or "unknown"
                by_class[cls] = by_class.get(cls, 0) + 1

    return {
        "total_scans": agg["total_scans"] or 0,
        "flagged": agg["flagged"] or 0,
        "reviewed": agg["reviewed"] or 0,
        "by_category": by_category,
        "by_class": by_class,
        "mean_mse": agg["mean_mse"],
        "mean_detections": agg["mean_detections"],
    }


def search_scans(project_id: str, query: str, *, db_path: Path | None = None) -> list[dict]:
    """Return scans whose filename contains *query* (case-insensitive).

    Parameters
    ----------
    project_id:
        UUID of the owning project.
    query:
        Substring to search for in the ``filename`` column.
    db_path:
        Path to the SQLite file.  Defaults to :data:`DB_PATH`.
    """
    pattern = f"%{query}%"
    with db_cursor(db_path) as cur:
        cur.execute(
            "SELECT * FROM scans WHERE project_id = ? AND filename LIKE ? "
            "ORDER BY scanned_at DESC",
            (project_id, pattern),
        )
        return [_deserialize_scan(r) for r in cur.fetchall()]
