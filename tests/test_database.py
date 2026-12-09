"""Unit tests for src/database.py.

All tests use a temporary SQLite file and never touch the production DB.
"""
from __future__ import annotations

import os
import sqlite3
import tempfile
import unittest
from pathlib import Path

# Point the module at a temp DB before import so DB_PATH is harmless
_tmp_fd, _tmp_path = tempfile.mkstemp(suffix=".db")
os.close(_tmp_fd)
os.environ["MARINESCANAI_DB"] = _tmp_path

from src import database as db  # noqa: E402  (import after env var set)


def _mkdb() -> Path:
    """Create a fresh temporary DB, initialise the schema and return its Path."""
    fd, path = tempfile.mkstemp(suffix=".db")
    os.close(fd)
    p = Path(path)
    db.init_db(p)
    return p


def _make_scan(project_id: str, dbp: Path, **overrides) -> dict:
    """Insert a minimal scan into *dbp* and return the dict."""
    defaults = dict(
        project_id=project_id,
        filename="test_image.jpg",
        sha256="abc123",
        size_bytes=1024,
        yolo_conf=0.25,
        mse_threshold=0.5,
        detection_count=2,
        detections=[{"class_name": "shipwreck", "confidence": 0.9, "xyxy": [0, 0, 10, 10]}],
        mse=0.3,
        review_category="Pending",
        model_hashes={"yolo": "deadbeef"},
        db_path=dbp,
    )
    defaults.update(overrides)
    return db.upsert_scan(**defaults)


class TestSchemaMigration(unittest.TestCase):
    def test_existing_scan_table_gains_history_artifact_paths(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            database_path = Path(temporary_directory) / "legacy.db"
            connection = sqlite3.connect(database_path)
            try:
                connection.executescript(
                    """
                    CREATE TABLE projects (id TEXT PRIMARY KEY);
                    CREATE TABLE scans (
                        id TEXT PRIMARY KEY,
                        project_id TEXT,
                        review_status TEXT,
                        review_category TEXT
                    );
                    INSERT INTO scans (id, project_id, review_status, review_category)
                    VALUES ('legacy-scan', 'legacy-project', 'Confirmed', 'Review');
                    """
                )
            finally:
                connection.close()

            db.init_db(database_path)

            connection = sqlite3.connect(database_path)
            try:
                columns = {
                    row[1]
                    for row in connection.execute("PRAGMA table_info(scans)").fetchall()
                }
                legacy_scan = connection.execute(
                    "SELECT id, review_status FROM scans WHERE id = 'legacy-scan'"
                ).fetchone()
            finally:
                connection.close()

            self.assertTrue(
                {
                    "original_path",
                    "reconstruction_path",
                    "error_map_path",
                    "modality",
                    "predicted_modality",
                    "modality_confidence",
                    "modality_override",
                    "selected_models",
                    "classification_error",
                    "model_status",
                    "camera_outputs",
                    "camera_annotated_path",
                    "camera_segmentation_path",
                    "unet_overlay_path",
                    "unet_mask_path",
                    "unet_foreground_coverage",
                }.issubset(columns)
            )
            self.assertEqual(legacy_scan, ("legacy-scan", "Confirmed"))


class TestProjects(unittest.TestCase):
    def setUp(self):
        self.dbp = _mkdb()

    def tearDown(self):
        try:
            os.unlink(self.dbp)
        except OSError:
            pass

    # ------------------------------------------------------------------
    def test_create_project_returns_dict(self):
        p = db.create_project("Alpha", "desc", db_path=self.dbp)
        self.assertIn("id", p)
        self.assertEqual(p["name"], "Alpha")
        self.assertEqual(p["description"], "desc")
        self.assertIn("created_at", p)
        self.assertIn("updated_at", p)

    def test_create_project_duplicate_raises(self):
        db.create_project("Beta", db_path=self.dbp)
        with self.assertRaises(ValueError):
            db.create_project("Beta", db_path=self.dbp)

    def test_list_projects_empty(self):
        self.assertEqual(db.list_projects(db_path=self.dbp), [])

    def test_list_projects_ordered(self):
        db.create_project("First", db_path=self.dbp)
        db.create_project("Second", db_path=self.dbp)
        projects = db.list_projects(db_path=self.dbp)
        self.assertEqual(len(projects), 2)
        # Second was inserted later → updated_at is later → should be first
        self.assertEqual(projects[0]["name"], "Second")

    def test_get_project_exists(self):
        created = db.create_project("Gamma", db_path=self.dbp)
        fetched = db.get_project(created["id"], db_path=self.dbp)
        self.assertIsNotNone(fetched)
        self.assertEqual(fetched["id"], created["id"])

    def test_get_project_missing_returns_none(self):
        self.assertIsNone(db.get_project("nonexistent-id", db_path=self.dbp))

    def test_update_project_name(self):
        p = db.create_project("Delta", db_path=self.dbp)
        updated = db.update_project(p["id"], name="Delta-v2", db_path=self.dbp)
        self.assertEqual(updated["name"], "Delta-v2")

    def test_update_project_description(self):
        p = db.create_project("Epsilon", db_path=self.dbp)
        updated = db.update_project(p["id"], description="new desc", db_path=self.dbp)
        self.assertEqual(updated["description"], "new desc")

    def test_update_project_name_conflict_raises(self):
        db.create_project("Zeta", db_path=self.dbp)
        p2 = db.create_project("Eta", db_path=self.dbp)
        with self.assertRaises(ValueError):
            db.update_project(p2["id"], name="Zeta", db_path=self.dbp)

    def test_update_project_missing_raises(self):
        with self.assertRaises(ValueError):
            db.update_project("ghost-id", name="X", db_path=self.dbp)

    def test_delete_project(self):
        p = db.create_project("Theta", db_path=self.dbp)
        db.delete_project(p["id"], db_path=self.dbp)
        self.assertIsNone(db.get_project(p["id"], db_path=self.dbp))

    def test_delete_project_cascades_scans(self):
        p = db.create_project("Iota", db_path=self.dbp)
        _make_scan(p["id"], self.dbp)
        db.delete_project(p["id"], db_path=self.dbp)
        scans = db.list_scans(p["id"], db_path=self.dbp)
        self.assertEqual(scans, [])


class TestScans(unittest.TestCase):
    def setUp(self):
        self.dbp = _mkdb()
        self.project = db.create_project("ScanProject", db_path=self.dbp)
        self.pid = self.project["id"]

    def tearDown(self):
        try:
            os.unlink(self.dbp)
        except OSError:
            pass

    # ------------------------------------------------------------------
    def test_upsert_scan_insert(self):
        scan = _make_scan(self.pid, self.dbp)
        self.assertIn("id", scan)
        self.assertEqual(scan["filename"], "test_image.jpg")
        self.assertEqual(scan["sha256"], "abc123")
        self.assertIsInstance(scan["detections"], list)
        self.assertIsInstance(scan["model_hashes"], dict)

    def test_upsert_scan_update_on_duplicate_sha256(self):
        scan1 = _make_scan(self.pid, self.dbp, sha256="dup", filename="a.jpg")
        scan2 = _make_scan(self.pid, self.dbp, sha256="dup", filename="b.jpg")
        # Should update, not insert a second row
        self.assertEqual(scan1["id"], scan2["id"])
        self.assertEqual(scan2["filename"], "b.jpg")
        all_scans = db.list_scans(self.pid, db_path=self.dbp)
        self.assertEqual(len(all_scans), 1)

    def test_upsert_scan_respects_explicit_scan_id(self):
        fixed_id = "fixed-uuid-1234"
        scan = _make_scan(self.pid, self.dbp, sha256="unique-sha", scan_id=fixed_id)
        self.assertEqual(scan["id"], fixed_id)

    def test_get_scan_exists(self):
        inserted = _make_scan(self.pid, self.dbp, sha256="get-sha")
        fetched = db.get_scan(inserted["id"], db_path=self.dbp)
        self.assertIsNotNone(fetched)
        self.assertEqual(fetched["id"], inserted["id"])

    def test_get_scan_missing_returns_none(self):
        self.assertIsNone(db.get_scan("no-such-id", db_path=self.dbp))

    def test_delete_scan_removes_record(self):
        scan = _make_scan(self.pid, self.dbp, sha256="delete-me")

        self.assertTrue(db.delete_scan(scan["id"], db_path=self.dbp))
        self.assertIsNone(db.get_scan(scan["id"], db_path=self.dbp))

    def test_delete_scan_reports_missing_record(self):
        self.assertFalse(db.delete_scan("no-such-id", db_path=self.dbp))

    def test_list_scans_all(self):
        _make_scan(self.pid, self.dbp, sha256="s1", filename="img1.jpg")
        _make_scan(self.pid, self.dbp, sha256="s2", filename="img2.jpg")
        scans = db.list_scans(self.pid, db_path=self.dbp)
        self.assertEqual(len(scans), 2)

    def test_list_scans_filter_by_status(self):
        s = _make_scan(self.pid, self.dbp, sha256="f1")
        db.update_review(s["id"], review_status="Reviewed", reviewer_notes="ok", db_path=self.dbp)
        _make_scan(self.pid, self.dbp, sha256="f2")
        reviewed = db.list_scans(self.pid, review_status="Reviewed", db_path=self.dbp)
        self.assertEqual(len(reviewed), 1)
        unreviewed = db.list_scans(self.pid, review_status="Unreviewed", db_path=self.dbp)
        self.assertEqual(len(unreviewed), 1)

    def test_list_scans_filter_by_category(self):
        _make_scan(self.pid, self.dbp, sha256="c1", review_category="Pending")
        _make_scan(self.pid, self.dbp, sha256="c2", review_category="Review First")
        pending = db.list_scans(self.pid, review_category="Pending", db_path=self.dbp)
        self.assertEqual(len(pending), 1)
        rf = db.list_scans(self.pid, review_category="Review First", db_path=self.dbp)
        self.assertEqual(len(rf), 1)

    def test_list_scans_different_projects_isolated(self):
        p2 = db.create_project("Other", db_path=self.dbp)
        _make_scan(self.pid, self.dbp, sha256="mine")
        _make_scan(p2["id"], self.dbp, sha256="theirs")
        self.assertEqual(len(db.list_scans(self.pid, db_path=self.dbp)), 1)
        self.assertEqual(len(db.list_scans(p2["id"], db_path=self.dbp)), 1)

    def test_update_review(self):
        scan = _make_scan(self.pid, self.dbp, sha256="rev")
        updated = db.update_review(
            scan["id"],
            review_status="Reviewed",
            reviewer_notes="Looks fine",
            reviewer_identity="reviewer@example.org",
            db_path=self.dbp,
        )
        self.assertEqual(updated["review_status"], "Reviewed")
        self.assertEqual(updated["reviewer_notes"], "Looks fine")
        events = db.list_review_events(scan["id"], db_path=self.dbp)
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]["reviewer_identity"], "reviewer@example.org")
        self.assertEqual(events[0]["previous_status"], "Unreviewed")
        self.assertEqual(events[0]["new_status"], "Reviewed")
        self.assertEqual(events[0]["new_notes"], "Looks fine")

    def test_update_review_does_not_log_unchanged_decision(self):
        scan = _make_scan(self.pid, self.dbp, sha256="unchanged-review")
        db.update_review(
            scan["id"],
            review_status="Unreviewed",
            reviewer_notes="",
            db_path=self.dbp,
        )
        self.assertEqual(db.list_review_events(scan["id"], db_path=self.dbp), [])

    def test_update_review_missing_raises(self):
        with self.assertRaises(ValueError):
            db.update_review("ghost", review_status="X", reviewer_notes="", db_path=self.dbp)

    def test_detections_roundtrip(self):
        dets = [{"class_name": "fish", "confidence": 0.8, "xyxy": [1, 2, 3, 4]}]
        scan = _make_scan(self.pid, self.dbp, sha256="det", detections=dets)
        fetched = db.get_scan(scan["id"], db_path=self.dbp)
        self.assertEqual(fetched["detections"], dets)

    def test_model_hashes_roundtrip(self):
        mh = {"yolo": "aabbcc", "autoencoder": "ddeeff"}
        scan = _make_scan(self.pid, self.dbp, sha256="mh", model_hashes=mh)
        fetched = db.get_scan(scan["id"], db_path=self.dbp)
        self.assertEqual(fetched["model_hashes"], mh)

    def test_modality_and_model_outputs_roundtrip(self):
        scan = _make_scan(
            self.pid,
            self.dbp,
            sha256="camera-output",
            modality="Underwater camera",
            predicted_modality="Sonar",
            modality_confidence=0.93,
            modality_override=True,
            selected_models=["camera_yolo", "resnet18"],
            classification_error="none",
            model_status={"camera_yolo": "Processed", "autoencoder": "Not applicable"},
            camera_outputs={
                "classifications": {
                    "resnet18": {"class_name": "debris", "score": 0.8}
                }
            },
            camera_annotated_path="camera_annotated.png",
            camera_segmentation_path="camera_segmentation.png",
            unet_overlay_path="unet_overlay.png",
            unet_mask_path="unet_mask.png",
            unet_foreground_coverage=0.25,
        )

        fetched = db.get_scan(scan["id"], db_path=self.dbp)
        self.assertEqual(fetched["modality"], "Underwater camera")
        self.assertEqual(fetched["predicted_modality"], "Sonar")
        self.assertEqual(fetched["modality_confidence"], 0.93)
        self.assertEqual(fetched["modality_override"], 1)
        self.assertEqual(fetched["selected_models"], ["camera_yolo", "resnet18"])
        self.assertEqual(fetched["classification_error"], "none")
        self.assertEqual(fetched["model_status"]["camera_yolo"], "Processed")
        self.assertEqual(
            fetched["camera_outputs"]["classifications"]["resnet18"]["class_name"],
            "debris",
        )
        self.assertEqual(fetched["camera_annotated_path"], "camera_annotated.png")
        self.assertEqual(fetched["unet_foreground_coverage"], 0.25)

    def test_artifact_paths_roundtrip(self):
        scan = _make_scan(
            self.pid,
            self.dbp,
            sha256="artifact-paths",
            original_path="original.png",
            annotated_path="annotated.png",
            reconstruction_path="reconstruction.png",
            heatmap_path="heatmap.png",
            error_map_path="error.npy",
        )

        self.assertEqual(scan["original_path"], "original.png")
        self.assertEqual(scan["annotated_path"], "annotated.png")
        self.assertEqual(scan["reconstruction_path"], "reconstruction.png")
        self.assertEqual(scan["heatmap_path"], "heatmap.png")
        self.assertEqual(scan["error_map_path"], "error.npy")


class TestProjectStats(unittest.TestCase):
    def setUp(self):
        self.dbp = _mkdb()
        self.project = db.create_project("StatsProject", db_path=self.dbp)
        self.pid = self.project["id"]

    def tearDown(self):
        try:
            os.unlink(self.dbp)
        except OSError:
            pass

    def _insert(self, sha: str, category: str = "Pending", mse: float = 0.1,
                 dets: list | None = None, status: str = "Unreviewed") -> dict:
        scan = _make_scan(
            self.pid, self.dbp,
            sha256=sha,
            review_category=category,
            mse=mse,
            detections=dets or [],
        )
        if status != "Unreviewed":
            db.update_review(scan["id"], review_status=status,
                             reviewer_notes="", db_path=self.dbp)
        return scan

    def test_empty_project_stats(self):
        stats = db.get_project_stats(self.pid, db_path=self.dbp)
        self.assertEqual(stats["total_scans"], 0)
        self.assertEqual(stats["flagged"], 0)
        self.assertEqual(stats["reviewed"], 0)
        self.assertIsNone(stats["mean_mse"])
        self.assertIsNone(stats["mean_detections"])

    def test_total_scans(self):
        self._insert("a")
        self._insert("b")
        self.assertEqual(db.get_project_stats(self.pid, db_path=self.dbp)["total_scans"], 2)

    def test_flagged_count(self):
        self._insert("f1", category="Review First")
        self._insert("f2", category="Review")
        self._insert("f3", category="Pending")
        self.assertEqual(db.get_project_stats(self.pid, db_path=self.dbp)["flagged"], 2)

    def test_reviewed_count(self):
        s = self._insert("r1")
        db.update_review(s["id"], review_status="Reviewed", reviewer_notes="", db_path=self.dbp)
        self._insert("r2")  # Unreviewed
        self.assertEqual(db.get_project_stats(self.pid, db_path=self.dbp)["reviewed"], 1)

    def test_by_category(self):
        self._insert("bc1", category="Pending")
        self._insert("bc2", category="Review First")
        stats = db.get_project_stats(self.pid, db_path=self.dbp)
        self.assertEqual(stats["by_category"].get("Pending"), 1)
        self.assertEqual(stats["by_category"].get("Review First"), 1)

    def test_by_class(self):
        dets = [{"class_name": "shipwreck", "confidence": 0.9, "xyxy": []}]
        self._insert("cl1", dets=dets)
        self._insert("cl2", dets=dets)
        stats = db.get_project_stats(self.pid, db_path=self.dbp)
        self.assertEqual(stats["by_class"].get("shipwreck"), 2)

    def test_mean_mse(self):
        self._insert("m1", mse=0.2)
        self._insert("m2", mse=0.4)
        stats = db.get_project_stats(self.pid, db_path=self.dbp)
        self.assertAlmostEqual(stats["mean_mse"], 0.3, places=5)


class TestArtifactCleanup(unittest.TestCase):
    def setUp(self):
        self.dbp = _mkdb()
        self.project = db.create_project("ArtifactProject", db_path=self.dbp)
        self.pid = self.project["id"]
        self._artifacts = tempfile.TemporaryDirectory()
        self.artifact_root = Path(self._artifacts.name)

    def tearDown(self):
        self._artifacts.cleanup()
        try:
            os.unlink(self.dbp)
        except OSError:
            pass

    def test_delete_removes_unreferenced_artifact_inside_root(self) -> None:
        artifact = self.artifact_root / "a.jpg"
        artifact.write_bytes(b"a")
        scan = _make_scan(
            self.pid,
            self.dbp,
            sha256="cleanup-one",
            original_path=str(artifact),
            db_path=self.dbp,
        )
        deleted = db.delete_scan_and_unreferenced_artifacts(
            scan["id"],
            artifact_root=self.artifact_root,
            db_path=self.dbp,
        )
        self.assertTrue(deleted)
        self.assertFalse(artifact.exists())

    def test_delete_preserves_artifact_referenced_by_another_scan(self) -> None:
        artifact = self.artifact_root / "shared.jpg"
        artifact.write_bytes(b"shared")
        first = _make_scan(
            self.pid,
            self.dbp,
            sha256="cleanup-first",
            original_path=str(artifact),
            db_path=self.dbp,
        )
        second = _make_scan(
            self.pid,
            self.dbp,
            sha256="cleanup-second",
            original_path=str(artifact),
            db_path=self.dbp,
        )
        deleted = db.delete_scan_and_unreferenced_artifacts(
            first["id"],
            artifact_root=self.artifact_root,
            db_path=self.dbp,
        )
        self.assertTrue(deleted)
        self.assertTrue(artifact.exists())
        self.assertIsNotNone(db.get_scan(second["id"], db_path=self.dbp))

    def test_delete_never_removes_artifact_outside_root(self) -> None:
        with tempfile.TemporaryDirectory() as outside_directory:
            outside = Path(outside_directory) / "outside.jpg"
            outside.write_bytes(b"outside")
            scan = _make_scan(
                self.pid,
                self.dbp,
                sha256="cleanup-outside",
                original_path=str(outside),
                db_path=self.dbp,
            )
            deleted = db.delete_scan_and_unreferenced_artifacts(
                scan["id"],
                artifact_root=self.artifact_root,
                db_path=self.dbp,
            )
            self.assertTrue(deleted)
            self.assertTrue(outside.exists())


class TestSearchScans(unittest.TestCase):
    def setUp(self):
        self.dbp = _mkdb()
        self.project = db.create_project("SearchProject", db_path=self.dbp)
        self.pid = self.project["id"]
        _make_scan(self.pid, self.dbp, sha256="ss1", filename="SONAR_001.jpg")
        _make_scan(self.pid, self.dbp, sha256="ss2", filename="sonar_002.jpg")
        _make_scan(self.pid, self.dbp, sha256="ss3", filename="RADAR_001.jpg")

    def tearDown(self):
        try:
            os.unlink(self.dbp)
        except OSError:
            pass

    def test_search_case_insensitive(self):
        results = db.search_scans(self.pid, "sonar", db_path=self.dbp)
        self.assertEqual(len(results), 2)

    def test_search_no_match(self):
        results = db.search_scans(self.pid, "lidar", db_path=self.dbp)
        self.assertEqual(results, [])

    def test_search_partial_match(self):
        results = db.search_scans(self.pid, "radar", db_path=self.dbp)
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0]["filename"], "RADAR_001.jpg")

    def test_search_scoped_to_project(self):
        p2 = db.create_project("OtherProject", db_path=self.dbp)
        _make_scan(p2["id"], self.dbp, sha256="other", filename="sonar_999.jpg")
        results = db.search_scans(self.pid, "sonar", db_path=self.dbp)
        # Only 2 from the original project, not 3
        self.assertEqual(len(results), 2)


class TestCascadeDelete(unittest.TestCase):
    def setUp(self):
        self.dbp = _mkdb()

    def tearDown(self):
        try:
            os.unlink(self.dbp)
        except OSError:
            pass

    def test_cascade_removes_all_scans(self):
        p = db.create_project("CascadeTest", db_path=self.dbp)
        pid = p["id"]
        for i in range(5):
            _make_scan(pid, self.dbp, sha256=f"cas{i}", filename=f"img{i}.jpg")
        self.assertEqual(len(db.list_scans(pid, db_path=self.dbp)), 5)
        db.delete_project(pid, db_path=self.dbp)
        self.assertEqual(db.list_scans(pid, db_path=self.dbp), [])

    def test_cascade_does_not_affect_other_projects(self):
        p1 = db.create_project("P1", db_path=self.dbp)
        p2 = db.create_project("P2", db_path=self.dbp)
        _make_scan(p1["id"], self.dbp, sha256="p1s1")
        _make_scan(p2["id"], self.dbp, sha256="p2s1")
        db.delete_project(p1["id"], db_path=self.dbp)
        self.assertEqual(len(db.list_scans(p2["id"], db_path=self.dbp)), 1)


if __name__ == "__main__":
    unittest.main()
