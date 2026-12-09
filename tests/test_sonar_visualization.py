from __future__ import annotations

import unittest

import numpy as np
import plotly.graph_objects as go

from ui.sonar_visualization import (
    SELECTION_COLOR,
    build_digital_twin_figure,
    build_error_heatmap_figure,
    build_sonar_surface_figure,
    intensity_surface_grid,
    selected_detection_from_points,
)


class SonarVisualizationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.image = np.zeros((100, 200, 3), dtype=np.uint8)
        self.detections = [
            {
                "class_id": 2,
                "class_name": "shipwreck",
                "confidence": 0.91,
                "xyxy": [20, 10, 60, 30],
            },
            {
                "class_id": 3,
                "class_name": "ghost_net",
                "confidence": 0.74,
                "xyxy": [100, 40, 160, 80],
            },
        ]

    def test_surface_grid_is_normalized_and_bounded(self) -> None:
        image = np.array([[0, 64], [128, 255]], dtype=np.uint8)
        x, y, intensity = intensity_surface_grid(image, max_dimension=2)

        self.assertEqual(intensity.shape, (2, 2))
        np.testing.assert_array_equal(x, [0, 1])
        np.testing.assert_array_equal(y, [0, 1])
        np.testing.assert_allclose(intensity, image / 255)

    def test_surface_smoothing_reduces_noise_without_erasing_a_target(self) -> None:
        rng = np.random.default_rng(42)
        source = np.full((64, 96), 0.2, dtype=np.float32)
        source[20:44, 36:60] = 0.95
        source += rng.normal(0, 0.025, source.shape).astype(np.float32)
        source = np.clip(source, 0, 1)

        _, _, smoothed = intensity_surface_grid(source)

        self.assertLess(
            float(np.std(smoothed[5:16, 5:28])),
            float(np.std(source[5:16, 5:28])),
        )
        self.assertGreater(
            float(np.mean(smoothed[24:40, 40:56])),
            float(np.mean(smoothed[24:40, 28:34])) + 0.5,
        )

    def test_sonar_surface_uses_source_boxes_and_real_labels(self) -> None:
        figure = build_sonar_surface_figure(
            self.image,
            self.detections,
            selected_detection_index=1,
        )
        detection_trace = next(trace for trace in figure.data if trace.name == "YOLO detections")
        box_trace = next(trace for trace in figure.data if trace.name == "YOLO box · shipwreck")

        np.testing.assert_allclose(detection_trace.x, [40, 130])
        np.testing.assert_allclose(detection_trace.y, [20, 60])
        self.assertEqual(list(box_trace.x), [20, 60, 60, 20, 20])
        self.assertEqual(list(box_trace.y), [10, 10, 30, 30, 10])
        self.assertEqual(list(detection_trace.marker.size), [7, 15])
        selected_box = next(
            trace for trace in figure.data if trace.name == "YOLO box · ghost net"
        )
        self.assertEqual(selected_box.line.color, SELECTION_COLOR)
        self.assertEqual(selected_box.line.width, 7)
        self.assertEqual(figure.layout.scene.dragmode, "orbit")
        self.assertEqual(figure.layout.scene.camera.projection.type, "perspective")
        self.assertEqual(figure.layout.meta["selectable_trace_index"], len(figure.data) - 1)

    def test_digital_twin_only_places_supplied_detections(self) -> None:
        figure = build_digital_twin_figure(
            self.image,
            self.detections,
            selected_detection_index=1,
        )
        shipwreck_hull = next(
            trace for trace in figure.data if trace.name == "shipwreck · simulated hull"
        )
        shipwreck_superstructure = next(
            trace
            for trace in figure.data
            if trace.name == "shipwreck · simulated superstructure"
        )
        net_mesh = next(
            trace for trace in figure.data if trace.name == "ghost net · simulated net mesh"
        )
        net_strands = next(
            trace for trace in figure.data if trace.name == "ghost net · simulated strands"
        )
        marker_trace = next(trace for trace in figure.data if trace.name == "YOLO detections")

        self.assertIsInstance(shipwreck_hull, go.Mesh3d)
        self.assertIsInstance(shipwreck_superstructure, go.Mesh3d)
        self.assertIsInstance(net_mesh, go.Mesh3d)
        self.assertIsInstance(net_strands, go.Scatter3d)
        self.assertEqual(shipwreck_hull.meta["detection_index"], 0)
        self.assertEqual(net_mesh.meta["detection_index"], 1)
        self.assertAlmostEqual(min(shipwreck_hull.x), 20)
        self.assertAlmostEqual(max(shipwreck_hull.x), 60)
        self.assertTrue(all(10 <= y <= 30 for y in shipwreck_hull.y))
        self.assertAlmostEqual(min(net_mesh.x), 100)
        self.assertAlmostEqual(max(net_mesh.x), 160)
        self.assertAlmostEqual(min(net_mesh.y), 40)
        self.assertAlmostEqual(max(net_mesh.y), 80)
        self.assertEqual(net_mesh.color, SELECTION_COLOR)
        self.assertEqual(net_strands.line.color, SELECTION_COLOR)
        self.assertEqual(len(marker_trace.x), len(self.detections))
        self.assertEqual(list(marker_trace.marker.size), [8, 16])
        self.assertEqual(list(marker_trace.marker.color)[1], SELECTION_COLOR)
        self.assertIn("not depth", figure.layout.scene.zaxis.title.text)
        self.assertEqual(figure.layout.scene.dragmode, "orbit")

        selected_shipwreck = build_digital_twin_figure(
            self.image,
            self.detections,
            selected_detection_index=0,
        )
        selected_hull = next(
            trace for trace in selected_shipwreck.data if trace.name == "shipwreck · simulated hull"
        )
        selected_superstructure = next(
            trace
            for trace in selected_shipwreck.data
            if trace.name == "shipwreck · simulated superstructure"
        )
        self.assertEqual(selected_hull.color, SELECTION_COLOR)
        self.assertEqual(selected_superstructure.color, SELECTION_COLOR)

        empty_figure = build_digital_twin_figure(self.image, [])
        self.assertFalse(any(isinstance(trace, go.Mesh3d) for trace in empty_figure.data))
        empty_markers = next(trace for trace in empty_figure.data if trace.name == "YOLO detections")
        self.assertEqual(len(empty_markers.x), 0)

    def test_digital_twin_uses_class_geometry_and_distinguishes_yolo_outputs(self) -> None:
        detections = [
            *self.detections,
            {
                "class_id": 1,
                "class_name": "submarine_pipeline",
                "confidence": 0.88,
                "xyxy": [15, 44, 185, 54],
            },
            {
                "class_id": 4,
                "class_name": "mine_cylinder",
                "confidence": 0.79,
                "xyxy": [20, 60, 75, 88],
            },
            {
                "class_id": 0,
                "class_name": "crab_pot",
                "confidence": 0.83,
                "xyxy": [115, 10, 160, 38],
            },
        ]
        figure = build_digital_twin_figure(
            self.image,
            detections,
            selected_detection_index=2,
        )

        pipeline = next(
            trace for trace in figure.data
            if trace.name == "pipeline · simulated cylindrical body"
        )
        pipeline_box = next(
            trace for trace in figure.data
            if trace.name == "YOLO bbox · submarine pipeline · actual source pixels"
        )
        mine = next(
            trace for trace in figure.data
            if trace.name == "mine cylinder · simulated rounded body"
        )
        crab_pot = next(
            trace for trace in figure.data
            if trace.name == "crab pot · simulated framed trap and netting"
        )
        seabed = next(
            trace for trace in figure.data
            if trace.name == "Illustrative seabed · sonar-textured relief"
        )
        markers = next(trace for trace in figure.data if trace.name == "YOLO detections")

        self.assertIsInstance(pipeline, go.Mesh3d)
        self.assertIsInstance(mine, go.Mesh3d)
        self.assertIsInstance(crab_pot, go.Scatter3d)
        self.assertEqual(pipeline.meta["detection_index"], 2)
        self.assertEqual(pipeline.color, SELECTION_COLOR)
        self.assertEqual(pipeline_box.meta["role"], "model_output")
        self.assertEqual(list(pipeline_box.x), [15, 185, 185, 15, 15])
        self.assertEqual(list(pipeline_box.y), [44, 44, 54, 54, 44])
        self.assertAlmostEqual(min(pipeline.x), 15)
        self.assertAlmostEqual(max(pipeline.x), 185)
        self.assertAlmostEqual(min(mine.x), 20)
        self.assertAlmostEqual(max(mine.x), 75)
        self.assertEqual(crab_pot.meta["detection_index"], 4)
        self.assertIsInstance(seabed, go.Surface)
        self.assertGreater(float(np.ptp(seabed.z)), 1.0)
        self.assertEqual(markers.mode, "markers")
        self.assertEqual(markers.meta["role"], "model_output")
        self.assertEqual(len(markers.x), len(detections))
        self.assertIn("not depth", figure.layout.scene.zaxis.title.text)
        self.assertEqual(figure.layout.scene.dragmode, "orbit")
        self.assertAlmostEqual(figure.layout.scene.camera.eye.y, -1.85)
        self.assertEqual(figure.layout.scene.camera.projection.type, "orthographic")
        self.assertEqual(figure.layout.scene.aspectratio.z, 0.25)

    def test_error_heatmap_is_separate_and_keeps_autoencoder_values(self) -> None:
        error_map = np.array([[0.01, 0.02], [0.03, 0.04]])
        figure = build_error_heatmap_figure(error_map)

        self.assertEqual(len(figure.data), 1)
        self.assertIsInstance(figure.data[0], go.Heatmap)
        np.testing.assert_allclose(figure.data[0].z, error_map)
        self.assertEqual(figure.data[0].name, "Autoencoder error")
        self.assertEqual(
            [color for _, color in figure.data[0].colorscale],
            ["#2B0A0E", "#7A1725", "#C52D3A", "#EB5A55", "#FFD0B5"],
        )
        self.assertEqual(figure.layout.width, 560)
        self.assertEqual(figure.layout.height, 560)
        self.assertEqual(figure.layout.xaxis.scaleanchor, "y")
        self.assertEqual(figure.layout.xaxis.constrain, "domain")
        self.assertEqual(figure.layout.yaxis.autorange, "reversed")

    def test_plot_selection_maps_to_original_detection_index(self) -> None:
        points = [
            {"curve_number": 2, "point_index": 0},
            {"curve_number": 4, "point_index": 1},
        ]

        selected = selected_detection_from_points(points, [2, 8], selectable_trace_index=4)
        self.assertEqual(selected, 8)
        self.assertIsNone(
            selected_detection_from_points(
                [{"curve_number": 2, "point_index": 0}],
                [2, 8],
                selectable_trace_index=4,
            )
        )


if __name__ == "__main__":
    unittest.main()
