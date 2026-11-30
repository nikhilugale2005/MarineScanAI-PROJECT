from __future__ import annotations

import unittest
from pathlib import Path
import tomllib

from ui.theme import (
    BRAND_COLORS,
    CLASS_COLORS,
    CLASS_COLORS_BY_ID,
    DARK_THEME,
    LIGHT_THEME,
    PLOTLY_TEMPLATE,
    matplotlib_style,
    plotly_template,
    theme_css,
)


ROOT = Path(__file__).resolve().parents[1]


class DesignSystemTests(unittest.TestCase):
    def test_requested_palette_drives_brand_and_class_colors(self) -> None:
        expected_palette = [
            "#3D9791",
            "#F3A51A",
            "#D7BE94",
            "#A54832",
            "#7A5A43",
        ]
        self.assertEqual(
            [
                BRAND_COLORS["teal"],
                BRAND_COLORS["golden_orange"],
                BRAND_COLORS["sand"],
                BRAND_COLORS["burnt_sienna"],
                BRAND_COLORS["sepia"],
            ],
            expected_palette,
        )
        self.assertEqual(list(CLASS_COLORS.values()), expected_palette)

    def test_class_palette_is_complete_and_distinct(self) -> None:
        expected_classes = {
            "submarine_pipeline",
            "shipwreck",
            "ghost_net",
            "mine_cylinder",
            "crab_pot",
        }
        self.assertEqual(set(CLASS_COLORS), expected_classes)
        self.assertEqual(len(set(CLASS_COLORS.values())), len(expected_classes))
        self.assertEqual(set(CLASS_COLORS_BY_ID.values()), set(CLASS_COLORS.values()))

    def test_plotly_templates_follow_light_and_dark_tokens(self) -> None:
        self.assertEqual(PLOTLY_TEMPLATE["layout"]["paper_bgcolor"], LIGHT_THEME["background"])
        dark_layout = plotly_template(dark_mode=True)["layout"]
        self.assertEqual(dark_layout["paper_bgcolor"], DARK_THEME["background"])
        self.assertEqual(dark_layout["font"]["color"], DARK_THEME["text"])
        self.assertEqual(dark_layout["colorway"], list(CLASS_COLORS.values()))

    def test_matplotlib_style_and_presentation_css(self) -> None:
        self.assertEqual(matplotlib_style()["axes.facecolor"], LIGHT_THEME["surface"])
        self.assertEqual(matplotlib_style(dark_mode=True)["axes.facecolor"], DARK_THEME["surface"])
        self.assertIn("font-size: 112.5%", theme_css(presentation_mode=True))
        self.assertIn(DARK_THEME["background"], theme_css(dark_mode=True))

    def test_streamlit_config_uses_shared_class_colors_in_both_modes(self) -> None:
        config = tomllib.loads((ROOT / ".streamlit" / "config.toml").read_text(encoding="utf-8"))
        expected = list(CLASS_COLORS.values())
        self.assertEqual(config["theme"]["chartCategoricalColors"][:5], expected)
        self.assertEqual(config["theme"]["dark"]["chartCategoricalColors"][:5], expected)
        self.assertEqual(config["theme"]["light"]["primaryColor"], BRAND_COLORS["primary"])
        self.assertEqual(config["theme"]["dark"]["primaryColor"], DARK_THEME["primary"])
        self.assertIn("light", config["theme"])
        self.assertIn("dark", config["theme"])


if __name__ == "__main__":
    unittest.main()
