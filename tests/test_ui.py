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
            BRAND_COLORS["cyan"],
            BRAND_COLORS["golden_orange"],
            BRAND_COLORS["ghost"],
            BRAND_COLORS["burnt_sienna"],
            BRAND_COLORS["sea_green"],
        ]
        self.assertEqual(BRAND_COLORS["midnight"], "#071521")
        self.assertEqual(BRAND_COLORS["teal"], "#45BDB9")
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
        shared_css = theme_css(dark_mode=True)
        self.assertIn(".st-key-marine-sidebar-brand", shared_css)
        self.assertIn("[data-testid=\"stDataFrame\"]", shared_css)
        self.assertNotIn("#2D2924", shared_css)

    def test_streamlit_config_uses_shared_class_colors_in_both_modes(self) -> None:
        config = tomllib.loads((ROOT / ".streamlit" / "config.toml").read_text(encoding="utf-8"))
        self.assertEqual(config["server"]["address"], "127.0.0.1")
        self.assertEqual(config["theme"]["baseFontSize"], 16)
        self.assertEqual(len(config["theme"]["headingFontSizes"]), 6)
        expected = list(CLASS_COLORS.values())
        self.assertEqual(config["theme"]["base"], "dark")
        self.assertEqual(config["theme"]["backgroundColor"], DARK_THEME["background"])
        self.assertEqual(config["theme"]["secondaryBackgroundColor"], DARK_THEME["surface"])
        self.assertEqual(config["theme"]["textColor"], DARK_THEME["text"])
        self.assertEqual(config["theme"]["chartCategoricalColors"][:5], expected)
        self.assertEqual(config["theme"]["dark"]["chartCategoricalColors"][:5], expected)
        self.assertEqual(config["theme"]["light"]["primaryColor"], LIGHT_THEME["primary"])
        self.assertEqual(config["theme"]["dark"]["primaryColor"], DARK_THEME["primary"])
        self.assertEqual(config["theme"]["light"]["backgroundColor"], LIGHT_THEME["background"])
        self.assertIn("light", config["theme"])
        self.assertIn("dark", config["theme"])


if __name__ == "__main__":
    unittest.main()
