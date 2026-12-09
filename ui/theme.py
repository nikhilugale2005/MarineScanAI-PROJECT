from __future__ import annotations

from cycler import cycler
import matplotlib as mpl
from matplotlib.colors import LinearSegmentedColormap


BRAND_COLORS = {
    "midnight": "#071521",
    "ocean_mid": "#173C51",
    "teal": "#45BDB9",
    "primary": "#2A9FA4",
    "cyan": "#78D5E4",
    "sea_green": "#70C7A3",
    "golden_orange": "#D7AE72",
    "burnt_sienna": "#E57D77",
    "sepia": "#B99A7B",
    "sand": "#B8C8D2",
    "ghost": "#A8B9CE",
    "ink": "#172A38",
    "background": "#071521",
    "surface": "#0D1F2D",
    "surface_alt": "#122838",
    "border": "#294454",
    "shadow": "rgba(0, 0, 0, 0.28)",
}

CLASS_COLORS = {
    "submarine_pipeline": BRAND_COLORS["cyan"],
    "shipwreck": BRAND_COLORS["golden_orange"],
    "ghost_net": BRAND_COLORS["ghost"],
    "mine_cylinder": BRAND_COLORS["burnt_sienna"],
    "crab_pot": BRAND_COLORS["sea_green"],
}
CLASS_COLORS_BY_ID = {
    class_id: CLASS_COLORS[class_name]
    for class_id, class_name in enumerate(
        ("crab_pot", "submarine_pipeline", "shipwreck", "ghost_net", "mine_cylinder")
    )
}
ERROR_COLORS = (
    BRAND_COLORS["midnight"],
    BRAND_COLORS["ocean_mid"],
    BRAND_COLORS["teal"],
    BRAND_COLORS["cyan"],
    BRAND_COLORS["golden_orange"],
)
SONAR_COLORS = (
    BRAND_COLORS["midnight"],
    BRAND_COLORS["ocean_mid"],
    BRAND_COLORS["teal"],
    BRAND_COLORS["sea_green"],
    BRAND_COLORS["golden_orange"],
)
ERROR_CMAP = LinearSegmentedColormap.from_list(
    "marine_reconstruction_error",
    ERROR_COLORS,
)

LIGHT_THEME = {
    "background": "#EAF5FC",
    "surface": "#FFFFFF",
    "surface_alt": "#F0F8FD",
    "text": "#0B2D4A",
    "muted_text": "#4C6B85",
    "border": "#CDE2EF",
    "shadow": "rgba(23, 76, 112, 0.10)",
    "primary": "#087FA8",
    "button_text": "#FFFFFF",
    "sidebar": "#073657",
    "sidebar_surface": "#104B72",
    "sidebar_group": "#0C4167",
    "sidebar_group_alt": "#104B72",
    "sidebar_group_analytics": "#15547A",
    "sidebar_text": "#E8F0F4",
    "background_glow": "rgba(38, 157, 205, 0.09)",
    "warm_glow": "rgba(215, 174, 114, 0.025)",
}
DARK_THEME = {
    "background": BRAND_COLORS["midnight"],
    "surface": BRAND_COLORS["surface"],
    "surface_alt": BRAND_COLORS["surface_alt"],
    "text": "#E5EEF3",
    "muted_text": "#9FB3BF",
    "border": BRAND_COLORS["border"],
    "shadow": "rgba(0, 0, 0, 0.30)",
    "primary": "#52C5C2",
    "button_text": "#061722",
    "sidebar": "#06121D",
    "sidebar_surface": "#102838",
    "sidebar_group": "#0A1B28",
    "sidebar_group_alt": "#0D2331",
    "sidebar_group_analytics": "#102939",
    "sidebar_text": "#E5EEF3",
    "background_glow": "rgba(69, 189, 185, 0.055)",
    "warm_glow": "rgba(215, 174, 114, 0.025)",
}

TABLE_STATUS_COLORS = {
    "light": {
        "Unreviewed": ("#E9F0F4", "#607889"),
        "Confirmed": ("#F5E6E8", "#783441"),
        "Rejected": ("#E4F0E8", "#2D6548"),
        "Uncertain": ("#F5EEDC", "#705820"),
        "High": ("#F5E6E8", "#783441"),
        "Medium": ("#F5EEDC", "#705820"),
        "Low": ("#E4F0E8", "#2D6548"),
    },
    "dark": {
        "Unreviewed": ("#1D3340", "#9FB3BF"),
        "Confirmed": ("#40272E", "#F2B9C2"),
        "Rejected": ("#1D392F", "#A4D9BD"),
        "Uncertain": ("#3B3422", "#E8CF91"),
        "High": ("#40272E", "#F2B9C2"),
        "Medium": ("#3B3422", "#E8CF91"),
        "Low": ("#1D392F", "#A4D9BD"),
    },
}


def class_color(class_name: str) -> str:
    """Return the shared class color, using teal for unknown labels."""
    return CLASS_COLORS.get(class_name, BRAND_COLORS["primary"])


def matplotlib_style(dark_mode: bool = False) -> dict:
    """Return Matplotlib defaults matching the active MarineScanAI theme."""
    theme = DARK_THEME if dark_mode else LIGHT_THEME
    return {
        "figure.facecolor": theme["background"],
        "savefig.facecolor": theme["background"],
        "axes.facecolor": theme["surface"],
        "axes.edgecolor": theme["border"],
        "axes.labelcolor": theme["text"],
        "axes.titlecolor": theme["text"],
        "axes.titleweight": "semibold",
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": theme["border"],
        "grid.alpha": 0.4,
        "text.color": theme["text"],
        "xtick.color": theme["text"],
        "ytick.color": theme["text"],
        "font.family": "sans-serif",
        "font.sans-serif": ["Inter", "Segoe UI", "DejaVu Sans"],
        "axes.prop_cycle": cycler(color=list(CLASS_COLORS.values())),
    }


def plotly_template(dark_mode: bool = False) -> dict:
    """Return a Plotly-compatible template layout using the shared palette."""
    theme = DARK_THEME if dark_mode else LIGHT_THEME
    return {
        "layout": {
            "paper_bgcolor": theme["background"],
            "plot_bgcolor": theme["surface"],
            "font": {
                "family": "Inter, Segoe UI, sans-serif",
                "color": theme["text"],
                "size": 12,
            },
            "colorway": list(CLASS_COLORS.values()),
            "xaxis": {
                "gridcolor": theme["border"],
                "linecolor": theme["border"],
                "zerolinecolor": theme["border"],
                "ticks": "outside",
            },
            "yaxis": {
                "gridcolor": theme["border"],
                "linecolor": theme["border"],
                "zerolinecolor": theme["border"],
                "ticks": "outside",
            },
            "legend": {
                "bgcolor": theme["surface"],
                "bordercolor": theme["border"],
                "borderwidth": 1,
            },
            "hoverlabel": {
                "bgcolor": theme["surface"],
                "bordercolor": theme["border"],
                "font": {"color": theme["text"]},
            },
        }
    }


PLOTLY_TEMPLATE = plotly_template()
PLOTLY_DARK_TEMPLATE = plotly_template(dark_mode=True)


def theme_css(*, dark_mode: bool = False, presentation_mode: bool = False) -> str:
    """Build the shared component styles that complement Streamlit's theme tokens."""
    theme = DARK_THEME if dark_mode else LIGHT_THEME
    root_size = "112.5%" if presentation_mode else "100%"
    color_scheme = "dark" if dark_mode else "light"
    background_layer = (
        "linear-gradient(rgba(4, 16, 26, 0.90), rgba(4, 16, 26, 0.93))"
        if dark_mode
        else "linear-gradient(rgba(234, 245, 252, 0.22), rgba(234, 245, 252, 0.34))"
    )
    return f"""
    <style>
    :root {{
        --marine-background: {theme["background"]};
        --marine-surface: {theme["surface"]};
        --marine-surface-alt: {theme["surface_alt"]};
        --marine-text: {theme["text"]};
        --marine-muted-text: {theme["muted_text"]};
        --marine-border: {theme["border"]};
        --marine-primary: {theme["primary"]};
        --marine-teal: {BRAND_COLORS["teal"]};
        --marine-cyan: {BRAND_COLORS["cyan"]};
        --marine-sand: {BRAND_COLORS["sand"]};
        --marine-sidebar: {theme["sidebar"]};
        --marine-sidebar-surface: {theme["sidebar_surface"]};
        --marine-sidebar-text: {theme["sidebar_text"]};
        --marine-button-text: {theme["button_text"]};
        --marine-danger: {BRAND_COLORS["burnt_sienna"]};
        --marine-success: {BRAND_COLORS["sea_green"]};
        --marine-warning: {BRAND_COLORS["golden_orange"]};
        color-scheme: {color_scheme};
        font-size: {root_size};
    }}
    html, body, [data-testid="stAppViewContainer"] {{
        background: var(--marine-background);
        color: var(--marine-text);
        font-family: Inter, "Segoe UI", Aptos, Arial, sans-serif;
    }}
    [data-testid="stAppViewContainer"] {{
        background-color: var(--marine-background);
        background-image: {background_layer}, url("/app/static/marine-wave-background.svg");
        background-position: center top;
        background-size: cover;
        background-attachment: fixed;
    }}
    [data-testid="stMain"] {{
        background: transparent;
    }}
    [data-testid="stHeader"] {{
        background: transparent;
    }}
    [data-testid="stMainBlockContainer"] {{
        max-width: 1680px;
        padding: 1.25rem clamp(1rem, 3vw, 2.5rem) 2rem;
    }}
    [data-testid="stSidebar"] {{
        background: linear-gradient(180deg, color-mix(in srgb, var(--marine-sidebar) 88%, #0D5780), var(--marine-sidebar) 72%);
        border-right: 1px solid var(--marine-border);
    }}
    [data-testid="stSidebar"] > div:first-child {{
        background: transparent;
    }}
    [data-testid="stSidebar"] * {{
        color: var(--marine-sidebar-text);
    }}
    [data-testid="stSidebar"] [data-testid="stCaptionContainer"] {{
        color: var(--marine-muted-text);
    }}
    .st-key-marine-sidebar-brand {{
        background: transparent;
        border: 0;
        border-radius: 0;
        margin: 0.1rem 0 0.6rem;
        padding: 0.45rem 0.55rem 0.6rem;
    }}
    .st-key-marine-sidebar-brand [data-testid="stImage"] img {{
        border: 0;
        border-radius: 0.55rem;
        box-shadow: none;
        max-width: 100%;
    }}
    .st-key-marine-sidebar-brand [data-testid="stCaptionContainer"] {{
        letter-spacing: 0.08em;
        text-align: center;
        text-transform: uppercase;
    }}
    [data-testid="stSidebar"] hr {{
        border-color: var(--marine-border);
        margin: 0.55rem 0 0.8rem;
    }}
    .st-key-nav-batch-group,
    .st-key-nav-image-group,
    .st-key-nav-analytics-group {{
        background: color-mix(in srgb, var(--marine-sidebar-surface) 68%, transparent);
        border: 1px solid color-mix(in srgb, var(--marine-sidebar-text) 10%, transparent);
        border-radius: 0.75rem;
        margin: 0.55rem 0;
        padding: 0.35rem 0.55rem;
    }}
    .st-key-nav-batch-group [data-testid="stCaptionContainer"],
    .st-key-nav-image-group [data-testid="stCaptionContainer"],
    .st-key-nav-analytics-group [data-testid="stCaptionContainer"] {{
        font-size: 0.68rem;
        font-weight: 700;
        letter-spacing: 0.11em;
        text-transform: uppercase;
    }}
    h1, h2, h3, h4 {{
        color: var(--marine-text) !important;
        font-family: Inter, "Segoe UI", Aptos, Arial, sans-serif;
        letter-spacing: -0.025em;
    }}
    h1 {{
        font-size: clamp(1.8rem, 2.8vw, 2.3rem) !important;
        font-weight: 700 !important;
    }}
    h2 {{
        font-size: clamp(1.35rem, 2vw, 1.65rem) !important;
        font-weight: 650 !important;
    }}
    h3, h4 {{
        font-size: 1.05rem !important;
        font-weight: 650 !important;
    }}
    p, label, [data-testid="stMarkdownContainer"] {{
        color: var(--marine-text);
    }}
    [data-testid="stCaptionContainer"], small {{
        color: var(--marine-muted-text);
    }}
    a {{
        color: var(--marine-cyan);
    }}
    code, pre {{
        background: var(--marine-surface-alt);
        border-radius: 0.35rem;
        color: var(--marine-text);
    }}
    [data-testid="stVerticalBlockBorderWrapper"] {{
        background: color-mix(in srgb, var(--marine-surface) 86%, transparent);
        border-color: var(--marine-border);
        border-radius: 0.9rem;
        box-shadow: none;
        backdrop-filter: blur(14px) saturate(125%);
        -webkit-backdrop-filter: blur(14px) saturate(125%);
    }}
    [data-testid="stMetric"] {{
        background: color-mix(in srgb, var(--marine-surface) 88%, transparent);
        border: 1px solid var(--marine-border);
        border-top: 2px solid var(--marine-primary);
        border-radius: 0.8rem;
        min-height: 5.2rem;
        padding: 0.7rem 0.8rem;
    }}
    [data-testid="stMetricLabel"] {{
        color: var(--marine-muted-text);
        font-size: 0.78rem;
        font-weight: 550;
    }}
    [data-testid="stMetricValue"] {{
        color: var(--marine-text);
        font-weight: 700;
    }}
    .st-key-marine-page-heading {{
        background: linear-gradient(110deg, color-mix(in srgb, var(--marine-surface) 92%, transparent), color-mix(in srgb, var(--marine-surface-alt) 88%, transparent));
        border: 1px solid var(--marine-border);
        border-left: 4px solid var(--marine-primary);
        border-radius: 1rem;
        box-shadow: 0 10px 26px {theme["shadow"]};
        backdrop-filter: blur(12px) saturate(130%);
        -webkit-backdrop-filter: blur(12px) saturate(130%);
        margin: 0.1rem 0 1.1rem;
        padding: 0.8rem 1.15rem;
    }}
    .st-key-marine-page-heading [data-testid="stVerticalBlock"] {{
        gap: 0.25rem;
    }}
    .st-key-marine-page-heading h1 {{
        line-height: 1.15;
        margin: 0;
    }}
    .marine-page-eyebrow {{
        color: var(--marine-primary);
        font-size: 0.68rem;
        font-weight: 700;
        letter-spacing: 0.14em;
        text-transform: uppercase;
    }}
    .st-key-marine-dashboard-hero {{
        background:
            radial-gradient(ellipse at 100% 0%, color-mix(in srgb, var(--marine-cyan) 12%, transparent), transparent 34%),
            linear-gradient(125deg, color-mix(in srgb, var(--marine-primary) 5%, var(--marine-surface)), color-mix(in srgb, var(--marine-surface) 90%, transparent) 68%);
        border: 1px solid var(--marine-border);
        border-left: 4px solid var(--marine-cyan);
        border-radius: 1.1rem;
        backdrop-filter: blur(16px) saturate(140%);
        -webkit-backdrop-filter: blur(16px) saturate(140%);
        box-shadow: 0 16px 36px {theme["shadow"]};
        margin: 0.15rem 0 1.2rem;
        overflow: hidden;
        padding: 1.2rem 1.25rem;
    }}
    .st-key-marine-dashboard-hero h1 {{
        font-size: clamp(2rem, 3.2vw, 3rem) !important;
        font-weight: 750 !important;
        letter-spacing: -0.045em;
        line-height: 1.08;
        max-width: 34rem;
        margin: 0.35rem 0 0.65rem;
    }}
    .st-key-marine-dashboard-hero [data-testid="stMarkdownContainer"] p {{
        color: var(--marine-muted-text);
        font-size: 1rem;
        line-height: 1.65;
        max-width: 38rem;
    }}
    .marine-sonar-art {{
        background:
            linear-gradient(rgba(111, 157, 170, 0.10) 1px, transparent 1px),
            linear-gradient(90deg, rgba(111, 157, 170, 0.10) 1px, transparent 1px),
            radial-gradient(ellipse at 75% 50%, rgba(82, 197, 194, 0.13), transparent 42%),
            linear-gradient(145deg, #102b3a, #081722);
        background-size: 2rem 2rem, 2rem 2rem, auto, auto;
        border: 1px solid var(--marine-border);
        border-radius: 1rem;
        box-shadow: 0 16px 26px {theme["shadow"]};
        height: 18rem;
        overflow: hidden;
        position: relative;
        width: 100%;
    }}
    .marine-sonar-art::before {{
        background:
            conic-gradient(from 226deg at center, transparent 0deg, rgba(82, 197, 194, 0.04) 0deg, rgba(112, 224, 211, 0.32) 44deg, transparent 45deg),
            repeating-radial-gradient(circle at center, transparent 0 23px, rgba(98, 200, 200, 0.35) 24px 25px, transparent 26px 47px),
            radial-gradient(circle at center, rgba(85, 216, 207, 0.18), transparent 66%);
        border: 1px solid rgba(98, 200, 200, 0.32);
        border-radius: 50%;
        content: "";
        height: 17rem;
        position: absolute;
        right: -2rem;
        top: 50%;
        transform: translateY(-50%);
        width: 17rem;
    }}
    .marine-sonar-art::after {{
        background: #74e5d4;
        border: 7px solid rgba(240, 201, 135, 0.18);
        border-radius: 50%;
        box-shadow: 0 0 0 1px rgba(240, 201, 135, 0.9), 0 0 25px rgba(240, 201, 135, 0.65);
        content: "";
        height: 0.55rem;
        position: absolute;
        right: 23%;
        top: 33%;
        width: 0.55rem;
    }}
    .marine-sonar-art-heading,
    .marine-sonar-art-footer {{
        color: #9db8c3;
        font-size: 0.67rem;
        font-weight: 650;
        letter-spacing: 0.14em;
        position: absolute;
        text-transform: uppercase;
        z-index: 1;
    }}
    .marine-sonar-art-heading {{
        color: #8fd9d5;
        left: 1.1rem;
        top: 1.1rem;
    }}
    .marine-sonar-art-heading span {{
        color: #f0c987;
        padding: 0 0.3rem;
    }}
    .marine-sonar-art-footer {{
        bottom: 1.2rem;
        display: flex;
        justify-content: space-between;
        left: 1.1rem;
        right: 1.1rem;
    }}
    .marine-sonar-art-footer b {{
        color: #f0c987;
        font-weight: 700;
    }}
    .st-key-marine-dashboard-metrics [data-testid="stMetric"] {{
        background: linear-gradient(145deg, color-mix(in srgb, var(--marine-surface) 92%, transparent), color-mix(in srgb, var(--marine-surface-alt) 88%, transparent));
        border: 1px solid var(--marine-border);
        border-top: 1px solid var(--marine-border);
        border-left: 3px solid var(--marine-primary);
        border-radius: 0.85rem;
        backdrop-filter: blur(14px) saturate(140%);
        -webkit-backdrop-filter: blur(14px) saturate(140%);
        min-height: 6rem;
        padding: 0.8rem 0.9rem;
    }}
    .st-key-marine-dashboard-metrics [data-testid="stMetricValue"] {{
        font-size: 1.75rem;
        letter-spacing: -0.04em;
    }}
    [class*="st-key-marine-workflow-"] [data-testid="stVerticalBlockBorderWrapper"] {{
        height: 100%;
    }}
    [class*="st-key-marine-workflow-"] [data-testid="stCaptionContainer"] {{
        line-height: 1.55;
    }}
    .st-key-marine-workflow-01,
    .st-key-marine-workflow-02,
    .st-key-marine-workflow-03 {{
        min-height: 13.5rem;
    }}
    [data-testid="stBaseButton-primary"],
    [data-testid="stDownloadButton"] button,
    [data-testid="stFileUploaderDropzone"] button {{
        background: linear-gradient(110deg, #08AEB7, #087FA8);
        border: 1px solid color-mix(in srgb, var(--marine-primary) 80%, white);
        border-radius: 0.75rem;
        box-shadow: 0 6px 16px color-mix(in srgb, var(--marine-primary) 20%, transparent);
        color: var(--marine-button-text);
        font-weight: 650;
        transition: background-color 140ms ease, border-color 140ms ease, transform 140ms ease;
    }}
    [data-testid="stBaseButton-secondary"] {{
        background: var(--marine-surface-alt);
        border: 1px solid var(--marine-border);
        border-radius: 0.62rem;
        color: var(--marine-text);
        font-weight: 550;
        transition: background-color 140ms ease, border-color 140ms ease;
    }}
    [class*="st-key-queue-section-status-"] [data-testid="stBaseButton-primary"] {{
        background: #15803d !important;
        border-color: #16a34a !important;
        color: #ffffff !important;
    }}
    [class*="st-key-queue-section-status-"] [data-testid="stBaseButton-secondary"] {{
        background: #b42332 !important;
        border-color: #dc3545 !important;
        color: #ffffff !important;
    }}
    [data-testid="stBaseButton-primary"] *,
    [data-testid="stBaseButton-secondary"] *,
    [data-testid="stDownloadButton"] button *,
    [data-testid="stFileUploaderDropzone"] button * {{
        color: inherit !important;
    }}
    [data-testid="stBaseButton-primary"]:hover,
    [data-testid="stDownloadButton"] button:hover,
    [data-testid="stFileUploaderDropzone"] button:hover {{
        background: color-mix(in srgb, var(--marine-primary) 86%, white);
        border-color: var(--marine-cyan);
        transform: translateY(-1px);
    }}
    [data-testid="stBaseButton-secondary"]:hover {{
        background: var(--marine-surface-alt);
        border-color: var(--marine-primary);
    }}
    [class*="st-key-queue-section-status-"] [data-testid="stBaseButton-primary"]:hover {{
        background: #166534 !important;
        border-color: #16a34a !important;
    }}
    [class*="st-key-queue-section-status-"] [data-testid="stBaseButton-secondary"]:hover {{
        background: #991b1b !important;
        border-color: #dc3545 !important;
    }}
    [data-testid="stSidebar"] [data-testid="stBaseButton-secondary"] {{
        background: color-mix(in srgb, var(--marine-sidebar-surface) 78%, transparent);
        border-color: color-mix(in srgb, var(--marine-sidebar-text) 8%, transparent);
        color: var(--marine-sidebar-text);
        justify-content: flex-start;
        min-height: 2.9rem;
    }}
    [data-testid="stSidebar"] [data-testid="stBaseButton-secondary"]:hover {{
        background: color-mix(in srgb, var(--marine-primary) 10%, var(--marine-sidebar));
        border-color: var(--marine-border);
        transform: none;
    }}
    [data-testid="stSidebar"] [data-testid="stBaseButton-primary"] {{
        background: linear-gradient(110deg, #08AEB7, #087FA8);
        border-color: #08AEB7;
        border-left: 4px solid #FFFFFF;
        color: #FFFFFF;
        justify-content: flex-start;
        min-height: 2.9rem;
    }}
    [data-testid="stSidebar"] [data-testid="stBaseButton-primary"] * {{
        color: #FFFFFF !important;
    }}
    [data-testid="stFileUploader"] {{
        background: transparent;
        border: 0;
        border-radius: 0;
        box-shadow: none;
        padding: 0;
        backdrop-filter: none;
    }}
    .st-key-marine-upload-folder [data-testid="stFileUploader"],
    .st-key-marine-upload-archive [data-testid="stFileUploader"],
    .st-key-marine-upload-single [data-testid="stFileUploader"] {{
        background: transparent;
        border: 0;
        border-radius: 0;
        box-shadow: none;
        padding: 0;
        backdrop-filter: none;
    }}
    [data-testid="stFileUploader"] label {{
        color: var(--marine-text);
        font-weight: 650;
    }}
    [data-testid="stFileUploaderDropzone"] {{
        background: transparent;
        border: 0;
        border-radius: 0.7rem;
    }}
    .st-key-marine-upload-folder [data-testid="stFileUploaderDropzone"],
    .st-key-marine-upload-archive [data-testid="stFileUploaderDropzone"],
    .st-key-marine-upload-single [data-testid="stFileUploaderDropzone"] {{
        background: color-mix(in srgb, var(--marine-primary) 5%, transparent);
        border-color: color-mix(in srgb, var(--marine-primary) 24%, var(--marine-border));
        padding: 0.4rem 0.55rem;
    }}
    [data-testid="stTextInput"] input,
    [data-testid="stNumberInput"] input,
    [data-testid="stTextArea"] textarea,
    [data-testid="stDateInput"] input,
    [data-testid="stTimeInput"] input,
    [data-testid="stSelectbox"] [data-baseweb="select"] > div,
    [data-testid="stMultiSelect"] [data-baseweb="select"] > div {{
        background: var(--marine-surface);
        border-color: var(--marine-border);
        border-radius: 0.58rem;
        color: var(--marine-text);
    }}
    [data-testid="stSlider"] [role="slider"] {{
        background: var(--marine-primary);
        border-color: var(--marine-primary);
        box-shadow: 0 0 0 0.18rem color-mix(in srgb, var(--marine-primary) 22%, transparent);
    }}
    [data-testid="stProgressBar"] > div > div {{
        background: var(--marine-primary);
    }}
    [data-testid="stDataFrame"], [data-testid="stTable"] {{
        background: color-mix(in srgb, var(--marine-surface) 82%, transparent);
        border: 1px solid var(--marine-border);
        border-radius: 0.75rem;
        overflow: hidden;
    }}
    [data-testid="stDataFrame"] {{
        box-shadow: 0 8px 20px {theme["shadow"]};
    }}
    [data-testid="stImage"] img {{
        border: 1px solid var(--marine-border);
        border-radius: 0.7rem;
    }}
    [data-testid="stPlotlyChart"], [data-testid="stPyplot"] {{
        background: color-mix(in srgb, var(--marine-surface) 84%, transparent);
        border: 1px solid var(--marine-border);
        border-radius: 0.75rem;
        overflow: hidden;
    }}
    [data-testid="stExpander"], [data-testid="stPopover"] {{
        background: color-mix(in srgb, var(--marine-surface) 82%, transparent);
        border: 1px solid var(--marine-border);
        border-radius: 0.7rem;
    }}
    [data-testid="stAlert"] {{
        background: color-mix(in srgb, var(--marine-surface) 90%, transparent);
        border: 1px solid var(--marine-border);
        border-left: 4px solid var(--marine-primary);
        border-radius: 0.9rem;
        box-shadow: 0 8px 22px {theme["shadow"]};
    }}
    [data-testid="stTabs"] [data-baseweb="tab-list"] {{
        border-bottom: 1px solid var(--marine-border);
        gap: 0.25rem;
    }}
    [data-testid="stTabs"] button[data-baseweb="tab"] {{
        background: transparent;
        border-bottom: 2px solid transparent;
        color: var(--marine-muted-text);
        font-weight: 600;
    }}
    [data-testid="stTabs"] button[data-baseweb="tab"][aria-selected="true"] {{
        border-bottom-color: var(--marine-primary);
        color: var(--marine-text);
    }}
    [data-testid="stNotification"] {{
        background: var(--marine-surface);
        border: 1px solid var(--marine-border);
        border-radius: 0.7rem;
    }}
    [data-testid="stSkeleton"] {{
        background: var(--marine-surface-alt);
        border-radius: 0.7rem;
    }}
    button:focus-visible, input:focus-visible, textarea:focus-visible {{
        outline: 2px solid var(--marine-cyan) !important;
        outline-offset: 2px;
    }}
    .marine-footer {{
        border-top: 1px solid var(--marine-border);
        color: var(--marine-muted-text);
        font-size: 0.8rem;
        margin-top: 1.8rem;
        padding: 0.8rem 0 1rem;
    }}
    hr {{
        border-color: var(--marine-border);
    }}
    @media (max-width: 760px) {{
        [data-testid="stMainBlockContainer"] {{
            padding: 0.9rem 0.75rem 1.5rem;
        }}
        .st-key-marine-sidebar-brand {{
            padding: 0.35rem;
        }}
        .st-key-marine-page-heading,
        .st-key-marine-dashboard-hero {{
            padding: 0.55rem 0.7rem;
        }}
        .st-key-marine-dashboard-hero h1 {{
            font-size: 1.9rem !important;
        }}
        .marine-sonar-art {{
            height: 14rem;
        }}
        .st-key-marine-workflow-01,
        .st-key-marine-workflow-02,
        .st-key-marine-workflow-03 {{
            min-height: 0;
        }}
    }}
    @media (prefers-reduced-motion: reduce) {{
        *, *::before, *::after {{
            transition-duration: 0.01ms !important;
        }}
    }}
    </style>
    """

def apply_matplotlib_theme(dark_mode: bool = False) -> None:
    mpl.rcParams.update(matplotlib_style(dark_mode))
