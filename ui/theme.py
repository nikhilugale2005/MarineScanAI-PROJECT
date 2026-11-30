from __future__ import annotations

from cycler import cycler
import matplotlib as mpl
from matplotlib.colors import LinearSegmentedColormap


BRAND_COLORS = {
    "teal": "#3D9791",
    "primary": "#28736F",
    "golden_orange": "#F3A51A",
    "burnt_sienna": "#A54832",
    "sepia": "#7A5A43",
    "sand": "#D7BE94",
    "ink": "#2D2924",
    "background": "#F0F7F8",
    "surface": "#FFFFFF",
    "surface_alt": "#F5FAFA",
    "border": "#C9DEE2",
    "shadow": "rgba(8, 45, 70, 0.08)",
}

CLASS_COLORS = {
    "submarine_pipeline": BRAND_COLORS["teal"],
    "shipwreck": BRAND_COLORS["golden_orange"],
    "ghost_net": BRAND_COLORS["sand"],
    "mine_cylinder": BRAND_COLORS["burnt_sienna"],
    "crab_pot": BRAND_COLORS["sepia"],
}
CLASS_COLORS_BY_ID = {
    class_id: CLASS_COLORS[class_name]
    for class_id, class_name in enumerate(
        ("crab_pot", "submarine_pipeline", "shipwreck", "ghost_net", "mine_cylinder")
    )
}
ERROR_COLORS = (
    BRAND_COLORS["teal"],
    BRAND_COLORS["sand"],
    BRAND_COLORS["golden_orange"],
    BRAND_COLORS["burnt_sienna"],
    BRAND_COLORS["sepia"],
)
ERROR_CMAP = LinearSegmentedColormap.from_list(
    "marine_reconstruction_error",
    ERROR_COLORS,
)

LIGHT_THEME = {
    "background": BRAND_COLORS["background"],
    "surface": BRAND_COLORS["surface"],
    "surface_alt": BRAND_COLORS["surface_alt"],
    "text": BRAND_COLORS["ink"],
    "muted_text": "#527080",
    "border": BRAND_COLORS["border"],
    "shadow": BRAND_COLORS["shadow"],
    "primary": BRAND_COLORS["primary"],
    "button_text": BRAND_COLORS["surface"],
    "sidebar": "#082D46",
    "sidebar_surface": "#10445B",
    "sidebar_group": "#0D3B53",
    "sidebar_group_alt": "#11445A",
    "sidebar_group_analytics": "#16485D",
    "sidebar_text": "#F7F3EA",
    "background_glow": "rgba(61, 151, 145, 0.14)",
    "warm_glow": "rgba(243, 165, 26, 0.08)",
}
DARK_THEME = {
    "background": "#101F28",
    "surface": "#192F38",
    "surface_alt": "#203943",
    "text": "#F7F3EA",
    "muted_text": "#B9CCCF",
    "border": "#36525D",
    "primary": "#5CAB9F",
    "button_text": "#142827",
    "sidebar": "#071B29",
    "sidebar_surface": "#0E303F",
    "sidebar_group": "#0B293A",
    "sidebar_group_alt": "#103144",
    "sidebar_group_analytics": "#173544",
    "sidebar_text": "#F7F3EA",
    "background_glow": "rgba(61, 151, 145, 0.08)",
    "warm_glow": "rgba(243, 165, 26, 0.04)",
    "shadow": "rgba(0, 0, 0, 0.24)",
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
            },
            "colorway": list(CLASS_COLORS.values()),
            "xaxis": {
                "gridcolor": theme["border"],
                "linecolor": theme["border"],
                "zerolinecolor": theme["border"],
            },
            "yaxis": {
                "gridcolor": theme["border"],
                "linecolor": theme["border"],
                "zerolinecolor": theme["border"],
            },
            "legend": {"bgcolor": theme["surface"]},
        }
    }


PLOTLY_TEMPLATE = plotly_template()
PLOTLY_DARK_TEMPLATE = plotly_template(dark_mode=True)


def theme_css(*, dark_mode: bool = False, presentation_mode: bool = False) -> str:
    """Build the small set of app-specific styles not covered by native theming."""
    theme = DARK_THEME if dark_mode else LIGHT_THEME
    root_size = "112.5%" if presentation_mode else "100%"
    background_tint = (
        "linear-gradient(rgba(16, 31, 40, 0.84), rgba(16, 31, 40, 0.84))"
        if dark_mode
        else "linear-gradient(rgba(240, 247, 248, 0.15) 0%, "
        "rgba(240, 247, 248, 0.22) 60%, rgba(240, 247, 248, 0.60) 100%)"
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
        --marine-sand: {BRAND_COLORS["sand"]};
        --marine-sidebar: {theme["sidebar"]};
        --marine-sidebar-surface: {theme["sidebar_surface"]};
        --marine-sidebar-text: {theme["sidebar_text"]};
        --marine-deep: {theme["text"]};
        --marine-green: {theme["primary"]};
        --marine-laurel: {theme["border"]};
        --marine-cream: {theme["background"]};
        --marine-gold: {BRAND_COLORS["golden_orange"]};
        --marine-button-text: {theme["button_text"]};
        font-size: {root_size};
    }}
    html, body, [class*="css"], [data-testid="stAppViewContainer"] {{
        font-family: Inter, "Segoe UI", Arial, sans-serif;
        color: var(--marine-text);
    }}
    [data-testid="stAppViewContainer"] {{
        background:
            radial-gradient(ellipse at 94% 0%, {theme["background_glow"]} 0%, transparent 34%),
            radial-gradient(ellipse at 3% 96%, {theme["warm_glow"]} 0%, transparent 30%),
            {background_tint},
            url("/app/static/ocean_background.png") center center / cover fixed no-repeat,
            var(--marine-background);
    }}
    [data-testid="stMain"] {{
        background: transparent;
    }}
    [data-testid="stHeader"] {{
        background: transparent;
    }}
    [data-testid="stMainBlockContainer"] {{
        max-width: 1540px;
        padding: 1.2rem clamp(1rem, 3vw, 2.5rem) 2.5rem;
    }}
    [data-testid="stSidebar"] {{
        background: var(--marine-sidebar);
        border-right: 1px solid var(--marine-border);
    }}
    [data-testid="stSidebar"] * {{
        color: var(--marine-sidebar-text);
    }}
    [data-testid="stSidebar"] [data-testid="stCaptionContainer"] {{
        color: var(--marine-muted-text);
    }}
    [data-testid="stSidebar"] [data-testid="stImage"] img {{
        border: 0;
        border-radius: 0;
        box-shadow: none;
        mix-blend-mode: screen;
    }}
    [data-testid="stSidebar"] hr {{
        border-color: rgba(255, 255, 255, 0.18);
        margin: 0.5rem 0 1rem;
    }}
    [data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked),
    [data-testid="stSidebar"] [role="radiogroup"] label:hover {{
        background: var(--marine-sidebar-surface);
        border-color: var(--marine-border);
    }}
    .st-key-nav-batch-group {{
        background: {theme["sidebar_group"]};
        border: 1px solid var(--marine-border);
        border-radius: 0.6rem;
        padding: 0.35rem 0.55rem;
        margin: 0.5rem 0;
    }}
    [data-testid="stSidebar"] [data-testid="stBaseButton-secondary"] {{
        background: transparent;
        border-color: transparent;
        box-shadow: none;
        color: var(--marine-sidebar-text);
    }}
    [data-testid="stSidebar"] [data-testid="stBaseButton-secondary"]:hover {{
        background: var(--marine-sidebar-surface);
        border-color: var(--marine-sidebar-surface);
        filter: none;
    }}
    [data-testid="stSidebar"] [data-testid="stBaseButton-primary"] {{
        background: linear-gradient(115deg, var(--marine-teal), var(--marine-primary));
        border-left: 3px solid var(--marine-sand);
        box-shadow: 0 7px 18px {theme["shadow"]};
    }}
    .st-key-nav-image-group {{
        background: {theme["sidebar_group_alt"]};
        border: 1px solid var(--marine-border);
        border-radius: 0.6rem;
        padding: 0.35rem 0.55rem;
        margin: 0.5rem 0;
    }}
    .st-key-nav-analytics-group {{
        background: {theme["sidebar_group_analytics"]};
        border: 1px solid var(--marine-border);
        border-radius: 0.6rem;
        padding: 0.35rem 0.55rem;
        margin: 0.5rem 0;
    }}
    code {{
        background: var(--marine-border);
        color: var(--marine-text);
    }}
    [data-testid="stSidebar"] code {{
        background: var(--marine-sidebar-surface);
        color: var(--marine-sidebar-text);
    }}
    h1, h2, h3, h4, p, label, [data-testid="stMarkdownContainer"] {{
        color: var(--marine-text) !important;
    }}
    [data-testid="stCaptionContainer"], small {{
        color: var(--marine-muted-text);
    }}
    [data-testid="stMetric"] {{
        background: var(--marine-surface);
        border-color: var(--marine-border);
        border-top-color: var(--marine-primary);
    }}
    [data-testid="stVerticalBlockBorderWrapper"] {{
        background: linear-gradient(145deg, var(--marine-surface), var(--marine-surface-alt));
        border: 1px solid var(--marine-border);
        border-radius: 1rem;
        box-shadow: 0 12px 30px {theme["shadow"]};
    }}
    .st-key-marine-page-heading {{
        background:
            linear-gradient(110deg, var(--marine-surface) 0%, var(--marine-surface-alt) 100%);
        border: 1px solid var(--marine-border);
        border-left: 5px solid var(--marine-primary);
        border-radius: 1rem;
        box-shadow: 0 12px 30px {theme["shadow"]};
        margin: 0.1rem 0 1.1rem;
        padding: 0.65rem 1.15rem;
    }}
    .st-key-marine-page-heading [data-testid="stVerticalBlock"] {{
        gap: 0.35rem;
    }}
    .marine-page-eyebrow {{
        color: var(--marine-muted-text);
        font-size: 0.7rem;
        font-weight: 750;
        letter-spacing: 0.14em;
        text-transform: uppercase;
    }}
    .marine-live-pill {{
        align-items: center;
        background: color-mix(in srgb, var(--marine-teal) 12%, var(--marine-surface));
        border: 1px solid color-mix(in srgb, var(--marine-teal) 38%, var(--marine-border));
        border-radius: 999px;
        color: var(--marine-text);
        display: inline-flex;
        font-size: 0.76rem;
        font-weight: 700;
        gap: 0.45rem;
        justify-content: center;
        padding: 0.5rem 0.8rem;
        white-space: nowrap;
    }}
    .marine-live-dot {{
        background: var(--marine-teal);
        border-radius: 50%;
        box-shadow: 0 0 0 4px color-mix(in srgb, var(--marine-teal) 18%, transparent);
        height: 0.52rem;
        width: 0.52rem;
    }}
    [data-testid="stFileUploader"] {{
        background: linear-gradient(160deg, var(--marine-surface), var(--marine-surface-alt));
        border: 1px solid var(--marine-border);
        border-radius: 1rem;
        box-shadow: 0 10px 24px {theme["shadow"]};
        isolation: isolate;
        overflow: hidden;
        padding: 0.55rem 0.65rem 0.85rem;
        position: relative;
    }}
    [data-testid="stFileUploader"] label {{
        color: var(--marine-text);
        font-weight: 700;
    }}
    [data-testid="stFileUploader"]::after {{
        background: linear-gradient(105deg, color-mix(in srgb, var(--marine-teal) 28%, transparent), color-mix(in srgb, var(--marine-sand) 45%, transparent));
        clip-path: polygon(0 58%, 15% 44%, 31% 66%, 48% 28%, 64% 61%, 82% 38%, 100% 58%, 100% 100%, 0 100%);
        content: "";
        height: 1.4rem;
        inset: auto 0 0;
        pointer-events: none;
        position: absolute;
        z-index: 0;
    }}
    [data-testid="stFileUploader"] > * {{
        position: relative;
        z-index: 1;
    }}
    [data-testid="stFileUploaderDropzone"] {{
        background: color-mix(in srgb, var(--marine-teal) 5%, var(--marine-surface));
        border-color: color-mix(in srgb, var(--marine-teal) 38%, var(--marine-border));
        border-radius: 0.8rem;
    }}
    [data-testid="stBaseButton-primary"],
    [data-testid="stBaseButton-secondary"],
    [data-testid="stDownloadButton"] button,
    [data-testid="stFileUploaderDropzone"] button {{
        background: linear-gradient(120deg, var(--marine-primary), var(--marine-teal));
        border-color: var(--marine-primary);
        color: var(--marine-button-text);
        border-radius: 0.7rem;
        box-shadow: 0 5px 14px {theme["shadow"]};
        font-weight: 650;
        transition: filter 140ms ease, transform 140ms ease, box-shadow 140ms ease;
    }}
    [data-testid="stBaseButton-primary"] *,
    [data-testid="stBaseButton-secondary"] *,
    [data-testid="stDownloadButton"] button *,
    [data-testid="stFileUploaderDropzone"] button * {{
        color: var(--marine-button-text) !important;
    }}
    [data-testid="stBaseButton-primary"]:hover,
    [data-testid="stBaseButton-secondary"]:hover,
    [data-testid="stDownloadButton"] button:hover {{
        filter: brightness(1.06);
        transform: translateY(-1px);
    }}
    [data-testid="stSidebar"] [data-testid="stBaseButton-secondary"]:hover {{
        transform: none;
    }}
    [data-testid="stDataFrame"], [data-testid="stTable"] {{
        border-color: var(--marine-border);
    }}
    [data-testid="stExpander"], [data-testid="stAlert"] {{
        background: var(--marine-surface);
        border-color: var(--marine-border);
    }}
    [data-testid="stAlert"] {{
        border-left: 4px solid var(--marine-primary);
        border-radius: 0.85rem;
        box-shadow: 0 8px 20px {theme["shadow"]};
    }}
    [data-testid="stTextInput"] input,
    [data-testid="stNumberInput"] input,
    [data-testid="stSelectbox"] [data-baseweb="select"] > div {{
        background: var(--marine-surface);
        border-color: var(--marine-border);
        border-radius: 0.65rem;
    }}
    hr {{
        border-color: var(--marine-border);
    }}
    [data-testid="stMainBlockContainer"] {{
        max-width: 1440px;
        padding-top: 1.5rem;
        padding-bottom: 2.5rem;
    }}
    [data-testid="stSidebar"] {{
        background: var(--marine-sidebar);
        border-right: 1px solid var(--marine-border);
    }}
    [data-testid="stSidebar"] * {{
        color: var(--marine-sidebar-text);
    }}
    [data-testid="stSidebar"] [data-testid="stCaptionContainer"] {{
        color: var(--marine-muted-text);
    }}
    [data-testid="stSidebar"] [role="radiogroup"] {{
        gap: 0.35rem;
    }}
    [data-testid="stSidebar"] [role="radiogroup"] label {{
        padding: 0.55rem 0.7rem;
        border-radius: 0.6rem;
        border: 1px solid transparent;
        transition: background-color 140ms ease, border-color 140ms ease;
    }}
    [data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {{
        background: var(--marine-sidebar-surface);
        border-color: var(--marine-border);
    }}
    [data-testid="stSidebar"] [data-testid="stRadioOption"] > div > div:first-child {{
        display: none;
    }}
    [data-testid="stSidebar"] [role="radiogroup"] label:hover {{
        background: var(--marine-sidebar-surface);
    }}
    [data-testid="stSidebar"] input[type="radio"] {{
        accent-color: var(--marine-primary);
    }}
    code {{
        background: var(--marine-border);
        color: var(--marine-text);
        border-radius: 0.3rem;
    }}
    [data-testid="stSidebar"] code {{
        background: var(--marine-sidebar-surface);
        color: var(--marine-sidebar-text);
    }}
    h1, h2, h3, h4 {{
        color: var(--marine-text) !important;
        letter-spacing: -0.02em;
    }}
    h1 {{
        font-size: clamp(1.9rem, 3vw, 2.35rem) !important;
        font-weight: 720 !important;
    }}
    h2 {{
        font-size: clamp(1.35rem, 2.2vw, 1.65rem) !important;
        font-weight: 680 !important;
    }}
    h3 {{
        font-size: 1.1rem !important;
        font-weight: 650 !important;
    }}
    p, label, [data-testid="stMarkdownContainer"] {{
        color: var(--marine-text);
    }}
    [data-testid="stSidebar"] *,
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] {{
        color: var(--marine-sidebar-text) !important;
    }}
    [data-testid="stCaptionContainer"], small {{
        color: var(--marine-muted-text);
    }}
    [data-testid="stMetric"] {{
        border-radius: 0.75rem;
        transition: transform 140ms ease, box-shadow 140ms ease;
    }}
    [data-testid="stMetric"]:hover,
    [data-testid="stVerticalBlockBorderWrapper"]:has(.marine-brand-header):hover {{
        transform: translateY(-1px);
    }}
    [data-testid="stFileUploaderDropzone"] {{
        border: 1px dashed var(--marine-border);
        border-radius: 0.75rem;
    }}
    [data-testid="stImage"] img {{
        border: 1px solid var(--marine-border);
        border-radius: 0.6rem;
    }}
    [data-testid="stDataFrame"], [data-testid="stTable"] {{
        border: 1px solid var(--marine-border);
        border-radius: 0.6rem;
        overflow: hidden;
    }}
    [data-testid="stExpander"], [data-testid="stAlert"] {{
        border-radius: 0.65rem;
    }}
    [data-testid="stProgressBar"] > div > div {{
        background: var(--marine-primary);
    }}
    [data-testid="stSlider"] [role="slider"] {{
        background: var(--marine-primary);
        border-color: var(--marine-primary);
        box-shadow: 0 0 0 0.2rem color-mix(in srgb, var(--marine-teal) 18%, transparent);
    }}
    button:focus-visible, input:focus-visible, textarea:focus-visible {{
        outline: 2px solid {BRAND_COLORS["golden_orange"]} !important;
        outline-offset: 2px;
    }}
    .marine-brand-header {{
        padding: 1.15rem 1.35rem;
        margin: 0.1rem 0 0.6rem;
        border: 1px solid var(--marine-border);
        border-left: 5px solid var(--marine-primary);
        border-radius: 0.9rem;
        background: var(--marine-surface);
    }}
    .marine-brand-eyebrow {{
        color: var(--marine-muted-text);
        font-size: 0.72rem;
        font-weight: 700;
        letter-spacing: 0.12em;
        text-transform: uppercase;
    }}
    .marine-brand-title {{
        color: var(--marine-text);
        font-size: clamp(1.8rem, 3vw, 2.4rem);
        font-weight: 760;
        letter-spacing: -0.04em;
        line-height: 1.2;
        margin-top: 0.15rem;
    }}
    .marine-brand-subtitle {{
        color: var(--marine-muted-text);
        margin-top: 0.25rem;
    }}
    .marine-footer {{
        border-top: 1px solid var(--marine-border);
        color: var(--marine-muted-text);
        font-size: 0.82rem;
        margin-top: 2.2rem;
        padding: 0.85rem 0 1.1rem;
        position: relative;
    }}
    .marine-footer::after {{
        background: linear-gradient(90deg, var(--marine-teal), var(--marine-sand), var(--marine-primary));
        border-radius: 999px;
        content: "";
        height: 3px;
        inset: 0 auto auto 0;
        opacity: 0.65;
        position: absolute;
        width: min(100%, 22rem);
    }}
    @media (max-width: 760px) {{
        [data-testid="stMainBlockContainer"] {{
            padding: 1rem 0.75rem 1.5rem;
        }}
        .marine-brand-header {{
            padding: 0.9rem 1rem;
        }}
        .st-key-marine-page-heading {{
            padding: 0.55rem 0.75rem;
        }}
        .marine-live-pill {{
            font-size: 0.65rem;
            padding: 0.35rem 0.55rem;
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
