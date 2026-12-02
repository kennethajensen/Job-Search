"""Shared data, theme, and styling for the job-analysis notebook and dashboard.

Load the CSV once with ``load_chart_data``; pass that snapshot to every chart.
Drawing functions display figures in the notebook and never write image files.
"""

from base64 import b64encode
from functools import lru_cache
from html import escape
from dataclasses import dataclass, field
from pathlib import Path as FilePath
from typing import Protocol, TextIO, cast

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from matplotlib import font_manager, transforms
from matplotlib.backend_bases import RendererBase
from matplotlib.figure import Figure
from matplotlib.ft2font import FT2Font
from matplotlib.offsetbox import AnnotationBbox, TextArea, VPacker
from matplotlib.patches import FancyBboxPatch, PathPatch
from matplotlib.path import Path
from matplotlib.ticker import MultipleLocator, PercentFormatter


@dataclass(frozen=True)
class ChartTheme:
    font: str = "Inter"
    background: str = "#F4F4F4"
    track: str = "#E4E4E4"
    blue: str = "#1f77b4"
    bright_blue: str = "#00A6FF"
    green: str = "#2E7D32"
    orange: str = "#E68A2E"
    declined: str = "#8064A2"
    text: str = "#242424"
    box: str = "#FFFFFF"
    gray_dot: str = "#A0A0A0"
    no_screen: str = "#9B9B9B"
    no_response: str = "#C8C8C8"
    other: str = "#909090"
    positive_text: str = "#166534"
    negative_text: str = "#991b1b"
    positive_background: str = "#e1f5e7"
    negative_background: str = "#ffe9e9"
    corner_radius: int = 12
    metric_card_height: int = 136
    label_size: float = 15
    small_size: float = 12
    title_size: float = 22.5
    ratio_size: float = 21
    number_size: float = 11
    explainer_size: float = 11
    reference_size: float = 10
    dpi: int = 100
    role_point_area: float = 300
    score_point_area: float = 30
    offer_point_area: float = 130
    gray_point_area: float = 24
    interval_width: float = 8
    bar_height: float = 0.35
    outer_padding: float = 36
    label_gap: float = 6
    box_padding: float = 0.4
    summary_padding: float = 0.65
    summary_gap: float = 8
    reference_width: float = 1.3
    reference_alpha: float = 0.7
    legend_step: float = 0.075
    title_x: float = 0.035
    title_y: float = 0.94
    subtitle_y: float = 0.865
    stage_colors: dict = field(init=False, repr=False)

    @property
    def dashboard_title_size_px(self) -> float:
        """Preserve the dashboard's two-point reduction from notebook titles."""
        return (self.title_size - 2) * self.dpi / 72

    @property
    def outer_padding_px(self) -> int:
        return round(self.outer_padding * self.dpi / 72)

    def __post_init__(self):
        object.__setattr__(self, "stage_colors", {
            "No HR screen": self.no_screen,
            "HR screen": self.blue,
            "Additional interviews": self.green,
            "Offer accepted": self.orange,
        })


THEME = ChartTheme()
NOT_PROCESSED = "Not Processed"
DATA_PATH = FilePath("data/tracked_jobs_enriched.csv")
# Limits deliberately remain different for the two metrics in the mirrored chart.
AXIS_LIMITS = {"application_pct": 40, "screen_pct": 30, "score": (60, 100), "test_rate": 55}
LAYOUTS = {
    "bar": dict(figsize=(14, 6), left=0.025, right=0.975, bottom=0.058, top=0.76),
    "combined": dict(figsize=(18, 8), left=0.025, right=0.975, bottom=0.09, top=0.66),
    "scatter": dict(figsize=(16, 8.5), left=0.085, right=0.665, bottom=0.13, top=0.70),
    "median_scatter": dict(figsize=(16, 8.5), left=0.085, right=0.665, bottom=0.15, top=0.70),
    "scores": dict(figsize=(16, 7.5), left=0.28, right=0.82, bottom=0.12, top=0.76),
    "intervals": dict(figsize=(16, 8.5), left=0.28, right=0.82, bottom=0.18, top=0.69),
}


def boolean_flag(values):
    return values.astype("string").str.strip().str.casefold().eq("true").fillna(False).astype(bool)


@dataclass
class ChartData:
    applications: pd.DataFrame
    processed: pd.DataFrame
    summary: pd.DataFrame

    @property
    def role_order(self):
        """Top-to-bottom role order and numbering, shared by all charts."""
        return self.summary.index.tolist()

    @property
    def bar_order(self):
        return self.role_order[::-1]

    @property
    def overall_screen_rate(self) -> float:
        screens = np.asarray(self.summary["screens"], dtype=float).sum()
        applications = np.asarray(self.summary["applications"], dtype=float).sum()
        return float(screens / applications * 100)


def load_chart_data(path: str | FilePath | TextIO = DATA_PATH) -> ChartData:
    """Normalize once; a missing score never removes an application from HR rates."""
    jobs = pd.read_csv(path)
    category = jobs["Posting Final classification"].astype("string").str.strip()
    jobs["category"] = category.fillna(NOT_PROCESSED).mask(category.eq(""), NOT_PROCESSED)
    jobs["resume_score"] = pd.to_numeric(jobs["Resume Score"], errors="coerce")
    jobs["hr_screen"] = boolean_flag(jobs["HR\nScreen"])
    accepted = jobs["Status"].astype("string").str.strip().str.casefold().eq("offer accepted").fillna(False)
    jobs["stage"] = np.select(
        [accepted.to_numpy(dtype=bool), boolean_flag(jobs["Additional Interviews"]).to_numpy(),
         jobs["hr_screen"].to_numpy()],
        ["Offer accepted", "Additional interviews", "HR screen"], default="No HR screen",
    )
    processed = jobs.loc[jobs["category"].ne(NOT_PROCESSED)].copy()
    if processed.empty:
        raise ValueError("Charts require at least one application assigned a job role.")
    summary = processed.groupby("category").agg(
        applications=("hr_screen", "size"), screens=("hr_screen", "sum"),
        scored=("resume_score", "count"), median_score=("resume_score", "median"),
    )
    summary["application_pct"] = summary["applications"] / len(processed) * 100
    summary["screen_pct"] = summary["screens"] / summary["applications"] * 100
    # Stable role names resolve ties identically in every chart.
    summary = summary.sort_index().sort_values("applications", ascending=False, kind="stable")
    return ChartData(jobs, processed, summary)


def apply_theme():
    plt.rcParams.update({"font.family": THEME.font, "text.color": THEME.text,
                         "figure.dpi": THEME.dpi})


class RenderingCanvas(Protocol):
    def get_renderer(self) -> RendererBase: ...


def get_renderer(fig: Figure) -> RendererBase:
    """Access renderer-capable notebook/Agg canvases through their shared API."""
    fig.canvas.draw()
    return cast(RenderingCanvas, fig.canvas).get_renderer()


def new_chart(layout, *, grid=None, tick_pad=10):
    options = LAYOUTS[layout].copy()
    fig, ax = plt.subplots(figsize=options.pop("figsize"), dpi=THEME.dpi, facecolor=THEME.background)
    fig.subplots_adjust(**options)
    ax.set_facecolor(THEME.background)
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(axis="both", length=0, pad=tick_pad, labelsize=THEME.small_size, colors=THEME.text)
    if grid:
        ax.grid(axis=grid, color=THEME.track, linewidth=1)
    return fig, ax


def add_heading(fig, title, explainer=None, *, x=None, y=None):
    x = THEME.title_x if x is None else x
    fig.text(x, THEME.title_y if y is None else y, title,
             fontsize=THEME.title_size, weight="bold", color=THEME.text, va="top")
    if explainer:
        fig.text(x, THEME.subtitle_y, explainer, fontsize=THEME.explainer_size,
                 color=THEME.text, va="top", linespacing=1.5)


def add_summary_box(fig, label, value, color, position, *, ax=None, offset=None,
                    alignment=(0.5, 1), padding=None, gap=None):
    """One ratio-box implementation for figure- and axes-anchored boxes."""
    content = VPacker(children=[
        TextArea(label, textprops=dict(family=THEME.font, size=THEME.small_size, color=THEME.text)),
        TextArea(value, textprops=dict(family=THEME.font, size=THEME.ratio_size, color=color)),
    ], align="center", pad=0, sep=THEME.summary_gap if gap is None else gap)
    coordinates = fig.transFigure if ax is None else ax.transAxes
    box = AnnotationBbox(
        content, position, xycoords=coordinates, box_alignment=alignment,
        frameon=True, fontsize=10, annotation_clip=False,
        xybox=offset, boxcoords="offset points" if offset is not None else None,
        bboxprops=dict(boxstyle=f"round,pad={THEME.summary_padding if padding is None else padding}",
                       facecolor=THEME.box, edgecolor="none"),
    )
    box.set_in_layout(False)
    (fig if ax is None else ax).add_artist(box)
    return box


def add_value_box_columns(ax, columns):
    """Draw equally sized, right-aligned gray boxes in Inter without text padding.

    Each column is (labels in bottom-to-top order, right-edge offset in points).
    Widths are measured in points so they also remain correct when DPI changes.
    """
    fig = ax.figure
    fig.canvas.draw()
    renderer = get_renderer(fig)
    font = font_manager.FontProperties(family=THEME.font, size=THEME.small_size)
    artists = []
    for labels, offset in columns:
        width_pt = max(renderer.get_text_width_height_descent(text, font, False)[0]
                       for text in labels) * 72 / fig.dpi
        for row, text in enumerate(labels):
            label = ax.annotate(text, xy=(1, row), xycoords=ax.get_yaxis_transform(),
                                xytext=(offset, 0), textcoords="offset points", ha="right", va="center",
                                fontsize=THEME.small_size, fontfamily=THEME.font, color=THEME.text,
                                annotation_clip=False,
                                bbox=dict(boxstyle="round,pad=0.4", facecolor=THEME.track, edgecolor="none"))

            def fixed_box_style(x0, y0, width, height, mutation_size, reserved_pt=width_pt):
                reserved = reserved_pt / THEME.small_size * mutation_size
                rounded_box = FancyBboxPatch(
                    (x0 + width - reserved, y0), reserved, height,
                    boxstyle=f"round,pad={THEME.box_padding}", mutation_scale=mutation_size,
                )
                return rounded_box.get_path()

            label.get_bbox_patch().set_boxstyle(fixed_box_style)
            artists.append(label)
    return artists


def role_color(rate, overall_rate):
    return THEME.bright_blue if rate > overall_rate else THEME.blue


def add_numbered_point(ax, x, y, number, color):
    ax.scatter(x, y, s=THEME.role_point_area, marker="o", facecolors=color,
               edgecolors="none", clip_on=False, zorder=3)
    return ax.text(x, y, str(number), ha="center", va="center", fontsize=THEME.number_size,
                   weight="bold", color=THEME.box, zorder=4, clip_on=False)


def add_numbered_legend(ax, summary, overall_rate):
    ax.figure.canvas.draw()
    inset = (12 * ax.figure.dpi / 72) / ax.get_window_extent().height
    for number, (role, result) in enumerate(summary.iterrows(), start=1):
        y = 1 - inset - (number - 1) * THEME.legend_step
        color = role_color(result["screen_pct"], overall_rate)
        ax.text(1.065, y, str(number), transform=ax.transAxes, ha="center", va="center",
                fontsize=THEME.number_size, weight="bold", color=THEME.box, clip_on=False,
                bbox=dict(boxstyle="circle,pad=0.35", facecolor=color, edgecolor="none"))
        ax.text(1.10, y, role, transform=ax.transAxes, ha="left", va="center",
                fontsize=THEME.small_size, color=THEME.text, clip_on=False)


def set_scatter_axes(ax, xlabel, ylabel, *, x_percent=False, y_percent=False):
    ax.xaxis.set_major_locator(MultipleLocator(5))
    ax.yaxis.set_major_locator(MultipleLocator(5))
    if x_percent:
        ax.xaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
    if y_percent:
        ax.yaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
    ax.set_xlabel(xlabel, fontsize=THEME.small_size, fontweight="bold", color=THEME.text, labelpad=16)
    ax.set_ylabel("")
    ax.annotate(ylabel, xy=(0, 1), xycoords="axes fraction", xytext=(-56, 12),
                textcoords="offset points", ha="left", va="bottom", fontsize=THEME.small_size,
                fontweight="bold", color=THEME.text, annotation_clip=False)


def add_reference_line(ax, value, *, orientation, label=None, label_position=None,
                       offset=(0, 0), ha="left", va="top", rotation=0, small=False):
    line = ax.axvline if orientation == "vertical" else ax.axhline
    line(value, color=THEME.text, linestyle="--", linewidth=THEME.reference_width,
         alpha=THEME.reference_alpha, zorder=2)
    if label:
        coordinates = ax.get_xaxis_transform() if orientation == "vertical" else ax.get_yaxis_transform()
        position = label_position if label_position is not None else ((value, 1) if orientation == "vertical" else (1, value))
        ax.annotate(label, xy=position, xycoords=coordinates, xytext=offset, textcoords="offset points",
                    ha=ha, va=va, rotation=rotation, rotation_mode="anchor", annotation_clip=False,
                    fontsize=THEME.reference_size if small else THEME.small_size, color=THEME.text)


def draw_pill(ax, row, length, rx, ry, color, zorder=2) -> PathPatch | None:
    if not np.isfinite(length) or length <= 0:
        return None
    theta = np.linspace(-np.pi / 2, np.pi / 2, 50)
    # Keep very short bars within their actual length.
    rx = min(rx, length / 2)
    left_c, right_c = rx, length - rx
    right_cap = np.column_stack([right_c + rx * np.cos(theta), row + ry * np.sin(theta)])
    left_cap = np.column_stack([left_c - rx * np.cos(theta), row - ry * np.sin(theta)])
    vertices = np.vstack([[left_c, row - ry], right_cap, left_cap, [left_c, row - ry]])
    codes = [Path.MOVETO] + [Path.LINETO] * (len(vertices) - 2) + [Path.CLOSEPOLY]
    patch = PathPatch(Path(vertices, codes), facecolor=color, edgecolor="none", zorder=zorder)
    ax.add_patch(patch)
    return patch


def cap_radii(ax, height):
    bounds = ax.get_window_extent()
    ry = height / 2
    rx = ry * (np.diff(ax.get_xlim())[0] / bounds.width) / (np.diff(ax.get_ylim())[0] / bounds.height)
    return rx, ry


def add_median_bar(ax, row, median, height=0.72):
    left = ax.get_xlim()[0]
    rx, ry = cap_radii(ax, height)
    ax.add_patch(FancyBboxPatch(
        (left - rx, row - ry), median - left + rx, height,
        boxstyle=f"round,pad=0,rounding_size={rx}", mutation_aspect=ry / rx,
        facecolor=THEME.box, edgecolor="none", zorder=2))


def draw_tracked_title(ax, text, y_offset_pt, tracking_em=-0.03):
    font = FT2Font(font_manager.findfont(font_manager.FontProperties(family=THEME.font, weight="bold")))
    font.set_size(THEME.title_size, 72)
    x_pt = 0.0
    for character in text:
        offset = transforms.offset_copy(ax.transAxes, fig=ax.figure, x=x_pt, y=y_offset_pt, units="points")
        ax.text(0, 1, character, fontsize=THEME.title_size, fontweight="bold", va="bottom",
                color=THEME.text, clip_on=False, transform=offset)
        x_pt += font.load_char(ord(character)).linearHoriAdvance / 65536 + tracking_em * THEME.title_size


def draw_role_bar_chart(summary, *, values, labels, title, box_label, box_value, color, xmax: float = 50):
    """Common layout for the first two horizontal role charts."""
    fig, ax = new_chart("bar")
    ax.set_xlim(0, xmax)
    ax.set_ylim(-THEME.bar_height / 2, len(summary) - 0.2)
    ax.axis("off")
    fig.canvas.draw()
    renderer = get_renderer(fig)
    def measure(text, size, weight="normal"):
        prop = font_manager.FontProperties(family=THEME.font, size=size, weight=weight)
        return np.asarray(renderer.get_text_width_height_descent(text, prop, False)) * 72 / fig.dpi
    baseline = THEME.label_size * 1.2 + measure("lp", THEME.title_size, "bold")[2]
    label_bottom = baseline + measure("0", THEME.ratio_size, "bold")[1] + THEME.label_size * 0.35
    box_center = (baseline - measure("lp", THEME.ratio_size)[2]
                  + label_bottom + measure("lp", THEME.small_size)[1]) / 2
    # Invisible layout guides reserve exactly the same header space for both charts.
    box_width = max(measure(box_label, THEME.small_size)[0], measure(box_value, THEME.ratio_size)[0])
    guides = []
    for text, y, size, va in [(box_label, label_bottom, THEME.small_size, "bottom"),
                               (box_value, baseline, THEME.ratio_size, "baseline")]:
        guides.append(ax.text(1, 1, text, ha="center", va=va, fontsize=size, alpha=0,
                      transform=transforms.offset_copy(ax.transAxes, fig=fig,
                          x=-(THEME.label_size * 0.5 + box_width / 2), y=y, units="points")))
    from matplotlib.textpath import TextPath
    ink = TextPath((0, 0), title, prop=font_manager.FontProperties(
        family=THEME.font, weight="bold", size=THEME.title_size)).get_extents()
    title_y = box_center - (ink.y0 + ink.y1) / 2 - measure("lp", THEME.title_size, "bold")[2]
    draw_tracked_title(ax, title, title_y)
    fig.tight_layout(pad=THEME.outer_padding / plt.rcParams["font.size"])
    for guide in guides:
        guide.remove()
    box_pad = THEME.label_size * 0.5
    add_summary_box(fig, box_label, box_value, color, (1, 1), ax=ax,
                    offset=(-box_pad, box_center), alignment=(1, 0.5),
                    padding=box_pad / 10, gap=THEME.label_size * 0.35)
    fig.canvas.draw()
    rx, ry = cap_radii(ax, THEME.bar_height)
    label_offset = transforms.offset_copy(ax.transData, fig=fig, y=THEME.label_gap, units="points")
    for row, role in enumerate(summary.index):
        draw_pill(ax, row, xmax, rx, ry, THEME.track, 1)
        draw_pill(ax, row, values.loc[role], rx, ry, color, 2)
        ax.text(rx * 0.4, row + ry, role, va="baseline", fontsize=THEME.label_size,
                color=THEME.text, transform=label_offset)
        ax.text(xmax, row + ry, labels.loc[role], ha="right", va="baseline",
                fontsize=THEME.label_size, weight="bold", color=THEME.text, transform=label_offset)
    return fig, ax


def chart_image(fig):
    """Render in memory with identical outer padding around all visible content.

    Plot margins still reserve room for different label and legend layouts.
    No image file is written to disk.
    """
    from io import BytesIO
    from IPython.display import Image

    buffer = BytesIO()
    fig.savefig(buffer, format="png", dpi=THEME.dpi, facecolor=THEME.background,
                bbox_inches="tight", pad_inches=THEME.outer_padding / 72)
    return Image(data=buffer.getvalue())


# Dashboard styling is kept framework-independent; app.py renders the CSS.
def rgba(color: str, alpha: float) -> str:
    """Use shared chart colors for translucent Plotly marks and metric pills."""
    value = color.lstrip("#")
    red, green, blue = (int(value[index:index + 2], 16) for index in (0, 2, 4))
    return f"rgba({red}, {green}, {blue}, {alpha})"


STATUS_COLORS = {
    "In Progress": rgba(THEME.blue, 0.85),
    "Did Not Hear Back": rgba(THEME.no_response, 0.85),
    "Not Selected": rgba(THEME.no_screen, 0.85),
    "Declined": rgba(THEME.declined, 0.85),
    "Awaiting Next Step": rgba(THEME.bright_blue, 0.85),
    "Offer Accepted": rgba(THEME.orange, 0.95),
    "Unknown": rgba(THEME.no_screen, 0.75),
}
NODE_COLORS = {
    "All applications": rgba(THEME.blue, 0.85),
    "HR Screen": rgba(THEME.blue, 0.85),
    "Additional Interviews": rgba(THEME.green, 0.85),
    "Status": rgba(THEME.blue, 0.85),
    "Fallback": rgba(THEME.no_screen, 0.75),
}


@lru_cache(maxsize=1)
def chart_font_css() -> str:
    """Embed bundled fonts so the dashboard matches the notebook offline too."""
    declarations = []
    for weight, name in [(400, "Inter-Regular.ttf"), (700, "Inter-Bold.ttf")]:
        font_path = FilePath(__file__).resolve().parent / "assets" / "fonts" / name
        encoded = b64encode(font_path.read_bytes()).decode("ascii")
        declarations.append(
            f"@font-face {{ font-family: '{THEME.font}'; src: url(data:font/ttf;base64,{encoded}) "
            f"format('truetype'); font-weight: {weight}; font-style: normal; font-display: swap; }}"
        )
    return "\n".join(declarations)


def dashboard_style_css() -> str:
    """Apply the role-chart theme to Streamlit's page, controls, and metric boxes."""
    return f"""<style>
        {chart_font_css()}
        :root {{ color-scheme: light; --primary-color: {THEME.blue};
                 --background-color: {THEME.background}; --secondary-background-color: {THEME.box};
                 --text-color: {THEME.text}; --font: '{THEME.font}', sans-serif; }}
        html, body, [data-testid="stAppViewContainer"], [data-testid="stApp"] {{
            background: {THEME.background}; color: {THEME.text};
            font-family: '{THEME.font}', sans-serif;
        }}
        [data-testid="stAppViewContainer"] *, [data-testid="stSidebar"] * {{
            font-family: '{THEME.font}', sans-serif;
        }}
        [data-testid="stIconMaterial"], [data-testid="stIconMaterial"] * {{
            font-family: 'Material Symbols Rounded', sans-serif;
        }}
        [data-testid="stHeader"] {{ background: {THEME.background}; }}
        [data-testid="stHeaderLogo"] {{ border-radius: {THEME.corner_radius}px; }}
        [data-testid="stLogo"] {{
            height: 8rem;
            width: auto;
            object-fit: contain;
            border-radius: {THEME.corner_radius}px;
        }}
        [data-testid="stSidebarContent"]:has([data-testid="stSidebarLogo"]) {{
            padding: 1.5rem 1.5rem 0;
            box-sizing: border-box;
            scrollbar-gutter: auto;
        }}
        [data-testid="stSidebarHeader"]:has([data-testid="stSidebarLogo"]) {{
            display: block;
            position: relative;
            height: auto;
            min-height: 0;
            padding: 0;
            margin-bottom: 2.5rem;
            flex-shrink: 0;
        }}
        [data-testid="stSidebarHeader"] > div:has([data-testid="stSidebarLogo"]) {{
            width: 100%;
        }}
        [data-testid="stSidebarLogo"] {{
            display: block;
            width: 100%;
            height: auto;
            max-width: 100%;
            margin: 0;
            object-fit: contain;
            border-radius: {THEME.corner_radius}px;
        }}
        [data-testid="stSidebarHeader"]:has([data-testid="stSidebarLogo"])
        [data-testid="stSidebarCollapseButton"] {{
            position: absolute;
            right: 0;
            bottom: -2rem;
            margin: 0;
        }}
        [data-testid="stHeader"]:has([data-testid="stLogo"]) {{ height: 9rem; }}
        [data-testid="stAppViewContainer"]:has([data-testid="stHeader"] [data-testid="stLogo"])
        [data-testid="stMainBlockContainer"] {{ padding-top: 10rem; }}
        [data-testid="stMainBlockContainer"] {{ padding: 3rem; max-width: 1800px; }}
        h1, h2, h3, [data-testid="stHeading"] {{ color: {THEME.text}; font-weight: 700; }}
        h1 {{ letter-spacing: -0.03em; }}
        h2, h3, h4, h5, h6 {{
            font-family: '{THEME.font}', sans-serif !important;
            font-size: {THEME.dashboard_title_size_px}px !important;
            font-weight: 700 !important;
            letter-spacing: -0.03em;
            line-height: 1.25;
            color: {THEME.text};
        }}
        .js-plotly-plot .gtitle {{ letter-spacing: -0.03em; font-weight: 700; }}
        [data-testid="stCaptionContainer"] {{ color: {THEME.text}; opacity: 0.8; }}
        [data-testid="stSidebar"] {{ background: {THEME.box}; border-right: 1px solid {THEME.track}; }}
        /* Filter headings and labels only; slider values and accent text retain their colors. */
        .st-key-sidebar_filters h2,
        .st-key-filter_referral_heading p,
        .st-key-filter_cover_letter_heading p,
        .st-key-sidebar_filters label,
        .st-key-sidebar_filters label p,
        .st-key-sidebar_filters input {{ color: {THEME.text}; }}
        .st-key-sidebar_filters input::placeholder {{ color: {THEME.text}; opacity: 1; }}
        .st-key-sidebar_filters [data-testid="stSlider"] > label {{
            margin-bottom: 0.5rem;
        }}
        .st-key-sidebar_filters [data-testid="stSlider"] > label p,
        .st-key-sidebar_filters [data-testid="stRadio"] > label p,
        .st-key-filter_referral_heading p,
        .st-key-filter_cover_letter_heading p {{ font-weight: 700; }}
        [data-testid="stMetric"], .chart-ratio-card {{
            background: {THEME.box}; border: 0; border-radius: {THEME.corner_radius}px; padding: 1.1rem 1.25rem;
        }}
        .chart-ratio-card {{ height: {THEME.metric_card_height}px; box-sizing: border-box; line-height: 1.25; }}
        .chart-ratio-label {{ margin-bottom: 0.25rem; }}
        .chart-ratio-value {{ font-size: 2.25rem; white-space: nowrap; }}
        .chart-ratio-rate {{ font-size: 1rem; }}
        .chart-ratio-delta {{
            display: inline-block; border-radius: 0.5rem;
            padding: 0.05rem 0.35rem; font-size: 0.875rem;
        }}
        [data-testid="stMetricLabel"], .chart-ratio-label {{ color: {THEME.text}; font-size: 0.875rem; }}
        [data-testid="stMetricValue"], .chart-ratio-value {{ color: {THEME.blue}; font-weight: 400; }}
        [data-testid="stPlotlyChart"] {{ border-radius: {THEME.corner_radius}px; overflow: hidden; }}
        [data-baseweb="tab-list"] {{ gap: 1.5rem; border-bottom: 1px solid {THEME.track}; }}
        .st-key-dashboard_tabs [role="tablist"] {{ gap: 2rem; }}
        [data-baseweb="tab"] {{ color: {THEME.text}; background: transparent; }}
        .st-key-dashboard_tabs [role="tab"][aria-selected="false"],
        .st-key-dashboard_tabs [role="tab"][aria-selected="false"] * {{
            color: {THEME.text} !important;
            opacity: 1;
        }}
        [data-baseweb="tab"][aria-selected="true"] {{ color: {THEME.blue}; font-weight: 700; }}
        [data-baseweb="tab-highlight"] {{ background: {THEME.blue}; }}
        [data-baseweb="input"], [data-baseweb="select"] > div {{
            background: {THEME.box}; color: {THEME.text}; border-color: {THEME.track}; border-radius: 8px;
        }}
        [data-testid="stButton"] button {{
            color: {THEME.text}; background: {THEME.box}; border: 1px solid {THEME.track}; border-radius: 8px;
        }}
        [data-testid="stButton"] button:hover {{ border-color: {THEME.blue}; color: {THEME.blue}; }}
        [data-testid="stDataFrame"], [data-testid="stExpander"] {{ border-radius: 10px; }}
        input, button, select {{ accent-color: {THEME.blue}; }}
        [data-baseweb="slider"] [role="slider"] {{ background-color: {THEME.blue}; }}
        #ats-score-comparison th, #ats-score-comparison td {{ border-bottom-color: {THEME.track}; }}
        .st-key-mobile_application_flow {{ display: none; }}
        .mobile-flow {{ display: grid; gap: 1rem; color: {THEME.text}; }}
        .mobile-flow-card {{
            background: {THEME.box}; border-radius: {THEME.corner_radius}px;
            padding: 1rem; min-width: 0;
        }}
        .mobile-flow-heading {{
            display: flex; justify-content: space-between; gap: 0.75rem;
            align-items: baseline; font-weight: 700; font-size: 1rem;
        }}
        .mobile-flow-heading strong {{ color: {THEME.blue}; font-size: 1.5rem; }}
        .mobile-flow-caption {{ font-size: 0.75rem; margin: 0.25rem 0 1rem; }}
        .mobile-flow-row {{ margin-top: 0.85rem; }}
        .mobile-flow-label {{
            display: flex; justify-content: space-between; align-items: baseline;
            gap: 0.75rem; font-size: 0.85rem; margin-bottom: 0.35rem;
        }}
        .mobile-flow-label span {{ overflow-wrap: anywhere; }}
        .mobile-flow-label strong {{ white-space: nowrap; }}
        .mobile-flow-track {{ background: {THEME.track}; height: 8px; border-radius: 4px; }}
        .mobile-flow-fill {{ height: 100%; border-radius: inherit; }}
        .mobile-flow-connector {{ text-align: center; color: {THEME.blue}; font-size: 1.2rem; }}
        @media (max-width: 767px) {{
            .st-key-desktop_application_flow {{ display: none; }}
            .st-key-mobile_application_flow {{ display: block; }}
        }}
        @media (max-width: 800px) {{ [data-testid="stMainBlockContainer"] {{ padding: 1.25rem; }} }}

        #ats-score-comparison {{ width: 100%; border-collapse: collapse; font-size: calc(1rem - 2pt); }}
        #ats-score-comparison th, #ats-score-comparison td {{
            padding: 0.5rem 0.75rem;
            border-bottom: 1px solid {THEME.track};
            text-align: left;
        }}
        #ats-score-comparison th:nth-child(n+2),
        #ats-score-comparison td:nth-child(n+2) {{ text-align: center; }}

        </style>"""


def style_plotly_figure(figure: go.Figure) -> go.Figure:
    """Use the shared font, palette, rounded bars, and 36-point chart margins."""
    margin_px = THEME.outer_padding_px
    figure.update_layout(
        template="plotly_white",
        font=dict(family=THEME.font, size=THEME.small_size, color=THEME.text),
        title=dict(font=dict(family=THEME.font, size=THEME.dashboard_title_size_px,
                                  color=THEME.text, weight=700),
                   x=0, xanchor="left"),
        paper_bgcolor=THEME.background, plot_bgcolor=THEME.background,
        colorway=[THEME.blue, THEME.bright_blue, THEME.green, THEME.orange, THEME.no_screen],
        margin=dict(l=margin_px, r=margin_px, t=80, b=margin_px),
        hoverlabel=dict(bgcolor=THEME.box, bordercolor=THEME.track,
                        font=dict(family=THEME.font, size=THEME.small_size, color=THEME.text)),
        legend=dict(font=dict(family=THEME.font, size=THEME.small_size, color=THEME.text),
                    bgcolor="rgba(0,0,0,0)"),
        barcornerradius=THEME.corner_radius,
    )
    figure.update_xaxes(gridcolor=THEME.track, zeroline=False, showline=False,
                       tickfont=dict(color=THEME.text, size=THEME.small_size),
                       title_font=dict(color=THEME.text, size=THEME.small_size), automargin=True)
    figure.update_yaxes(gridcolor=THEME.track, zeroline=False, showline=False,
                       tickfont=dict(color=THEME.text, size=THEME.small_size),
                       title_font=dict(color=THEME.text, size=THEME.small_size), automargin=True)
    metadata = figure["layout"]["meta"]
    if isinstance(metadata, dict) and "sankey_label_margin" in metadata:
        figure.update_layout(margin=dict(l=metadata.get("sankey_root_label_margin", margin_px),
                                         r=metadata["sankey_label_margin"], t=16))
    if isinstance(metadata, dict) and metadata.get("role_chart_style"):
        figure.update_layout(margin=dict(l=0, r=margin_px, t=80, b=margin_px),
                             title=dict(x=0, xref="container", xanchor="left", pad=dict(l=0),
                                        y=1 - 35 / cast(float, figure["layout"]["height"]), yanchor="middle"))
    return figure


def mobile_application_flow_html(figure: go.Figure) -> str:
    """Compact stage cards using the exact nodes, counts, and colors of the Sankey.

    Percentages use applications entering each stage, not all applications.
    Text is escaped before embedding in HTML.
    """
    sankey = figure.to_plotly_json()["data"][0]
    nodes, links = sankey["node"], sankey["link"]
    labels = nodes["customdata"]
    cards = []
    for title in ("All applications", "HR Screen", "Additional Interviews"):
        if title not in labels:
            continue
        source = labels.index(title)
        children: dict[int, int] = {}
        for start, target, count in zip(links["source"], links["target"], links["value"]):
            if start == source:
                children[target] = children.get(target, 0) + int(count)
        total = sum(children.values())
        if not total:
            continue
        rows = []
        for target, count in children.items():
            share = count / total
            label = escape(str(labels[target]))
            color = escape(str(nodes["color"][target]), quote=True)
            rows.append(
                f'<div class="mobile-flow-row"><div class="mobile-flow-label">'
                f'<span>{label}</span><strong>{share:.0%}</strong></div>'
                f'<div class="mobile-flow-track" role="img" aria-label="{label}: {count:,}, {share:.0%}">'
                f'<div class="mobile-flow-fill" style="width:{share * 100:.4f}%;background:{color}"></div>'
                '</div></div>'
            )
        heading = "Applications" if title == "All applications" else title
        cards.append(
            f'<section class="mobile-flow-card"><div class="mobile-flow-heading">'
            f'<span>{escape(heading)}</span><strong>{total:,}</strong></div>'
            '<p class="mobile-flow-caption">Outcomes · share of applications at this stage</p>'
            + ''.join(rows) + '</section>'
        )
    connector = '<div class="mobile-flow-connector" aria-hidden="true">↓</div>'
    return '<div class="mobile-flow">' + connector.join(cards) + '</div>'
