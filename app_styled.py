"""Streamlit dashboard for exploring 2026 job application outcomes.

The app loads the classifier's enriched application tracker, normalizes workflow
fields, and renders summary metrics plus Plotly charts for interview progress
and resume-score comparisons.

Styled copy: run with `streamlit run app_styled.py`.
Uses the same theme as the job-role charts; the original app.py is separate.
"""

from base64 import b64encode
from datetime import date, timedelta
from math import ceil, erfc, exp, floor, isfinite, sqrt
from pathlib import Path
from typing import TypeAlias, TypedDict, cast

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from streamlit.delta_generator import DeltaGenerator
from scipy.stats import ttest_ind

from job_chart_helpers import THEME


# Enriched application tracker written by classify_jobs_llm_with_matching.py.
CSV_PATH = Path(__file__).resolve().parent / "data" / "tracked_jobs_enriched.csv"
METRIC_CARD_HEIGHT = 136
CHART_TITLE_SIZE_PT = THEME.title_size - 2
CHART_TITLE_SIZE_PX = CHART_TITLE_SIZE_PT * THEME.dpi / 72
START_DATE = date(2026, 1, 1)
STALE_SUBMITTED_DAYS = 90
UNKNOWN_LABEL = "Unknown"
ALL_APPLICATIONS_LABEL = "All applications"
RESUME_FLAVOR_COLUMN = "Resume Flavor"

SANKEY_COLUMNS = ["HR Screen", "Additional Interviews", "Status"]
FILTER_COLUMNS = ["Referral", "Cover Letter"]
REQUIRED_COLUMNS = ["Company", "Date", "Parsed Date", "Resume Score", "Tailored Resume", *SANKEY_COLUMNS, *FILTER_COLUMNS]

RESUME_FILTERS = ["All applications", "Tailored Resume", "Standard Resume"]
RESUME_ORDER = ["Standard Resume", "Tailored Resume"]
RESUME_FLAVOR_ORDER = ["Legacy", "Jobhelpers", "RiseSmart"]
RESUME_FLAVOR_TEST_GROUPS = {
    "Jobhelpers": ["Jobhelpers"],
    "RiseSmart": ["RiseSmart"],
}
LEGACY_RESUME_END = date(2026, 2, 14)
JOBHELPERS_RESUME_END = date(2026, 5, 19)
PREFERRED_HR_SCREEN_ORDER = [
    "HR Screen",
    "Awaiting Next Step",
    "Did Not Hear Back",
    "Not Selected",
    "Declined",
    UNKNOWN_LABEL,
]

HR_TERMINAL_STATUSES = {"In Progress", "Did Not Hear Back"}
HR_TERMINAL_LABELS = {"In Progress": "Awaiting Next Step"}
STATUS_BUCKETS = {
    "Application Submitted": "In Progress",
    "Sent Resume": "In Progress",
    "No Open Positions": "Not Selected",
    "Not Selected": "Not Selected",
    "Position Withdrawn": "Not Selected",
    "Postition Withdrawn": "Not Selected",
    "Interviewing": "Awaiting Next Step",
}

def rgba(color: str, alpha: float) -> str:
    """Use shared chart colors for translucent Plotly marks and metric pills."""
    value = color.lstrip("#")
    red, green, blue = (int(value[index:index + 2], 16) for index in (0, 2, 4))
    return f"rgba({red}, {green}, {blue}, {alpha})"


STATUS_COLORS = {
    "In Progress": rgba(THEME.blue, 0.85),
    "Did Not Hear Back": rgba(THEME.no_screen, 0.85),
    "Not Selected": rgba(THEME.no_screen, 0.85),
    "Declined": rgba(THEME.orange, 0.85),
    "Awaiting Next Step": rgba(THEME.bright_blue, 0.85),
    "Offer Accepted": rgba(THEME.orange, 0.95),
    UNKNOWN_LABEL: rgba(THEME.no_screen, 0.75),
}
NODE_COLORS = {
    ALL_APPLICATIONS_LABEL: rgba(THEME.blue, 0.85),
    "HR Screen": rgba(THEME.blue, 0.85),
    "Additional Interviews": rgba(THEME.green, 0.85),
    "Status": rgba(THEME.blue, 0.85),
    "Fallback": rgba(THEME.no_screen, 0.75),
}


@st.cache_data
def chart_font_css() -> str:
    """Embed bundled fonts so the dashboard matches the notebook offline too."""
    declarations = []
    for weight, name in [(400, "Inter-Regular.ttf"), (700, "Inter-Bold.ttf")]:
        font_path = Path(__file__).resolve().parent / "assets" / "fonts" / name
        encoded = b64encode(font_path.read_bytes()).decode("ascii")
        declarations.append(
            f"@font-face {{ font-family: 'Inter'; src: url(data:font/ttf;base64,{encoded}) "
            f"format('truetype'); font-weight: {weight}; font-style: normal; font-display: swap; }}"
        )
    return "\n".join(declarations)


def apply_dashboard_style() -> None:
    """Apply the role-chart theme to Streamlit's page, controls, and metric boxes."""
    st.markdown(
        f"""<style>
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
        [data-testid="stHeaderLogo"] {{ border-radius: 12px; }}
        [data-testid="stLogo"] {{
            height: 8rem;
            width: auto;
            object-fit: contain;
            border-radius: 12px;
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
            border-radius: 12px;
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
            font-size: {CHART_TITLE_SIZE_PX}px !important;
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
            background: {THEME.box}; border: 0; border-radius: 12px; padding: 1.1rem 1.25rem;
        }}
        .chart-ratio-card {{ height: {METRIC_CARD_HEIGHT}px; box-sizing: border-box; }}
        [data-testid="stMetricLabel"], .chart-ratio-label {{ color: {THEME.text}; font-size: 0.875rem; }}
        [data-testid="stMetricValue"], .chart-ratio-value {{ color: {THEME.blue}; font-weight: 400; }}
        [data-testid="stPlotlyChart"] {{ border-radius: 12px; overflow: hidden; }}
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
        @media (max-width: 800px) {{ [data-testid="stMainBlockContainer"] {{ padding: 1.25rem; }} }}
        </style>""",
        unsafe_allow_html=True,
    )


def style_figure(figure: go.Figure) -> go.Figure:
    """Use the shared font, palette, rounded bars, and 36-point chart margins."""
    margin_px = round(THEME.outer_padding * 100 / 72)
    figure.update_layout(
        template="plotly_white",
        font=dict(family=THEME.font, size=THEME.small_size, color=THEME.text),
        title=dict(font=dict(family=THEME.font, size=CHART_TITLE_SIZE_PX,
                                  color=THEME.text, weight=700),
                   x=0, xanchor="left"),
        paper_bgcolor=THEME.background, plot_bgcolor=THEME.background,
        colorway=[THEME.blue, THEME.bright_blue, THEME.green, THEME.orange, THEME.no_screen],
        margin=dict(l=margin_px, r=margin_px, t=80, b=margin_px),
        hoverlabel=dict(bgcolor=THEME.box, bordercolor=THEME.track,
                        font=dict(family=THEME.font, size=THEME.small_size, color=THEME.text)),
        legend=dict(font=dict(family=THEME.font, size=THEME.small_size, color=THEME.text),
                    bgcolor="rgba(0,0,0,0)"),
        barcornerradius=12,
    )
    figure.update_xaxes(gridcolor=THEME.track, zeroline=False, showline=False,
                       tickfont=dict(color=THEME.text, size=THEME.small_size),
                       title_font=dict(color=THEME.text, size=THEME.small_size), automargin=True)
    figure.update_yaxes(gridcolor=THEME.track, zeroline=False, showline=False,
                       tickfont=dict(color=THEME.text, size=THEME.small_size),
                       title_font=dict(color=THEME.text, size=THEME.small_size), automargin=True)
    metadata = figure["layout"]["meta"]
    if isinstance(metadata, dict) and metadata.get("role_chart_style"):
        figure.update_layout(margin=dict(l=0, r=margin_px, t=80, b=margin_px),
                             title=dict(x=0, xref="container", xanchor="left", pad=dict(l=0),
                                        y=1 - 35 / cast(float, figure["layout"]["height"]), yanchor="middle"))
    return figure


def render_chart(figure: go.Figure, **kwargs) -> DeltaGenerator:
    # theme=None preserves our explicit Plotly styling in Streamlit.
    return st.plotly_chart(style_figure(figure), theme=None, **kwargs)



class ErrorResult(TypedDict):
    """Error result for statistical tests that cannot be calculated."""

    error: str


class TwoProportionSuccess(TypedDict):
    """Successful two-proportion z-test result."""

    tailored_successes: int
    tailored_total: int
    tailored_rate: float
    standard_successes: int
    standard_total: int
    standard_rate: float
    rate_difference: float
    z_score: float
    p_value: float


class TwoSampleTTestSuccess(TypedDict):
    """Successful two-sample t-test result for binary HR Screen outcomes."""

    tailored_successes: int
    tailored_total: int
    tailored_rate: float
    standard_successes: int
    standard_total: int
    standard_rate: float
    rate_difference: float
    t_statistic: float
    p_value: float


class ResumeFlavorGroupCount(TypedDict):
    """Counts for one resume-flavor comparison group."""

    hr_screens: int
    applications: int
    rate: float


class ResumeFlavorSuccess(TwoProportionSuccess):
    """Successful grouped resume-flavor z-test result."""

    baseline_group: str
    comparison_group: str
    group_counts: dict[str, ResumeFlavorGroupCount]


class LogisticRegressionSuccess(TypedDict):
    """Successful one-predictor logistic regression result."""

    sample_size: int
    successes: int
    score_mean: float
    score_std: float
    slope: float
    slope_standard_error: float
    odds_ratio: float
    z_score: float
    p_value: float


FilterSelections: TypeAlias = tuple[date, date, str, list[str], list[str]]
TwoProportionResult: TypeAlias = ErrorResult | TwoProportionSuccess
TwoSampleTTestResult: TypeAlias = ErrorResult | TwoSampleTTestSuccess
ResumeFlavorResult: TypeAlias = ErrorResult | ResumeFlavorSuccess
LogisticRegressionResult: TypeAlias = ErrorResult | LogisticRegressionSuccess


@st.cache_data
def load_applications(csv_path: Path) -> pd.DataFrame:
    """Load all application records and normalize CSV headers needed by the app."""
    # Preserve N/A as an ATS category so these records also appear in ATS charts.
    # Keep pandas' default missing-value parsing for the remaining columns.
    df = pd.read_csv(csv_path, converters={"ATS": str})
    df.columns = [column.replace("\n", " ") if isinstance(column, str) else column for column in df.columns]
    df["Parsed Date"] = pd.to_datetime(df["Date"], format="%Y.%m.%d", errors="coerce")
    df = update_stale_submitted_applications(df, date.today())
    return df


def update_stale_submitted_applications(df: pd.DataFrame, today: date) -> pd.DataFrame:
    """Mark old submitted-only applications as Did Not Hear Back."""
    updated_df = df.copy()
    stale_cutoff = today - timedelta(days=STALE_SUBMITTED_DAYS)
    submitted_mask = normalize_labels(column(updated_df, "Status")).eq("Application Submitted")
    stale_mask = column(updated_df, "Parsed Date").dt.date.lt(stale_cutoff)

    # After 90 days with only an application-submitted status, the dashboard
    # treats the application as closed without a response.
    updated_df.loc[submitted_mask & stale_mask, "Status"] = "Did Not Hear Back"
    return updated_df


def normalize_labels(series: pd.Series) -> pd.Series:
    """Return display-ready labels, replacing blank and missing values with Unknown."""
    labels = series.fillna(UNKNOWN_LABEL).astype(str).str.strip()
    return labels.mask(labels.eq("") | labels.str.lower().eq("nan"), UNKNOWN_LABEL)


def column(df: pd.DataFrame, column_name: str) -> pd.Series:
    """Return one DataFrame column with a type checker-friendly shape."""
    return cast(pd.Series, df.loc[:, column_name])


def columns(df: pd.DataFrame, column_names: list[str]) -> pd.DataFrame:
    """Return multiple DataFrame columns with a type checker-friendly shape."""
    return cast(pd.DataFrame, df.loc[:, column_names])


def filtered_copy(df: pd.DataFrame, mask: pd.Series) -> pd.DataFrame:
    """Return filtered rows as a DataFrame copy."""
    return cast(pd.DataFrame, df.loc[mask].copy())


def tailored_resume_mask(df: pd.DataFrame) -> pd.Series:
    """Identify tailored resumes from the Tailored Resume checkbox."""
    return normalize_labels(column(df, "Tailored Resume")).str.casefold().eq("true")


def resume_flavor_for_date(parsed_date: pd.Timestamp) -> str:
    """Return the resume flavor active on the application date."""
    if pd.isna(parsed_date):
        return UNKNOWN_LABEL

    application_date = parsed_date.date()
    if application_date <= LEGACY_RESUME_END:
        return "Legacy"
    if application_date <= JOBHELPERS_RESUME_END:
        return "Jobhelpers"
    return "RiseSmart"


def clean_flow_values(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Clean workflow columns and bucket raw statuses into chart-friendly outcomes."""
    flow_df = df.copy()
    for column_name in columns:
        flow_df[column_name] = normalize_labels(column(flow_df, column_name))

    # Statuses arrive at different levels of detail; charts use broader outcome buckets.
    if "Status" in flow_df.columns:
        flow_df["Status"] = column(flow_df, "Status").replace(STATUS_BUCKETS)

    return flow_df


def status_color(status: str) -> str:
    """Return the configured chart color for an application status."""
    return STATUS_COLORS.get(status, rgba(THEME.blue, 0.85))


def transparent_link_color(color: str) -> str:
    """Convert a node rgba color into a lighter Sankey link color."""
    return color.rsplit(",", 1)[0] + ", 0.3)"


def apply_hr_terminal_labels(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Move terminal HR Screen outcomes into the HR Screen step for charting."""
    flow_df = df.copy()
    # Some applications never proceed past the first step, so their final status
    # is shown directly in the HR Screen column of the Sankey.
    terminal_mask = column(flow_df, "Status").isin(list(HR_TERMINAL_STATUSES)) | column(flow_df, "HR Screen").eq(
        "False"
    )
    flow_df.loc[terminal_mask, "HR Screen"] = flow_df.loc[terminal_mask, "Status"].replace(HR_TERMINAL_LABELS)
    return flow_df, terminal_mask


def ordered_values(observed_values: pd.Series, preferred_order: list[str]) -> list[str]:
    """Sort observed values by a preferred sequence, then append any new values alphabetically."""
    observed = sorted(observed_values.dropna().unique())
    return [value for value in preferred_order if value in observed] + [
        value for value in observed if value not in preferred_order
    ]


def normal_survival_probability(z_score: float) -> float:
    """Return the right-tail probability for a standard normal z-score."""
    return 0.5 * erfc(z_score / sqrt(2))


def normal_two_sided_p_value(z_score: float) -> float:
    """Return the two-sided p-value for a standard normal z-score."""
    return erfc(abs(z_score) / sqrt(2))


def two_proportion_z_test(
    tailored_successes: int,
    tailored_total: int,
    standard_successes: int,
    standard_total: int,
) -> TwoProportionResult:
    """Test whether tailored resumes have a higher HR Screen rate than standard resumes."""
    if tailored_total == 0 or standard_total == 0:
        return {"error": "Both tailored and standard resume applications are needed for the test."}

    tailored_rate = tailored_successes / tailored_total
    standard_rate = standard_successes / standard_total
    pooled_rate = (tailored_successes + standard_successes) / (tailored_total + standard_total)
    standard_error = sqrt(pooled_rate * (1 - pooled_rate) * ((1 / tailored_total) + (1 / standard_total)))

    if standard_error == 0:
        return {"error": "The test needs variation in HR Screen outcomes to calculate a p-value."}

    z_score = (tailored_rate - standard_rate) / standard_error
    return {
        "tailored_successes": tailored_successes,
        "tailored_total": tailored_total,
        "tailored_rate": tailored_rate,
        "standard_successes": standard_successes,
        "standard_total": standard_total,
        "standard_rate": standard_rate,
        "rate_difference": tailored_rate - standard_rate,
        "z_score": z_score,
        "p_value": normal_survival_probability(z_score),
    }


def build_resume_flavor_hr_screen_test_result(df: pd.DataFrame) -> ResumeFlavorResult:
    """Compare Jobhelpers and RiseSmart HR-screen outcomes, excluding Legacy."""
    flavor_df = clean_flow_values(columns(df, [RESUME_FLAVOR_COLUMN, "HR Screen"]), ["HR Screen"])
    group_counts: dict[str, ResumeFlavorGroupCount] = {}

    for group_name, flavors in RESUME_FLAVOR_TEST_GROUPS.items():
        flavor_mask = column(flavor_df, RESUME_FLAVOR_COLUMN).isin(flavors)
        hr_screens = int((flavor_mask & column(flavor_df, "HR Screen").eq("True")).sum())
        applications = int(flavor_mask.sum())
        group_counts[group_name] = {
            "hr_screens": hr_screens,
            "applications": applications,
            "rate": hr_screens / applications if applications else 0,
        }

    baseline_group = "Jobhelpers"
    comparison_group = "RiseSmart"
    result = two_proportion_z_test(
        tailored_successes=group_counts[comparison_group]["hr_screens"],
        tailored_total=group_counts[comparison_group]["applications"],
        standard_successes=group_counts[baseline_group]["hr_screens"],
        standard_total=group_counts[baseline_group]["applications"],
    )
    if "error" in result:
        return result

    return {
        **result,
        "baseline_group": baseline_group,
        "comparison_group": comparison_group,
        "group_counts": group_counts,
    }


def prepare_resume_score_outcome_data(df: pd.DataFrame) -> pd.DataFrame:
    """Return rows with resume scores and clear HR Screen outcomes."""
    score_df = clean_flow_values(
        columns(df, ["Parsed Date", "HR Screen", "Resume Score", "Status"]),
        ["HR Screen", "Status"],
    )
    score_df["Resume Score"] = pd.to_numeric(column(score_df, "Resume Score"), errors="coerce")

    recent_cutoff = date.today() - timedelta(days=14)
    # Recent applications can still be unresolved; exclude them so score-based
    # analyses compare clearer HR Screen outcomes.
    recent_unresolved_mask = (
        column(score_df, "Parsed Date").dt.date.ge(recent_cutoff)
        & ~column(score_df, "HR Screen").eq("True")
        & ~column(score_df, "Status").eq("Not Selected")
    )
    return filtered_copy(
        score_df,
        ~recent_unresolved_mask
        & column(score_df, "HR Screen").isin(["True", "False"])
        & column(score_df, "Resume Score").notna(),
    )


def logistic_probability(linear_predictor: float) -> float:
    """Return a numerically stable logistic probability."""
    if linear_predictor >= 0:
        return 1 / (1 + exp(-linear_predictor))

    exp_value = exp(linear_predictor)
    return exp_value / (1 + exp_value)


def logistic_regression_score_test(scores: list[float], outcomes: list[int]) -> LogisticRegressionResult:
    """Fit a one-predictor logistic regression for HR Screen by resume score."""
    sample_size = len(scores)
    successes = sum(outcomes)
    if sample_size < 3:
        return {"error": "At least three scored applications are needed for the resume-score test."}
    if successes == 0 or successes == sample_size:
        return {"error": "The test needs both HR Screen and non-HR Screen outcomes."}

    score_mean = sum(scores) / sample_size
    score_variance = sum((score - score_mean) ** 2 for score in scores) / (sample_size - 1)
    score_std = sqrt(score_variance)
    if score_std == 0:
        return {"error": "The test needs variation in resume scores."}

    scaled_scores = [(score - score_mean) / score_std for score in scores]
    intercept = 0.0
    slope = 0.0
    determinant = 0.0
    info_00 = 0.0

    # Newton-Raphson fitting for a two-parameter logistic regression. Scaling
    # the score keeps the information matrix well-conditioned.
    for _ in range(50):
        gradient_intercept = 0.0
        gradient_slope = 0.0
        info_00 = 0.0
        info_01 = 0.0
        info_11 = 0.0

        for scaled_score, outcome in zip(scaled_scores, outcomes):
            probability = min(max(logistic_probability(intercept + slope * scaled_score), 1e-9), 1 - 1e-9)
            weight = probability * (1 - probability)
            residual = outcome - probability

            gradient_intercept += residual
            gradient_slope += residual * scaled_score
            info_00 += weight
            info_01 += weight * scaled_score
            info_11 += weight * scaled_score * scaled_score

        determinant = (info_00 * info_11) - (info_01 * info_01)
        if determinant <= 1e-12:
            return {"error": "The logistic regression could not estimate a stable standard error."}

        intercept_step = ((info_11 * gradient_intercept) - (info_01 * gradient_slope)) / determinant
        slope_step = ((-info_01 * gradient_intercept) + (info_00 * gradient_slope)) / determinant
        intercept += intercept_step
        slope += slope_step

        if max(abs(intercept_step), abs(slope_step)) < 1e-8:
            break

    covariance_slope = info_00 / determinant
    slope_standard_error = sqrt(covariance_slope)
    z_score = slope / slope_standard_error
    original_scale_slope = slope / score_std
    original_scale_standard_error = slope_standard_error / score_std

    return {
        "sample_size": sample_size,
        "successes": successes,
        "score_mean": score_mean,
        "score_std": score_std,
        "slope": original_scale_slope,
        "slope_standard_error": original_scale_standard_error,
        "odds_ratio": exp(original_scale_slope),
        "z_score": z_score,
        "p_value": normal_two_sided_p_value(z_score),
    }


def build_resume_score_hr_screen_test_result(df: pd.DataFrame) -> LogisticRegressionResult:
    """Build the logistic regression test for resume score and HR Screen outcome."""
    score_df = prepare_resume_score_outcome_data(df)
    scores = score_df["Resume Score"].astype(float).tolist()
    outcomes = score_df["HR Screen"].eq("True").astype(int).tolist()
    return logistic_regression_score_test(scores, outcomes)


def build_hr_screen_test_result(df: pd.DataFrame) -> TwoProportionResult:
    """Build the tailored-vs-standard HR Screen statistical test result."""
    test_df = clean_flow_values(columns(df, ["Tailored Resume", "HR Screen"]), ["HR Screen"])
    is_tailored = tailored_resume_mask(test_df)
    reached_hr_screen = column(test_df, "HR Screen").eq("True")

    return two_proportion_z_test(
        tailored_successes=int((is_tailored & reached_hr_screen).sum()),
        tailored_total=int(is_tailored.sum()),
        standard_successes=int((~is_tailored & reached_hr_screen).sum()),
        standard_total=int((~is_tailored).sum()),
    )


def build_linkedin_hr_screen_test_result(df: pd.DataFrame) -> TwoSampleTTestResult:
    """Test whether LinkedIn has a lower HR Screen rate using one-sided Welch's t-test."""
    ats_df = columns(df, ["ATS", "HR Screen"]).copy()
    ats_df["ATS"] = normalize_labels(column(ats_df, "ATS"))
    ats_df["HR Screen"] = normalize_labels(column(ats_df, "HR Screen"))
    ats_df = filtered_copy(ats_df, column(ats_df, "ATS").ne(UNKNOWN_LABEL))
    is_linkedin = column(ats_df, "ATS").str.casefold().eq("linkedin")
    reached_hr_screen = column(ats_df, "HR Screen").eq("True")
    linkedin_total = int(is_linkedin.sum())
    other_total = int((~is_linkedin).sum())
    if linkedin_total == 0 or other_total == 0:
        return {"error": "Both LinkedIn and at least one other nonblank ATS are needed for the test."}

    linkedin_outcomes = reached_hr_screen.loc[is_linkedin].astype(int)
    other_outcomes = reached_hr_screen.loc[~is_linkedin].astype(int)
    test_result = ttest_ind(linkedin_outcomes, other_outcomes, equal_var=False, alternative="less")
    test_statistic = cast(float, test_result[0])
    test_p_value = cast(float, test_result[1])
    p_value = float(test_p_value)
    if pd.isna(p_value):
        return {"error": "The HR Screen outcomes need variation to calculate the t-test."}

    linkedin_successes = int(linkedin_outcomes.sum())
    other_successes = int(other_outcomes.sum())
    linkedin_rate = linkedin_successes / linkedin_total
    other_rate = other_successes / other_total
    return {
        "tailored_successes": linkedin_successes,
        "tailored_total": linkedin_total,
        "tailored_rate": linkedin_rate,
        "standard_successes": other_successes,
        "standard_total": other_total,
        "standard_rate": other_rate,
        "rate_difference": linkedin_rate - other_rate,
        "t_statistic": float(test_statistic),
        "p_value": p_value,
    }


class SankeyBuilder:
    """Collect Sankey nodes and links while keeping labels, colors, and indexes in sync."""

    def __init__(self) -> None:
        """Initialize the Sankey with the root All applications node."""
        self.labels = [ALL_APPLICATIONS_LABEL]
        self.node_keys = [ALL_APPLICATIONS_LABEL]
        self.label_to_index = {ALL_APPLICATIONS_LABEL: 0}
        self.sources: list[int] = []
        self.targets: list[int] = []
        self.values: list[int] = []

    @staticmethod
    def node_label(column: str, value: str) -> str:
        """Translate internal node keys into concise labels shown in the chart."""
        if column == "HR Screen" and value == "True":
            return "HR Screen"
        if column == "HR Screen" and value not in {"False", UNKNOWN_LABEL}:
            return value
        if column == "Additional Interviews" and value == "True":
            return "Additional Interviews"
        if column == "Additional Interviews" and value not in {"False", UNKNOWN_LABEL}:
            return value
        if column == "Status":
            return value
        return f"{column}: {value}"

    def node_index(self, column: str, value: str) -> int:
        """Return an existing node index or create a new node for the column/value pair."""
        key = f"{column}: {value}"
        if key not in self.label_to_index:
            self.label_to_index[key] = len(self.labels)
            self.node_keys.append(key)
            self.labels.append(self.node_label(column, value))
        return self.label_to_index[key]

    def add_link(self, source_index: int, target_column: str, target_value: str, count: int) -> None:
        """Append one Sankey link from a source node to a target column/value node."""
        self.sources.append(source_index)
        self.targets.append(self.node_index(target_column, target_value))
        self.values.append(int(count))

    def add_root_links(self, df: pd.DataFrame, target_column: str) -> None:
        """Aggregate records into links from All applications to one target column."""
        if df.empty:
            return

        root_index = self.label_to_index[ALL_APPLICATIONS_LABEL]
        for target_value, count in column(df, target_column).value_counts(dropna=False).items():
            self.add_link(root_index, target_column, str(target_value), int(cast(int, count)))

    def add_grouped_links(
        self,
        df: pd.DataFrame,
        source_column: str,
        target_column: str,
        source_index: int | None = None,
    ) -> None:
        """Aggregate records into links between two workflow columns."""
        if df.empty:
            return

        counts = df.groupby([source_column, target_column], dropna=False).size()
        for grouped_values, count in counts.items():
            source_value, target_value = cast(tuple[str, str], grouped_values)
            source = source_index if source_index is not None else self.node_index(source_column, source_value)
            self.add_link(source, target_column, target_value, int(cast(int, count)))

    def node_color(self, node_key: str) -> str:
        """Return the color for a Sankey node based on its status or workflow stage."""
        if node_key == ALL_APPLICATIONS_LABEL:
            return NODE_COLORS[ALL_APPLICATIONS_LABEL]

        column, value = node_key.split(": ", 1)
        if value in STATUS_COLORS:
            return status_color(value)
        return NODE_COLORS.get(column, NODE_COLORS["Fallback"])

    def figure(self) -> go.Figure:
        """Build the Plotly Sankey figure from the collected nodes and links."""
        node_colors = [self.node_color(node_key) for node_key in self.node_keys]
        link_colors = [transparent_link_color(node_colors[target]) for target in self.targets]

        fig = go.Figure(
            data=[
                go.Sankey(
                    arrangement="snap",
                    node={
                        "label": self.labels,
                        "color": node_colors,
                        "align": "left",
                        "pad": 18,
                        "thickness": 16,
                        "line": {"color": "rgba(0,0,0,0)", "width": 0},
                    },
                    link={
                        "source": self.sources,
                        "target": self.targets,
                        "value": self.values,
                        "color": link_colors,
                    },
                )
            ]
        )
        fig.update_layout(
            title="Application Flow: All applications → HR Screen → Additional Interviews → Result",
            font={"size": 11},
            height=720,
            margin={"l": 20, "r": 20, "t": 60, "b": 20},
        )
        return fig


def build_sankey_figure(df: pd.DataFrame) -> go.Figure:
    """Build the application-flow Sankey chart for the filtered applications."""
    flow_df, hr_terminal_mask = apply_hr_terminal_labels(clean_flow_values(columns(df, SANKEY_COLUMNS), SANKEY_COLUMNS))
    builder = SankeyBuilder()

    # First split outcomes that end at HR Screen from those that continue deeper
    # into the interview process.
    terminal_df = filtered_copy(flow_df, hr_terminal_mask)
    active_df = filtered_copy(flow_df, ~hr_terminal_mask)
    builder.add_root_links(terminal_df, "HR Screen")
    builder.add_root_links(active_df, "HR Screen")

    if not active_df.empty:
        next_step_df = active_df.copy()
        # A False additional-interview flag means the application reached HR
        # screen but ended before another interview, so display its status there.
        terminal_interview_mask = column(next_step_df, "Additional Interviews").eq("False")
        next_step_df.loc[terminal_interview_mask, "Additional Interviews"] = next_step_df.loc[
            terminal_interview_mask, "Status"
        ]

        terminal_interview_df = filtered_copy(next_step_df, terminal_interview_mask)
        continuing_interview_df = filtered_copy(next_step_df, ~terminal_interview_mask)
        builder.add_grouped_links(terminal_interview_df, "HR Screen", "Additional Interviews")
        builder.add_grouped_links(continuing_interview_df, "HR Screen", "Additional Interviews")
        builder.add_grouped_links(continuing_interview_df, "Additional Interviews", "Status")

    return builder.figure()


def hr_screen_rate_axis_maximum(values: list[float]) -> float:
    """Start at 30%; expand in 5-percentage-point steps when a bar exceeds it."""
    highest = max((value for value in values if isfinite(value)), default=0.0)
    if highest <= 0.30:
        return 0.30
    return min(1.0, ceil(highest * 1.05 / 0.05) * 0.05)


def prepare_hr_screen_rate_figures(
    ats_df: pd.DataFrame, flavor_df: pd.DataFrame,
) -> tuple[go.Figure, go.Figure, go.Figure]:
    """Choose one shared rate scale from all charts after the current filters."""
    resume_figure = build_resume_hr_screen_figure(ats_df)
    flavor_figure = build_resume_flavor_effectiveness_figure(flavor_df)
    ats_figure = build_ats_hr_screen_rate_figure(ats_df)
    values = []
    for figure in [resume_figure, flavor_figure, ats_figure]:
        for trace in figure.data:
            bar = trace.to_plotly_json()
            values.extend(float(value) for value in bar.get("x" if bar.get("orientation") == "h" else "y", []))
    maximum = hr_screen_rate_axis_maximum(values)
    for figure in [resume_figure, flavor_figure]:
        figure.update_yaxes(range=[0, maximum], tickformat=".0%", dtick=0.05)
    # Rebuild the ATS tracks and annotations against the same limit as the vertical charts.
    ats_figure = build_ats_hr_screen_rate_figure(ats_df, rate_axis_maximum=maximum)
    return resume_figure, flavor_figure, ats_figure


def build_resume_hr_screen_figure(df: pd.DataFrame) -> go.Figure:
    """
    Build a bar chart comparing HR Screen rates by resume type.
    """
    hr_df = clean_flow_values(columns(df, ["Tailored Resume", "HR Screen"]), ["HR Screen"])
    hr_df["Resume Type"] = tailored_resume_mask(hr_df).replace(
        {True: "Tailored Resume", False: "Standard Resume"}
    )
    hr_df["Reached HR Screen"] = column(hr_df, "HR Screen").eq("True")
    rates = (
        hr_df.groupby("Resume Type")["Reached HR Screen"]
        .agg(["sum", "count"])
        .reindex(RESUME_ORDER, fill_value=0)
        .reset_index()
    )
    rates["rate"] = column(rates, "sum") / column(rates, "count").replace(0, float("nan"))

    fig = go.Figure(
        go.Bar(
            name="HR Screen",
            x=rates["Resume Type"],
            y=rates["rate"].fillna(0),
            text=rates["rate"].fillna(0),
            texttemplate="%{text:.1%}",
            textposition="outside",
            cliponaxis=False,
            marker={"color": NODE_COLORS["HR Screen"]},
            customdata=rates[["sum", "count"]].astype(int),
            hovertemplate=(
                "%{x}<br>HR Screen rate: %{y:.1%}<br>"
                "HR Screens: %{customdata[0]:,}/%{customdata[1]:,}<extra></extra>"
            ),
        )
    )

    fig.update_layout(
        title="HR Screen Rate by Resume Type",
        yaxis={"title": "HR Screen rate", "tickformat": ".0%", "range": [0, hr_screen_rate_axis_maximum(column(rates, "rate").fillna(0).astype(float).tolist())], "dtick": 0.05},
        xaxis={"title": None},
        showlegend=False,
        height=460,
        margin={"l": 20, "r": 20, "t": 60, "b": 20},
    )
    return fig


def prepare_ats_application_counts(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Return grouped ATS counts and the low-volume ATS names included in Other."""
    ats_df = columns(df, ["ATS"]).copy()
    ats_df["ATS"] = normalize_labels(column(ats_df, "ATS"))
    ats_df = filtered_copy(ats_df, column(ats_df, "ATS").ne(UNKNOWN_LABEL))

    raw_counts = column(ats_df, "ATS").value_counts()
    grouped_names = sorted(raw_counts.loc[raw_counts.le(5)].index.tolist())
    ats_df["ATS"] = column(ats_df, "ATS").replace(grouped_names, "Other")
    counts = cast(
        pd.DataFrame,
        ats_df.groupby("ATS").size().to_frame("count").sort_values("count").reset_index(),
    )
    return counts, grouped_names


def build_ats_role_style_figure(
    title: str,
    names: list[str],
    values: list[float],
    value_labels: list[str],
    hover_labels: list[str],
    maximum: float,
    *,
    show_zero_rates: bool = False,
) -> go.Figure:
    """Interactive Plotly equivalent of the notebook's rounded role-bar design."""
    height = max(280, 46 * len(names) + 130)
    fig = go.Figure()
    radius_x = maximum * 0.012
    half_height = THEME.bar_height / 2

    def pill_path(row: int, length: float) -> str:
        radius = min(radius_x, length / 2)
        bottom, top = row - half_height, row + half_height
        return (
            f"M {radius},{bottom} L {length-radius},{bottom} "
            f"Q {length},{bottom} {length},{row} Q {length},{top} {length-radius},{top} "
            f"L {radius},{top} Q 0,{top} 0,{row} Q 0,{bottom} {radius},{bottom} Z"
        )

    for row, (name, value, label) in enumerate(zip(names, values, value_labels)):
        bar_color = "#909090" if name.strip().casefold() == "other" else THEME.blue
        display_value = maximum * 0.008 if show_zero_rates and value == 0 else value
        if show_zero_rates and value == 0:
            bar_color = THEME.blue
        for length, color in [(maximum, THEME.track), (display_value, bar_color)]:
            if length > 0:
                fig.add_shape(type="path", path=pill_path(row, length),
                              fillcolor=color, line=dict(width=0), layer="below")
        fig.add_annotation(x=0, y=row + half_height, text=name, showarrow=False,
                           xanchor="left", yanchor="bottom", yshift=3,
                           font=dict(family=THEME.font, size=THEME.label_size, color=THEME.text))
        fig.add_annotation(x=maximum, y=row + half_height, text=f"<b>{label}</b>", showarrow=False,
                           xanchor="right", yanchor="bottom", yshift=3,
                           font=dict(family=THEME.font, size=THEME.label_size, color=THEME.text))
    # Invisible bars retain precise hover targets without changing the drawn pills.
    fig.add_trace(go.Bar(x=values, y=list(range(len(names))), orientation="h", width=THEME.bar_height,
                        marker=dict(color="rgba(0,0,0,0)", line=dict(width=0)),
                        hovertext=hover_labels, hovertemplate="%{hovertext}<extra></extra>",
                        showlegend=False))

    fig.update_layout(title=title, height=height, showlegend=False, barmode="overlay",
                      meta=dict(role_chart_style=True),
                      xaxis=dict(range=[0, maximum], visible=False, fixedrange=True),
                      yaxis=dict(range=[-half_height, max(0.8, len(names)-0.2)], visible=False, fixedrange=True))
    return fig


def build_ats_application_figure(df: pd.DataFrame) -> go.Figure:
    """Show application shares on a 0-35% scale, expanding when needed."""
    counts, _ = prepare_ats_application_counts(df)
    total = int(column(counts, "count").sum())
    names = column(counts, "ATS").astype(str).tolist()
    application_counts = column(counts, "count").astype(int).tolist()
    values = [count / total if total else 0.0 for count in application_counts]
    labels = [f"{value:.1%}" for value in values]
    hover = [f"{name}<br>Applications: {count:,}<br>Share: {label}"
             for name, count, label in zip(names, application_counts, labels)]
    highest_share = max(values, default=0.0)
    maximum = 0.35 if highest_share <= 0.35 else min(1.0, ceil(highest_share * 1.05 / 0.05) * 0.05)
    return build_ats_role_style_figure("Applications by ATS", names, values, labels, hover,
                                      maximum)


def build_ats_hr_screen_rate_figure(df: pd.DataFrame, rate_axis_maximum: float | None = None) -> go.Figure:
    """Keep the application-count order while showing HR screen rates in the same design."""
    ats_counts, grouped_names = prepare_ats_application_counts(df)
    ats_order = column(ats_counts, "ATS").tolist()
    ats_df = columns(df, ["ATS", "HR Screen"]).copy()
    ats_df["ATS"] = normalize_labels(column(ats_df, "ATS"))
    ats_df = filtered_copy(ats_df, column(ats_df, "ATS").ne(UNKNOWN_LABEL))
    ats_df["ATS"] = column(ats_df, "ATS").replace(grouped_names, "Other")
    ats_df["Reached HR Screen"] = normalize_labels(column(ats_df, "HR Screen")).eq("True")
    rates = cast(pd.DataFrame, ats_df.groupby("ATS")["Reached HR Screen"].agg(["sum", "count"])
                 .reindex(ats_order, fill_value=0).reset_index())
    names = column(rates, "ATS").astype(str).tolist()
    screens = column(rates, "sum").astype(int).tolist()
    totals = column(rates, "count").astype(int).tolist()
    values = [float(screen)/float(total) if total else 0.0 for screen, total in zip(screens, totals)]
    labels = [f"{rate:.1%}" for rate in values]
    hover = [f"{name}<br>HR screens: {screen:,} / {total:,}<br>Rate: {label}"
             for name, screen, total, label in zip(names, screens, totals, labels)]
    maximum = rate_axis_maximum if rate_axis_maximum is not None else hr_screen_rate_axis_maximum(values)
    return build_ats_role_style_figure("HR screen rate by ATS", names, values, labels, hover,
                                      maximum, show_zero_rates=True)


def prepare_ats_resume_scores(df: pd.DataFrame) -> pd.DataFrame:
    """Use finite scores and known ATS labels for both the plot and test."""
    if "ATS" not in df.columns:
        return pd.DataFrame(columns=["ATS Group", "Resume Score"])
    score_df = columns(df, ["ATS", "Resume Score"]).copy()
    labels = normalize_labels(column(score_df, "ATS"))
    score_df["Resume Score"] = pd.to_numeric(column(score_df, "Resume Score"), errors="coerce")
    valid = (
        labels.str.casefold().ne(UNKNOWN_LABEL.casefold())
        & column(score_df, "Resume Score").notna()
        & ~column(score_df, "Resume Score").isin([float("inf"), float("-inf")])
    )
    score_df["ATS Group"] = labels.str.casefold().eq("linkedin").map(
        {True: "LinkedIn", False: "Other Applicant Tracking Systems"}
    )
    return filtered_copy(score_df, valid)


def render_ats_resume_score_comparison(filtered_df: pd.DataFrame) -> None:
    """Compare LinkedIn resume scores with all other known Applicant Tracking Systems pooled."""
    st.subheader("Resume Scores: LinkedIn vs. Other Applicant Tracking Systems")
    score_df = prepare_ats_resume_scores(filtered_df)
    st.caption(
        "Uses the active filters. Other Applicant Tracking Systems pools all known non-LinkedIn systems. "
        "Missing, nonnumeric, or infinite scores and unknown Applicant Tracking Systems are excluded."
    )
    if score_df.empty:
        st.info("No valid resume scores with a known ATS match the selected filters.")
        return

    groups = {
        name: column(score_df, "Resume Score").loc[column(score_df, "ATS Group").eq(name)]
        for name in ["LinkedIn", "Other Applicant Tracking Systems"]
    }
    fig = go.Figure()
    for (name, scores), color in zip(groups.items(), [THEME.blue, THEME.blue]):
        fig.add_trace(go.Box(
            name=f"{name} (n={len(scores)})", y=scores, boxpoints="all",
            jitter=0.25, pointpos=0, marker={"size": 5, "opacity": 0.55},
            line={"color": color},
            hovertemplate="%{x}<br>Resume Score: %{y}<extra></extra>",
        ))
    lowest_score = cast(float, column(score_df, "Resume Score").min())
    lower_bound = floor(lowest_score / 5) * 5
    fig.update_layout(
        yaxis_title="Resume Score", yaxis=dict(range=[lower_bound, None], autorange="max", tickmode="linear", tick0=lower_bound, dtick=5, showticklabels=True),
        showlegend=False, height=460,
        margin={"l": 20, "r": 20, "t": 30, "b": 20},
    )
    render_chart(fig, width="stretch")
    comparison_table = pd.DataFrame([
        {"ATS Group": name, "Scored applications": len(scores),
         "Mean score": scores.mean(), "Median score": scores.median()}
        for name, scores in groups.items()
    ])
    # HTML allows matching alignment for numeric headers and cells.
    table_html = comparison_table.to_html(
        index=False, escape=True, border=0, na_rep="-",
        table_id="ats-score-comparison",
        formatters={"Mean score": "{:.1f}".format, "Median score": "{:g}".format},
    )
    st.html(
        """<style>
        #ats-score-comparison { width: 100%; border-collapse: collapse; font-size: calc(1rem - 2pt); }
        #ats-score-comparison th, #ats-score-comparison td {
            padding: 0.5rem 0.75rem;
            border-bottom: 1px solid var(--secondary-background-color, #8884);
            text-align: left;
        }
        #ats-score-comparison th:nth-child(n+2),
        #ats-score-comparison td:nth-child(n+2) { text-align: center; }
        </style>""" + table_html
    )

    linkedin, others = groups["LinkedIn"], groups["Other Applicant Tracking Systems"]
    if min(len(linkedin), len(others)) < 2:
        st.info("At least two scored applications in each group are needed for the statistical test.")
        return
    if linkedin.var() == 0 and others.var() == 0:
        st.info("The statistical test needs score variation in at least one group.")
        return

    result = ttest_ind(linkedin, others, equal_var=False, alternative="two-sided")
    statistic = cast(float, result[0])
    p_value = cast(float, result[1])
    if not (pd.notna(statistic) and pd.notna(p_value)):
        st.info("The statistical test could not estimate a finite result for these scores.")
        return
    metrics = st.columns(3)
    render_test_metric(metrics[0], "Mean resume score difference", f"{linkedin.mean() - others.mean():+.2f} points",
                       "LinkedIn minus other ATS. Values are resume score points, not percentage points.")
    render_test_metric(metrics[1], "Welch t-statistic", f"{statistic:.3f}")
    render_test_metric(metrics[2], "p-value (two-sided)", format_test_p_value(p_value))
    st.caption(
        "Two-sided Welch independent-samples t-test: H0 the population mean resume scores "
        "are equal; H1 they differ. Unequal variances are allowed; applications are assumed "
        "independent. This is an observational comparison and does not establish an ATS effect."
    )
    if p_value < 0.05:
        direction = "higher" if linkedin.mean() > others.mean() else "lower"
        render_test_result(f"✅ Evidence that LinkedIn's mean resume score is {direction} than other ATS (α = 0.05).")
    else:
        render_test_result("⛔ No statistically significant evidence of a mean resume score difference between LinkedIn and other ATS (α = 0.05).")


def render_ats_application_chart(filtered_df: pd.DataFrame, rate_figure: go.Figure | None = None) -> None:
    """Render the ATS application chart and identify systems grouped as Other."""
    _, grouped_names = prepare_ats_application_counts(filtered_df)
    count_column, mix_column = st.columns(2)
    with count_column:
        render_chart(build_ats_application_figure(filtered_df), width="stretch")
    with mix_column:
        render_chart(rate_figure if rate_figure is not None else build_ats_hr_screen_rate_figure(filtered_df), width="stretch")
    if grouped_names:
        st.caption("Grouped as Other (5 or fewer applications each): " + ", ".join(grouped_names))


def render_test_result(message: str) -> None:
    """Match the result box and text to its green or red result emoji."""
    positive = message.startswith("✅")
    color = "green" if positive else "red"
    renderer = st.success if positive else st.error
    renderer(f":{color}[{message}]")


def format_test_p_value(value: float) -> str:
    """Use the same precision for every test while preserving very small p-values."""
    return "<0.0001" if value < 0.0001 else f"{value:.4f}"


def render_test_metric(container: DeltaGenerator, label: str, value: str, help_text: str | None = None) -> None:
    """Shared label/value presentation for test-specific summary results."""
    container.metric(label, value, help=help_text, height=METRIC_CARD_HEIGHT)


def render_ratio_rate_metric(
    container: DeltaGenerator,
    label: str,
    successes: int,
    total: int,
    rate: float,
    delta: float,
) -> None:
    """Render a ratio metric with a smaller inline rate and comparison pill."""
    direction = "green" if delta >= 0 else "red"
    # Read the same theme tokens used by Streamlit's native metric pills.
    delta_color = st.get_option(f"theme.{direction}TextColor") or ("#166534" if delta >= 0 else "#991b1b")
    delta_background = st.get_option(f"theme.{direction}BackgroundColor") or rgba(delta_color, 0.12)
    delta_arrow = "↑" if delta >= 0 else "↓"
    container.markdown(
        f"""
        <div class="chart-ratio-card" style="line-height: 1.25;">
            <div class="chart-ratio-label" style="font-size: 0.875rem; margin-bottom: 0.25rem;">{label}</div>
            <div class="chart-ratio-value" style="font-size: 2.25rem; white-space: nowrap;">
                {successes:,}/{total:,}
                <span style="font-size: 1rem;">({rate:.1%})</span>
            </div>
            <span style="display: inline-block; color: {delta_color}; background: {delta_background};
                         border-radius: 0.5rem; padding: 0.05rem 0.35rem; font-size: 0.875rem;">
                {delta_arrow} {abs(delta) * 100:.1f} pp
            </span>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_linkedin_hr_screen_test(filtered_df: pd.DataFrame) -> None:
    """Render the LinkedIn-versus-other-ATS HR Screen rate comparison."""
    result = build_linkedin_hr_screen_test_result(filtered_df)
    st.subheader("LinkedIn vs. Other Applicant Tracking Systems")
    if "error" in result:
        st.info(result["error"])
        return

    difference_points = result["rate_difference"] * 100
    comparison_order = "LinkedIn minus other ATS. Values are in percentage points (pp)."
    overall_rate = (result["tailored_successes"] + result["standard_successes"]) / (
        result["tailored_total"] + result["standard_total"]
    )
    linkedin_vs_overall = result["tailored_rate"] - overall_rate
    other_vs_overall = result["standard_rate"] - overall_rate
    metric_columns = st.columns(4)
    render_ratio_rate_metric(
        metric_columns[0],
        "HR screens · LinkedIn",
        result["tailored_successes"],
        result["tailored_total"],
        result["tailored_rate"],
        linkedin_vs_overall,
    )
    render_ratio_rate_metric(
        metric_columns[1],
        "HR screens · Other ATS",
        result["standard_successes"],
        result["standard_total"],
        result["standard_rate"],
        other_vs_overall,
    )
    render_test_metric(metric_columns[2], "HR screen rate difference", f"{difference_points:+.1f} pp",
                       comparison_order)
    render_test_metric(metric_columns[3], "p-value (one-sided)", format_test_p_value(result["p_value"]))

    st.caption(f"Counts show HR screens / applications; percentages show each group's rate. Pills show the difference from the combined rate ({overall_rate:.1%}) in percentage points (pp).")
    st.caption(
        "One-sided Welch independent-samples t-test on binary HR Screen outcomes: "
        "H0 the LinkedIn HR Screen rate is greater than or equal to the rate for all other nonblank ATS values; "
        "H1 the LinkedIn rate is lower."
    )
    if result["p_value"] < 0.05:
        render_test_result("✅ Evidence that LinkedIn has a lower HR screen rate than other ATS (α = 0.05).")
    else:
        render_test_result(
            "⛔ No statistically significant evidence that LinkedIn has a lower HR screen rate "
            "than other ATS (α = 0.05)."
        )


def build_resume_flavor_effectiveness_figure(df: pd.DataFrame) -> go.Figure:
    """Build a bar chart of HR Screen rate by resume flavor."""
    flavor_df = clean_flow_values(columns(df, [RESUME_FLAVOR_COLUMN, "HR Screen"]), ["HR Screen"])
    flavor_df["Reached HR Screen"] = column(flavor_df, "HR Screen").eq("True")

    effectiveness = cast(
        pd.DataFrame,
        flavor_df.groupby(RESUME_FLAVOR_COLUMN, dropna=False)
        .agg(applications=("Reached HR Screen", "size"), hr_screens=("Reached HR Screen", "sum"))
        .reindex(RESUME_FLAVOR_ORDER)
    )
    effectiveness = filtered_copy(effectiveness, column(effectiveness, "applications").notna()).reset_index()
    effectiveness["applications"] = column(effectiveness, "applications").astype(int)
    effectiveness["hr_screens"] = column(effectiveness, "hr_screens").astype(int)
    effectiveness["hr_screen_rate"] = column(effectiveness, "hr_screens") / column(effectiveness, "applications")

    fig = go.Figure(
        data=[
            go.Bar(
                x=effectiveness[RESUME_FLAVOR_COLUMN],
                y=effectiveness["hr_screen_rate"],
                marker={"color": NODE_COLORS["HR Screen"]},
                customdata=effectiveness[["hr_screens", "applications"]],
                text=effectiveness["hr_screen_rate"].map(lambda value: f"{value:.1%}"),
                textposition="outside",
                hovertemplate=(
                    "%{x}<br>HR Screen rate: %{y:.1%}<br>"
                    "HR screens: %{customdata[0]:,}<br>Applications: %{customdata[1]:,}<extra></extra>"
                ),
            )
        ]
    )
    fig.update_layout(
        title="Resume Flavor Effectiveness by HR Screen Rate",
        yaxis={"title": "HR Screen rate", "tickformat": ".0%", "range": [0, hr_screen_rate_axis_maximum(column(effectiveness, "hr_screen_rate").fillna(0).astype(float).tolist())], "dtick": 0.05},
        xaxis={"title": None},
        height=420,
        margin={"l": 20, "r": 20, "t": 60, "b": 20},
    )
    return fig


def build_resume_score_hr_screen_box_figure(df: pd.DataFrame) -> go.Figure:
    """Build a box plot comparing resume scores by HR Screen result."""
    score_df = prepare_resume_score_outcome_data(df)

    fig = go.Figure()
    for hr_screen, line_color, fill_color in [
        ("False", rgba(THEME.no_screen, 0.85), rgba(THEME.no_screen, 0.25)),
        ("True", NODE_COLORS["HR Screen"], rgba(THEME.blue, 0.25)),
    ]:
        hr_scores = column(score_df, "Resume Score").loc[column(score_df, "HR Screen").eq(hr_screen)]
        if hr_scores.empty:
            continue

        fig.add_trace(
            go.Box(
                name={"False": "None", "True": "Initial Interview"}[hr_screen],
                y=hr_scores,
                boxpoints="all",
                jitter=0.25,
                pointpos=0,
                marker={"size": 5, "opacity": 0.55},
                line={"color": line_color},
                fillcolor=fill_color,
                hovertemplate="HR Screen: %{x}<br>Resume Score: %{y}<extra></extra>",
            )
        )

    fig.update_layout(
        title="Resume Score by Initial Interview Outcome",
        yaxis={"title": "Resume Score"},
        xaxis={"title": ""},
        showlegend=False,
        height=460,
        margin={"l": 20, "r": 20, "t": 60, "b": 20},
    )
    return fig


def prepare_chart_data(applications: pd.DataFrame) -> pd.DataFrame:
    """Filter out unusable rows and add normalized helper columns for sidebar filters."""
    has_company = column(applications, "Company").notna() & column(applications, "Company").astype(str).str.strip().ne("")
    chart_df = filtered_copy(applications, has_company)
    chart_df = filtered_copy(chart_df, column(chart_df, "Parsed Date").dt.date.ge(START_DATE))
    chart_df[RESUME_FLAVOR_COLUMN] = column(chart_df, "Parsed Date").map(resume_flavor_for_date)

    for filter_column in FILTER_COLUMNS:
        chart_df[f"{filter_column} Filter"] = normalize_labels(column(chart_df, filter_column))

    return chart_df


def render_checkbox_filter(label: str, options: list[str], key_prefix: str) -> list[str]:
    """Keep the original multi-selection behavior with visible checkbox options."""
    selected = []
    with st.container(key=f"{key_prefix}_group", gap="xxsmall"):
        with st.container(key=f"{key_prefix}_heading"):
            st.markdown(label)
        with st.container(key=f"{key_prefix}_options", gap=None):
            for option in options:
                display_label = {"True": "Yes", "False": "No"}.get(option, option)
                if st.checkbox(display_label, value=True, key=f"{key_prefix}_{option}"):
                    selected.append(option)
    return selected


def render_filters(chart_df: pd.DataFrame, min_date: date, max_date: date) -> FilterSelections:
    """Render sidebar filters, then return the selected values."""
    with st.sidebar, st.container(key="sidebar_filters"):
        selected_date_range = st.slider(
            "📅 Date range",
            value=(min_date, max_date),
            min_value=min_date,
            max_value=max_date,
        )
        resume_type_filter = st.radio("✂️ Resume Tailoring", RESUME_FILTERS)

        referral_options = sorted(column(chart_df, "Referral Filter").unique())
        cover_letter_options = sorted(column(chart_df, "Cover Letter Filter").unique())
        referral_filter = render_checkbox_filter("🤝 Referral", referral_options, "filter_referral")
        cover_letter_filter = render_checkbox_filter("✉️ Cover Letter", cover_letter_options, "filter_cover_letter")

    if len(selected_date_range) == 2:
        start_date, end_date = selected_date_range
    else:
        start_date = end_date = selected_date_range[0]

    return start_date, end_date, resume_type_filter, referral_filter, cover_letter_filter


def filter_applications(
    chart_df: pd.DataFrame,
    start_date: date,
    end_date: date,
    resume_type_filter: str,
    referral_filter: list[str],
    cover_letter_filter: list[str],
) -> pd.DataFrame:
    """Apply date, resume-type, referral, and cover-letter filters to chart data."""
    filtered_df = filtered_copy(
        chart_df,
        column(chart_df, "Parsed Date").dt.date.between(start_date, end_date)
        & column(chart_df, "Referral Filter").isin(referral_filter)
        & column(chart_df, "Cover Letter Filter").isin(cover_letter_filter),
    )

    if resume_type_filter == "Tailored Resume":
        return filtered_copy(filtered_df, tailored_resume_mask(filtered_df))
    if resume_type_filter == "Standard Resume":
        return filtered_copy(filtered_df, ~tailored_resume_mask(filtered_df))
    return filtered_df


def average_applications_per_week(filtered_df: pd.DataFrame, start_date: date, end_date: date) -> float:
    """Return applications per week across the selected inclusive date range."""
    selected_days = max((end_date - start_date).days + 1, 1)
    selected_weeks = selected_days / 7
    return len(filtered_df) / selected_weeks


def render_metrics(filtered_df: pd.DataFrame, start_date: date, end_date: date) -> None:
    """Render the top-level application count metrics."""
    metric_columns = st.columns(5)
    metric_columns[0].metric("Applications", f"{len(filtered_df):,}")
    metric_columns[1].metric(
        "Avg. Applications per Week",
        f"{average_applications_per_week(filtered_df, start_date, end_date):,.1f}",
    )
    metric_columns[2].metric("Companies", f"{filtered_df['Company'].nunique():,}")
    metric_columns[3].metric("Tailored Resume", f"{tailored_resume_mask(filtered_df).sum():,}")
    metric_columns[4].metric("Standard Resume", f"{(~tailored_resume_mask(filtered_df)).sum():,}")


def render_filtered_data_table(filtered_df: pd.DataFrame) -> None:
    """Render filtered records with anonymized companies and selected columns hidden."""
    hidden_columns = [
        "Parsed Date",
        "Referral Filter",
        "Cover Letter Filter",
        "Job Posting",
        "Notes",
        "Job ID",
        "Date of Last Contact",
        "Days since First Contact",
        "Days since Last Contact",
    ]
    display_df = filtered_df.drop(columns=hidden_columns, errors="ignore").copy()
    company_codes, _ = pd.factorize(display_df["Company"])
    display_df["Company"] = [
        f"Company {code + 1}" if code >= 0 else UNKNOWN_LABEL
        for code in company_codes
    ]
    st.dataframe(
        display_df.sort_values(
            "Date",
            ascending=False,
        ),
        width="stretch",
        hide_index=True,
    )


def render_hr_screen_test(filtered_df: pd.DataFrame) -> None:
    """Render the statistical test comparing HR Screen rates by resume type."""
    result = build_hr_screen_test_result(filtered_df)
    # st.subheader("Tailored Resume HR Screen Test")

    if "error" in result:
        st.info(result["error"])
        return

    difference_points = result["rate_difference"] * 100
    comparison_order = "Tailored resume minus standard resume. Values are in percentage points (pp)."
    overall_rate = (result["tailored_successes"] + result["standard_successes"]) / (
        result["tailored_total"] + result["standard_total"]
    )
    tailored_vs_overall = result["tailored_rate"] - overall_rate
    standard_vs_overall = result["standard_rate"] - overall_rate

    metric_columns = st.columns(4)
    render_ratio_rate_metric(metric_columns[0], "HR screens · Standard resume",
                             result["standard_successes"], result["standard_total"],
                             result["standard_rate"], standard_vs_overall)
    render_ratio_rate_metric(metric_columns[1], "HR screens · Tailored resume",
                             result["tailored_successes"], result["tailored_total"],
                             result["tailored_rate"], tailored_vs_overall)
    render_test_metric(metric_columns[2], "HR screen rate difference", f"{difference_points:+.1f} pp",
                       comparison_order)
    render_test_metric(metric_columns[3], "p-value (one-sided)", format_test_p_value(result["p_value"]))

    st.caption(f"Counts show HR screens / applications; percentages show each group's rate. Pills show the difference from the combined rate ({overall_rate:.1%}) in percentage points (pp).")

    # The alternative hypothesis matches the dashboard question: tailored
    # resumes are more likely to produce an HR screen than standard resumes.
    st.caption(
        "One-sided two-proportion z-test: H0 tailored resumes are not more likely "
        "to lead to an HR screen; H1 tailored resumes are more likely."
    )

    if result["p_value"] < 0.05 and result["rate_difference"] > 0:
        render_test_result("✅ Evidence that tailored resumes have a higher HR screen rate than standard resumes (α = 0.05).")
    else:
        render_test_result("⛔ No statistically significant evidence that tailored resumes have a higher HR screen rate than standard resumes (α = 0.05).")


def render_resume_flavor_effectiveness(filtered_df: pd.DataFrame, rate_figure: go.Figure | None = None) -> None:
    """Render the HR Screen effectiveness chart for each resume flavor."""
    st.subheader("Resume Flavor Effectiveness")
    st.caption(
        "I used a few different flavors of my resume across the job search and each resume flavor is "
        "assigned based on the application date."
    )
    st.markdown("""
        - [*Legacy*](https://1drv.ms/b/c/3917826facbdd544/IQDgIh7nNdAuQpyRr38lX3TCAcXzEb_dmNXHKtkQc7i5BJc?e=CdB6TC) is a 3-page resume from several years ago with updates to reflect more recent experiences. The Legacy flavor was used through February 14, 2026.
        - [*Jobhelpers*](https://1drv.ms/b/c/3917826facbdd544/IQBE1b2sb4IXIIA5yh0AAAAAAaUd7wlV7MwF2-PL5cTrBWs?e=iEpDGU) was a flavor created by a commercial service and was used between February 15, 2026, and May 19, 2026.
        - [*RiseSmart*](https://kajensen.io/resume) is the current flavor created in collaboration with Randstadt RiseSmart outplacement service and has been used since May 20, 2026. This is also the only flavor that has consistently been tailored for each application.
        """)
    render_chart(rate_figure if rate_figure is not None else build_resume_flavor_effectiveness_figure(filtered_df), width="stretch")


def render_resume_flavor_hr_screen_test(filtered_df: pd.DataFrame) -> None:
    """Render the Jobhelpers-versus-RiseSmart test for HR-screen outcome."""
    result = build_resume_flavor_hr_screen_test_result(filtered_df)
    # st.subheader("Resume Flavor HR Screen Test")

    if "error" in result:
        st.info(result["error"])
        return

    baseline_group = result["baseline_group"]
    comparison_group = result["comparison_group"]
    group_counts = result["group_counts"]
    baseline_counts = group_counts[baseline_group]
    comparison_counts = group_counts[comparison_group]
    difference_points = result["rate_difference"] * 100
    comparison_order = "RiseSmart minus Jobhelpers. Values are in percentage points (pp)."
    overall_rate = (baseline_counts["hr_screens"] + comparison_counts["hr_screens"]) / (
        baseline_counts["applications"] + comparison_counts["applications"]
    )
    baseline_vs_overall = baseline_counts["rate"] - overall_rate
    comparison_vs_overall = comparison_counts["rate"] - overall_rate

    metric_columns = st.columns(4)
    render_ratio_rate_metric(metric_columns[0], f"HR screens · {baseline_group}",
                             baseline_counts["hr_screens"], baseline_counts["applications"],
                             baseline_counts["rate"], baseline_vs_overall)
    render_ratio_rate_metric(metric_columns[1], f"HR screens · {comparison_group}",
                             comparison_counts["hr_screens"], comparison_counts["applications"],
                             comparison_counts["rate"], comparison_vs_overall)
    render_test_metric(metric_columns[2], "HR screen rate difference", f"{difference_points:+.1f} pp",
                       comparison_order)
    render_test_metric(metric_columns[3], "p-value (one-sided)", format_test_p_value(result["p_value"]))

    st.caption(f"Counts show HR screens / applications; percentages show each group's rate. Pills show the difference from the combined rate ({overall_rate:.1%}) in percentage points (pp).")
    st.caption(
        "One-sided two-proportion z-test: H0 RiseSmart is not more likely to lead to an HR screen "
        "than Jobhelpers; H1 RiseSmart is more likely."
    )

    if result["p_value"] < 0.05 and result["rate_difference"] > 0:
        render_test_result("✅ Evidence that RiseSmart has a higher HR screen rate than Jobhelpers (α = 0.05).")
    else:
        render_test_result("⛔ No statistically significant evidence that RiseSmart has a higher HR screen rate than Jobhelpers (α = 0.05).")


def render_resume_score_hr_screen_test(filtered_df: pd.DataFrame) -> None:
    """Render the logistic regression test for resume score and HR Screen outcome."""
    result = build_resume_score_hr_screen_test_result(filtered_df)
    # st.subheader("Resume Score HR Screen Test")

    if "error" in result:
        st.info(result["error"])
        return

    metric_columns = st.columns(4)
    render_test_metric(metric_columns[0], "Scored applications", f"{result['sample_size']:,}")
    render_test_metric(metric_columns[1], "HR screens", f"{result['successes']:,}")
    render_test_metric(metric_columns[2], "Odds ratio per score point", f"{result['odds_ratio']:.3f}",
                       "Change in HR screen odds for one additional resume score point. An odds ratio of 1 means no association.")
    render_test_metric(metric_columns[3], "p-value (two-sided)", format_test_p_value(result["p_value"]))

    st.caption(
        "Logistic regression: HR Screen is the binary outcome and Resume Score is the predictor. "
        "The odds ratio is the estimated change in HR Screen odds for a one-point increase in resume score."
    )

    if result["p_value"] < 0.05:
        direction = "higher" if result["odds_ratio"] > 1 else "lower"
        render_test_result(
            f"✅ Evidence that higher resume scores are associated with {direction} HR screen odds (α = 0.05)."
        )
    else:
        render_test_result("⛔ No statistically significant evidence of an association between resume score and HR screen odds (α = 0.05).")


def validate_input(applications: pd.DataFrame) -> None:
    """Stop the app with a helpful message if the CSV is missing required columns."""
    missing_columns = [column for column in REQUIRED_COLUMNS if column not in applications.columns]
    if missing_columns:
        st.error(f"Missing columns in CSV: {missing_columns}")
        st.stop()


def main() -> None:
    """Run the Streamlit dashboard."""
    st.set_page_config(page_title="Job Applications in 2026", layout="wide")
    apply_dashboard_style()
    st.logo(str(Path(__file__).resolve().parent / "assets" / "logo_resume.jpeg"), size="large")
    st.title("Job Applications in 2026")

    if not CSV_PATH.exists():
        st.error(f"CSV file not found: {CSV_PATH.resolve()}")
        st.stop()

    applications = load_applications(CSV_PATH)
    validate_input(applications)
    chart_df = prepare_chart_data(applications)

    valid_dates = chart_df["Parsed Date"].dropna()
    if valid_dates.empty:
        st.error("No valid dates were found in the Date column.")
        st.stop()

    min_date = max(valid_dates.min().date(), START_DATE)
    max_date = valid_dates.max().date()
    filters = render_filters(chart_df, min_date, max_date)
    start_date, end_date, resume_type_filter, referral_filter, cover_letter_filter = filters
    filtered_df = filter_applications(
        chart_df,
        start_date,
        end_date,
        resume_type_filter,
        referral_filter,
        cover_letter_filter,
    )

    render_metrics(filtered_df, start_date, end_date)
    if filtered_df.empty:
        st.warning("No applications match the selected filters.")
        st.stop()

    # Resume Tailoring and ATS analyses exclude N/A ATS records.
    ats_analysis_df = filtered_copy(filtered_df, normalize_labels(column(filtered_df, "ATS")).ne("N/A"))

    ats_labels = normalize_labels(column(filtered_df, "ATS")).str.casefold()
    resume_flavor_df = filtered_copy(filtered_df, ~ats_labels.isin(["n/a", UNKNOWN_LABEL.casefold()]))
    resume_rate_figure, flavor_rate_figure, ats_rate_figure = prepare_hr_screen_rate_figures(
        ats_analysis_df, resume_flavor_df,
    )

    application_flow_tab, resume_flavor_tab, hr_screen_tab, ats_tab = st.tabs(
        ["🔀 Application Flow", "📄 Resume Flavor", "✂️ Resume Tailoring", "🗂️ Applicant Tracking System"],
        key="dashboard_tabs",
    )

    with application_flow_tab:
        render_chart(build_sankey_figure(filtered_df), width="stretch")

        with st.expander("Filtered data"):
            render_filtered_data_table(filtered_df)

    with hr_screen_tab:
        render_chart(resume_rate_figure, width="stretch")
        st.caption(
            "Tailored resumes are applications marked TRUE in Tailored Resume."
        )
        render_hr_screen_test(ats_analysis_df)

        st.subheader("Resume Score")
        render_chart(build_resume_score_hr_screen_box_figure(ats_analysis_df), width="stretch")
        render_resume_score_hr_screen_test(ats_analysis_df)

    with resume_flavor_tab:
        # Resume flavor comparisons require a known, applicable ATS.
        render_resume_flavor_effectiveness(resume_flavor_df, flavor_rate_figure)
        render_resume_flavor_hr_screen_test(resume_flavor_df)

    with ats_tab:
        render_ats_application_chart(ats_analysis_df, ats_rate_figure)
        render_linkedin_hr_screen_test(ats_analysis_df)
        render_ats_resume_score_comparison(ats_analysis_df)


if __name__ == "__main__":
    main()
