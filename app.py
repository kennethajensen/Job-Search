"""Streamlit dashboard for exploring 2026 job application outcomes.

The app loads the classifier's enriched application tracker, normalizes workflow
fields, and renders summary metrics plus Plotly charts for interview progress
and resume-score comparisons.

Run with `streamlit run app.py`. Styling is shared with the job-role charts
through style_helpers.py; the original dashboard is in archive/app.py.
"""

from datetime import date, timedelta
from importlib import reload
from math import ceil, erfc, exp, floor, isfinite, sqrt
from pathlib import Path
from typing import TypeAlias, TypedDict, cast

import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.basedatatypes import BaseTraceType
import streamlit as st
from streamlit.delta_generator import DeltaGenerator
from scipy.stats import ttest_ind
from job_application_data_refresh import (
    MatchingPaths, MatchingBusyError, observed_data_revision, refresh_application_matches,
)

import style_helpers

# Streamlit reruns this script while imported modules may remain cached.
# Reload the shared theme so styling edits take effect on the next rerun.
reload(style_helpers)

from style_helpers import (
    THEME, NODE_COLORS, STATUS_COLORS, dashboard_style_css, rgba,
    style_plotly_figure, build_stage_flow_figures, sentence_case,
    ChartData, RoleRateTests, RoleScoreAssociation, prepare_role_chart_data, test_role_screen_rates, test_role_score_association, build_ats_role_style_figure, add_plotly_value_box, classification_workflow_diagram,
)


# Enriched application tracker written by categorize_job_postings_w_llm.py.
CSV_PATH = Path(__file__).resolve().parent / "data" / "tracked_jobs_enriched.csv"
MATCHING_PATHS = MatchingPaths.for_project(Path(__file__).resolve().parent)
START_DATE = date(2026, 1, 1)
STALE_SUBMITTED_DAYS = 90
TOKYO_TRIP_START = date(2026, 2, 26)
TOKYO_TRIP_END = date(2026, 3, 13)
WALGREENS_START_DATE = date(2026, 9, 14)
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

def apply_dashboard_style() -> None:
    """Render the shared dashboard stylesheet."""
    st.markdown(dashboard_style_css(), unsafe_allow_html=True)


def render_chart(figure: go.Figure, **kwargs) -> DeltaGenerator:
    # theme=None preserves our explicit Plotly styling in Streamlit.
    return st.plotly_chart(style_plotly_figure(figure), theme=None, **kwargs)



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
    """Successful two-sample t-test result for binary HR screen outcomes."""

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
def load_applications(csv_path: Path, file_version: str, as_of: date) -> pd.DataFrame:
    """Cache by file contents and day, so replacements and aging stay current."""
    # Preserve N/A as an ATS category so these records also appear in ATS charts.
    # Keep pandas' default missing-value parsing for the remaining columns.
    df = pd.read_csv(csv_path, converters={"ATS": str})
    df.columns = [column.replace("\n", " ") if isinstance(column, str) else column for column in df.columns]
    df["Parsed Date"] = pd.to_datetime(df["Date"], format="%Y.%m.%d", errors="coerce")
    df = update_stale_submitted_applications(df, as_of)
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
    """Move terminal HR screen outcomes into the HR screen step for charting."""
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
    """Test whether tailored resumes have a higher HR screen rate than standard resumes."""
    if tailored_total == 0 or standard_total == 0:
        return {"error": "I need applications with both tailored and standard resumes to make this comparison."}

    tailored_rate = tailored_successes / tailored_total
    standard_rate = standard_successes / standard_total
    pooled_rate = (tailored_successes + standard_successes) / (tailored_total + standard_total)
    standard_error = sqrt(pooled_rate * (1 - pooled_rate) * ((1 / tailored_total) + (1 / standard_total)))

    if standard_error == 0:
        return {"error": "The HR screen outcomes in this selection do not vary enough to calculate a p-value."}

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
    """Return rows with resume scores and clear HR screen outcomes."""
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
    """Fit a one-predictor logistic regression for HR screen by resume score."""
    sample_size = len(scores)
    successes = sum(outcomes)
    if sample_size < 3:
        return {"error": "I need at least three applications with resume scores to look at this relationship."}
    if successes == 0 or successes == sample_size:
        return {"error": "This test needs applications that reached an HR screen as well as applications that did not."}

    score_mean = sum(scores) / sample_size
    score_variance = sum((score - score_mean) ** 2 for score in scores) / (sample_size - 1)
    score_std = sqrt(score_variance)
    if score_std == 0:
        return {"error": "The resume scores need to vary for me to look at how they relate to HR screen outcomes."}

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
            return {"error": "The logistic regression could not estimate the uncertainty reliably, so I cannot interpret this result."}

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
    """Build the logistic regression test for resume score and HR screen outcome."""
    score_df = prepare_resume_score_outcome_data(df)
    scores = score_df["Resume Score"].astype(float).tolist()
    outcomes = score_df["HR Screen"].eq("True").astype(int).tolist()
    return logistic_regression_score_test(scores, outcomes)


def build_hr_screen_test_result(df: pd.DataFrame) -> TwoProportionResult:
    """Build the tailored-vs-standard HR screen statistical test result."""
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
    """Test whether LinkedIn has a lower HR screen rate using one-sided Welch's t-test."""
    ats_df = columns(df, ["ATS", "HR Screen"]).copy()
    ats_df["ATS"] = normalize_labels(column(ats_df, "ATS"))
    ats_df["HR Screen"] = normalize_labels(column(ats_df, "HR Screen"))
    ats_df = filtered_copy(ats_df, column(ats_df, "ATS").ne(UNKNOWN_LABEL))
    is_linkedin = column(ats_df, "ATS").str.casefold().eq("linkedin")
    reached_hr_screen = column(ats_df, "HR Screen").eq("True")
    linkedin_total = int(is_linkedin.sum())
    other_total = int((~is_linkedin).sum())
    if linkedin_total == 0 or other_total == 0:
        return {"error": "I need applications submitted through LinkedIn and at least one other known applicant tracking system to make this comparison."}

    linkedin_outcomes = reached_hr_screen.loc[is_linkedin].astype(int)
    other_outcomes = reached_hr_screen.loc[~is_linkedin].astype(int)
    test_result = ttest_ind(linkedin_outcomes, other_outcomes, equal_var=False, alternative="less")
    test_statistic = cast(float, test_result[0])
    test_p_value = cast(float, test_result[1])
    p_value = float(test_p_value)
    if pd.isna(p_value):
        return {"error": "The HR screen outcomes in this selection do not vary enough for the t-test to work."}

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
        self.terminal_days: dict[int, list[float]] = {}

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

    def add_terminal_days(self, df: pd.DataFrame, terminal_column: str) -> None:
        """Collect valid elapsed days for applications ending at each node."""
        for value, group in df.groupby(terminal_column, dropna=False):
            index = self.node_index(terminal_column, str(value))
            days = cast(pd.Series, pd.to_numeric(column(group, "Days to Last Contact"), errors="coerce"))
            valid = days.loc[days.ge(0)].dropna().astype(float).tolist()
            self.terminal_days.setdefault(index, []).extend(valid)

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
        labels = self.labels.copy()
        for index in set(self.targets) - set(self.sources):
            days = self.terminal_days.get(index, [])
            if days and self.labels[index] not in {"Awaiting Next Step", "Did Not Hear Back"}:
                quartiles = pd.Series(days, dtype=float).quantile([0.25, 0.75])
                lower_days = floor(float(quartiles.loc[0.25]))
                upper_days = ceil(float(quartiles.loc[0.75]))
                if lower_days == upper_days:
                    median_days = round(float(pd.Series(days, dtype=float).median()))
                    labels[index] += f" ({median_days} days)"
                else:
                    labels[index] += f" ({lower_days}–{upper_days} days)"


        # Explicit positions let annotations stay right of every node. Plotly
        # otherwise puts labels for the final column on the left automatically.
        stages = {"HR Screen": 1, "Additional Interviews": 2, "Status": 3}
        layers = [0 if key == ALL_APPLICATIONS_LABEL else stages[key.split(": ", 1)[0]]
                  for key in self.node_keys]
        incoming = [0] * len(labels)
        outgoing = [0] * len(labels)
        for source, target, value in zip(self.sources, self.targets, self.values):
            outgoing[source] += value
            incoming[target] += value
        weights = [max(a, b) for a, b in zip(incoming, outgoing)]
        # Keep the continuing interview path at the top in every column,
        # rather than centering each later stage independently.
        groups = [sorted(
            [i for i, layer in enumerate(layers) if layer == stage],
            key=lambda i: (i not in self.sources, -weights[i], self.labels[i]),
        ) for stage in sorted(set(layers))]
        plot_height = 720 - 16 - THEME.outer_padding_px
        gap = 18 / plot_height
        scale = min((1 - gap * (len(group) - 1)) / sum(weights[i] for i in group)
                    for group in groups if sum(weights[i] for i in group)) if self.values else 1
        node_x = [0.01 + 0.98 * layer / max(max(layers), 1) for layer in layers]
        node_y = [0.5] * len(labels)
        for group in groups:
            # Use the same vertical scale and top edge as Plotly's Sankey
            # layout, so links leave and enter at matching heights.
            cursor = 0.0
            for i in group:
                height = weights[i] * scale
                node_y[i] = cursor + height / 2
                cursor += height + gap

        # Fixed node positions do not reorder link attachment slots. Supply
        # links in visual order so upper branches also leave their source first.
        link_order = sorted(range(len(self.values)), key=lambda i: (
            layers[self.sources[i]], node_y[self.sources[i]], node_y[self.targets[i]],
        ))
        # Plotly uses node indices when ordering link attachment slots, even
        # with explicit positions. Match those indices to the visible order.
        node_order = [i for group in groups for i in group]
        node_index = {old: new for new, old in enumerate(node_order)}

        fig = go.Figure(
            data=[
                go.Sankey(
                    arrangement="fixed",
                    domain={"x": [0, 0.85]},
                    node={
                        "sort": "input",
                        "label": [""] * len(labels),
                        "customdata": [sentence_case(labels[i]) for i in node_order],
                        "hovertemplate": "%{customdata}<br>%{value} applications<extra></extra>",
                        "x": [node_x[i] for i in node_order],
                        "y": [node_y[i] for i in node_order],
                        "color": [node_colors[i] for i in node_order],
                        "align": "left",
                        "pad": 18,
                        "thickness": 16,
                        "line": {"color": "rgba(0,0,0,0)", "width": 0},
                    },
                    link={
                        "sort": "input",
                        "source": [node_index[self.sources[i]] for i in link_order],
                        "target": [node_index[self.targets[i]] for i in link_order],
                        "value": [self.values[i] for i in link_order],
                        "color": [link_colors[i] for i in link_order],
                    },
                )
            ]
        )
        for index, (x, y, label) in enumerate(zip(node_x, node_y, labels)):
            is_root = index == 0
            fig.add_annotation(x=x * 0.85, y=1 - y, xref="paper", yref="paper",
                               text=sentence_case(label), showarrow=False,
                               xanchor="right" if is_root else "left", yanchor="middle",
                               xshift=-12 if is_root else 12,
                               align="right" if is_root else "left",
                               font=dict(family=THEME.font, size=THEME.small_size, color=THEME.text))
        fig.update_layout(
            font={"size": THEME.small_size},
            meta={"sankey_root_label_margin": 150, "sankey_label_margin": max(420, ceil(max(map(len, labels)) * THEME.small_size + 80))},
            height=720,
            margin={"l": 20, "r": 20, "t": 60, "b": 20},
        )
        return fig


def build_sankey_figure(df: pd.DataFrame) -> go.Figure:
    """Build the application-flow Sankey chart for the filtered applications."""
    flow_df = clean_flow_values(columns(df, SANKEY_COLUMNS), SANKEY_COLUMNS)
    application_dates = pd.to_datetime(column(df, "Date"), format="%Y.%m.%d", errors="coerce")
    contact_dates = pd.to_datetime(column(df, "Date of Last Contact"), format="%Y.%m.%d", errors="coerce")
    flow_df["Days to Last Contact"] = (contact_dates - application_dates).dt.days
    flow_df, hr_terminal_mask = apply_hr_terminal_labels(flow_df)
    builder = SankeyBuilder()

    # First split outcomes that end at HR Screen from those that continue deeper
    # into the interview process.
    terminal_df = filtered_copy(flow_df, hr_terminal_mask)
    active_df = filtered_copy(flow_df, ~hr_terminal_mask)
    builder.add_terminal_days(terminal_df, "HR Screen")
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
        builder.add_terminal_days(terminal_interview_df, "Additional Interviews")
        builder.add_terminal_days(continuing_interview_df, "Status")
        builder.add_grouped_links(terminal_interview_df, "HR Screen", "Additional Interviews")
        builder.add_grouped_links(continuing_interview_df, "HR Screen", "Additional Interviews")
        builder.add_grouped_links(continuing_interview_df, "Additional Interviews", "Status")

    return builder.figure()



WEEKLY_PROGRESS_ORDER = [
    "Did not hear back", "Not selected", "Declined", "Awaiting next step",
    "HR screen: Unknown", "HR screen", "Additional interviews", "Offer accepted",
]


def prepare_weekly_application_dots(df: pd.DataFrame) -> pd.DataFrame:
    """One dot per filtered application, using the Sankey's workflow rules."""
    flow, terminal_mask = apply_hr_terminal_labels(clean_flow_values(df, SANKEY_COLUMNS))
    palette = SankeyBuilder()
    progress, colors = [], []
    for (_, series), terminal in zip(flow.iterrows(), terminal_mask.tolist()):
        record = series.to_dict()
        if terminal:
            stage, value = "HR Screen", str(record["HR Screen"])
        elif record["Status"] == "Offer Accepted":
            stage, value = "Status", "Offer Accepted"
        elif record["Additional Interviews"] == "True":
            stage, value = "Additional Interviews", "True"
        else:
            stage, value = "HR Screen", str(record["HR Screen"])
        progress.append(sentence_case(palette.node_label(stage, value)))
        colors.append(palette.node_color(f"{stage}: {value}"))
    flow["progress"] = progress
    flow["progress_color"] = colors
    dates = pd.to_datetime(column(flow, "Parsed Date"), errors="coerce")
    flow["week"] = dates.dt.to_period("W-SAT").dt.start_time
    flow["dot_date"] = column(flow, "week") + pd.Timedelta(days=3)
    flow = filtered_copy(flow, dates.notna())
    order = {label: i for i, label in enumerate(WEEKLY_PROGRESS_ORDER)}
    flow["_progress_order"] = column(flow, "progress").map(order).fillna(len(order))
    flow = flow.sort_values(["week", "_progress_order", "Parsed Date"], kind="stable")
    flow["dot_level"] = flow.groupby("week").cumcount() + 1
    flow["weekly_total"] = flow.groupby("week")["progress"].transform("size")
    return flow



def tokyo_trip_overlap(start_date: date, end_date: date) -> tuple[date, date] | None:
    start, end = max(start_date, TOKYO_TRIP_START), min(end_date, TOKYO_TRIP_END)
    return (start, end) if start <= end else None


def build_weekly_application_figure(df: pd.DataFrame, start_date: date, end_date: date) -> go.Figure:
    dots = prepare_weekly_application_dots(df)
    fig = go.Figure()
    labels = column(dots, "progress").unique().tolist()
    ordered = [label for label in WEEKLY_PROGRESS_ORDER if label in labels]
    ordered.extend(sorted(set(labels) - set(ordered)))
    for label in ordered:
        group = filtered_copy(dots, column(dots, "progress").eq(label))
        applied = column(group, "Parsed Date").dt.strftime("%d %b %Y").tolist()
        week_start = column(group, "week").dt.strftime("%d %b %Y").tolist()
        totals = column(group, "weekly_total").astype(int).tolist()
        fig.add_trace(go.Scatter(
            x=column(group, "dot_date").tolist(), y=column(group, "dot_level").tolist(),
            mode="markers", name=label, zorder=2 if label == "Offer accepted" else 1,
            marker=dict(size=THEME.weekly_dot_size * 1.8 if label == "Offer accepted" else THEME.weekly_dot_size,
                        color=column(group, "progress_color").iloc[0],
                        symbol="star" if label == "Offer accepted" else "circle",
                        line=dict(width=0)), cliponaxis=False,
            customdata=list(zip(applied, week_start, totals)),
            hovertemplate="Applied: %{customdata[0]}<br>Week starting: %{customdata[1]}<br>"
                          "Applications that week: %{customdata[2]}<br>"
                          + f"Progress: {label}<extra></extra>",
        ))
    peak = int(column(dots, "weekly_total").max()) if not dots.empty else 0
    if start_date <= WALGREENS_START_DATE <= end_date:
        fig.add_trace(go.Scatter(
            x=[WALGREENS_START_DATE.isoformat()] * 2, y=[0, max(2, peak + 1) * 0.80],
            mode="lines+markers", line=dict(color=THEME.blue, dash="solid", width=THEME.reference_width),
            marker=dict(size=[0, 6], color=THEME.blue, line=dict(width=0)),
            zorder=0, showlegend=False, hoverinfo="skip", name="First work day at Walgreens",
        ))
        fig.add_annotation(x=WALGREENS_START_DATE.isoformat(), y=0.80, yref="paper",
                           text="First work day<br>at Walgreens", showarrow=False,
                           xanchor="center", yanchor="bottom", yshift=6, align="center",
                           font=dict(family=THEME.font, size=THEME.reference_size, color=THEME.text))
    travel_dates = tokyo_trip_overlap(start_date, end_date)
    if travel_dates:
        fig.add_shape(type="rect", xref="x", yref="paper", y0=0, y1=0.80,
                      x0=travel_dates[0].isoformat(), x1=(travel_dates[1] + timedelta(days=1)).isoformat(),
                      fillcolor=rgba(THEME.blue, 0.10), line=dict(width=0), layer="below")
        fig.add_shape(type="line", xref="x", yref="paper", y0=0.80, y1=0.80,
                      x0=travel_dates[0].isoformat(), x1=(travel_dates[1] + timedelta(days=1)).isoformat(),
                      line=dict(color=THEME.blue, width=THEME.reference_width * 2), layer="above")
        travel_start = cast(pd.Timestamp, pd.Timestamp(travel_dates[0]))
        travel_end = cast(pd.Timestamp, pd.Timestamp(travel_dates[1] + timedelta(days=1)))
        travel_center = travel_start + (travel_end - travel_start) / 2
        fig.add_annotation(x=travel_center, xref="x", y=0.80, yref="paper",
                           text="Travel", showarrow=False,
                           xanchor="center", yanchor="bottom", yshift=6, align="center",
                           font=dict(family=THEME.font, size=THEME.reference_size, color=THEME.text))
    first_week = cast(pd.Timestamp, pd.Timestamp(start_date)).to_period("W-SAT").start_time
    last_week = cast(pd.Timestamp, pd.Timestamp(end_date)).to_period("W-SAT").start_time
    fig.update_xaxes(type="date", range=[first_week, last_week + pd.Timedelta(days=7)],
                     tickformat="%d %b", nticks=12, title="Application week", showgrid=False)
    fig.update_yaxes(range=[0, max(2, peak + 1)], dtick=max(1, ceil(peak / 6)),
                     tickformat=",d", title=None, showgrid=True)
    tick_step = max(1, ceil(peak / 6))
    largest_tick = floor(max(2, peak + 1) / tick_step) * tick_step
    tick_label_width = len(str(largest_tick)) * THEME.small_size * 0.6 + 3
    fig.add_annotation(x=0, y=1, xref="paper", yref="paper", text="Applications",
                       xanchor="left", yanchor="bottom", xshift=-tick_label_width, yshift=8,
                       textangle=0, showarrow=False,
                       font=dict(family=THEME.font, size=THEME.small_size, color=THEME.text))
    fig.update_layout(height=max(360, peak * 9 + 150), meta=dict(weekly_application_chart=True),
                      legend=dict(orientation="h", y=-0.25, yanchor="top", x=0, xanchor="left"),
                      hovermode="closest")
    return fig

def hr_screen_rate_axis_maximum(values: list[float]) -> float:
    """Start at 30%; expand in 5-percentage-point steps when a bar exceeds it."""
    highest = max((value for value in values if isfinite(value)), default=0.0)
    if highest <= 0.30:
        return 0.30
    return min(1.0, ceil(highest * 1.05 / 0.05) * 0.05)


def prepare_hr_screen_rate_figures(
    ats_df: pd.DataFrame, flavor_df: pd.DataFrame,
    extra_rates: list[float] | None = None,
) -> tuple[go.Figure, go.Figure, go.Figure]:
    """Choose one shared rate scale from all charts after the current filters."""
    resume_figure = build_resume_hr_screen_figure(ats_df)
    flavor_figure = build_resume_flavor_effectiveness_figure(flavor_df)
    ats_figure = build_ats_hr_screen_rate_figure(ats_df)
    values = list(extra_rates or [])
    for figure in [resume_figure, flavor_figure, ats_figure]:
        for trace in cast(tuple[BaseTraceType, ...], figure.data):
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
    Build a bar chart comparing HR screen rates by resume type.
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
                "%{x}<br>HR screen rate: %{y:.1%}<br>"
                "HR screens: %{customdata[0]:,}/%{customdata[1]:,}<extra></extra>"
            ),
        )
    )

    fig.update_layout(
        title="HR screen Rate by Resume Type",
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
    st.subheader(sentence_case("Resume Scores: LinkedIn vs. Other Applicant Tracking Systems"))
    score_df = prepare_ats_resume_scores(filtered_df)
    st.caption(
        'Here, I compare the resume scores for applications submitted through LinkedIn with those submitted '
        'through all other known applicant tracking systems. The comparison follows the filters above. I '
        'leave out applications where the score is missing or is not a finite number, or where the applicant '
        'tracking system is unknown.'
    )
    if score_df.empty:
        st.info(
            'There are no usable resume scores with a known applicant tracking system in this selection.'
        )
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
            hovertemplate="%{x}<br>Resume score: %{y}<extra></extra>",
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
    comparison_table["ATS Group"] = comparison_table["ATS Group"].map(sentence_case)
    comparison_table = comparison_table.rename(columns=sentence_case)
    table_html = comparison_table.to_html(
        index=False, escape=True, border=0, na_rep="-",
        table_id="ats-score-comparison",
        formatters={"Mean score": "{:.1f}".format, "Median score": "{:g}".format},
    )
    st.html(
        table_html
    )

    linkedin, others = groups["LinkedIn"], groups["Other Applicant Tracking Systems"]
    if min(len(linkedin), len(others)) < 2:
        st.info(
            'I need at least two applications with resume scores in each group to make this comparison.'
        )
        return
    if linkedin.var() == 0 and others.var() == 0:
        st.info(
            'There needs to be some variation in the scores in at least one group for this test to work.'
        )
        return

    result = ttest_ind(linkedin, others, equal_var=False, alternative="two-sided")
    statistic = cast(float, result[0])
    p_value = cast(float, result[1])
    if not (pd.notna(statistic) and pd.notna(p_value)):
        st.info(
            'The test could not produce a usable result for these scores, so I cannot draw a conclusion from it.'
        )
        return
    metrics = st.columns(3)
    render_test_metric(metrics[0], sentence_case("Mean resume score difference"), f"{linkedin.mean() - others.mean():+.2f} points",
                       "I subtract the mean score for the other applicant tracking systems from the LinkedIn mean. The difference is in resume score points, not percentage points.")
    render_test_metric(metrics[1], sentence_case("Welch t-statistic"), f"{statistic:.3f}")
    render_test_metric(metrics[2], sentence_case("p-value (two-sided)"), format_test_p_value(p_value))
    st.caption(
        'I use a two-sided Welch independent-samples t-test to look for a difference in mean resume scores '
        'between the two groups. The starting assumption is that their population means are equal, and the '
        'test allows the groups to have different variances. Applications are treated as independent '
        'observations. A difference here would not, by itself, show that the applicant tracking system caused '
        'it.'
    )
    if p_value < 0.05:
        direction = "higher" if linkedin.mean() > others.mean() else "lower"
        render_test_result(f"✅ The results suggest that LinkedIn's mean resume score is {direction} than other ATS (α = 0.05).")
    else:
        render_test_result("⛔ I do not find enough evidence to conclude that mean resume scores differ between LinkedIn and the other applicant tracking systems (α = 0.05).")


def render_ats_application_chart(filtered_df: pd.DataFrame, rate_figure: go.Figure | None = None) -> None:
    """Render the ATS application chart and identify systems grouped as Other."""
    _, grouped_names = prepare_ats_application_counts(filtered_df)
    count_column, mix_column = st.columns(2)
    with count_column:
        render_chart(build_ats_application_figure(filtered_df), width="stretch")
    with mix_column:
        render_chart(rate_figure if rate_figure is not None else build_ats_hr_screen_rate_figure(filtered_df), width="stretch")
    if grouped_names:
        st.caption("I have grouped systems with five or fewer applications under other: " + ", ".join(grouped_names))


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
    container.metric(label, value, help=help_text, height=THEME.metric_card_height)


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
    delta_color = st.get_option(f"theme.{direction}TextColor") or (THEME.positive_text if delta >= 0 else THEME.negative_text)
    delta_background = st.get_option(f"theme.{direction}BackgroundColor") or (THEME.positive_background if delta >= 0 else THEME.negative_background)
    delta_arrow = "↑" if delta >= 0 else "↓"
    container.markdown(
        f"""
        <div class="chart-ratio-card">
            <div class="chart-ratio-label">{label}</div>
            <div class="chart-ratio-value">
                {successes:,}/{total:,}
                <span class="chart-ratio-rate">({rate:.1%})</span>
            </div>
            <span class="chart-ratio-delta" style="color: {delta_color}; background: {delta_background};">
                {delta_arrow} {abs(delta) * 100:.1f} pp
            </span>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_linkedin_hr_screen_test(filtered_df: pd.DataFrame) -> None:
    """Render the LinkedIn-versus-other-ATS HR screen rate comparison."""
    result = build_linkedin_hr_screen_test_result(filtered_df)
    st.subheader(sentence_case("LinkedIn vs. Other Applicant Tracking Systems"))
    if "error" in result:
        st.info(result["error"])
        return

    difference_points = result["rate_difference"] * 100
    comparison_order = "I subtract the HR screen rate for the other applicant tracking systems from the LinkedIn rate. The difference is in percentage points (pp)."
    overall_rate = (result["tailored_successes"] + result["standard_successes"]) / (
        result["tailored_total"] + result["standard_total"]
    )
    linkedin_vs_overall = result["tailored_rate"] - overall_rate
    other_vs_overall = result["standard_rate"] - overall_rate
    metric_columns = st.columns(4)
    render_ratio_rate_metric(
        metric_columns[0],
        sentence_case("HR screens · LinkedIn"),
        result["tailored_successes"],
        result["tailored_total"],
        result["tailored_rate"],
        linkedin_vs_overall,
    )
    render_ratio_rate_metric(
        metric_columns[1],
        sentence_case("HR screens · Other ATS"),
        result["standard_successes"],
        result["standard_total"],
        result["standard_rate"],
        other_vs_overall,
    )
    render_test_metric(metric_columns[2], sentence_case("HR screen rate difference"), f"{difference_points:+.1f} pp",
                       comparison_order)
    render_test_metric(metric_columns[3], sentence_case("p-value (one-sided)"), format_test_p_value(result["p_value"]))

    st.caption(
        f'The counts show how many applications led to an HR screen out of the total in each group. The '
        f"percentage is the group's HR screen rate. The colored pills compare that rate with the combined rate "
        f'of {overall_rate:.1%}; the difference is shown in percentage points (pp).'
    )
    st.caption(
        'I use a one-sided Welch independent-samples t-test to see whether applications submitted through '
        'LinkedIn have a lower HR screen rate than applications submitted through the other known applicant '
        'tracking systems. Each application is recorded as either having reached an HR screen or not. The '
        "starting assumption is that LinkedIn's rate is at least as high as the rate for the other systems."
    )
    if result["p_value"] < 0.05:
        render_test_result("✅ The results support a lower HR screen rate for LinkedIn than for the other applicant tracking systems (α = 0.05).")
    else:
        render_test_result(
            "⛔ I do not find enough evidence that LinkedIn has a lower HR screen rate "
            "than other ATS (α = 0.05)."
        )


def build_resume_flavor_effectiveness_figure(df: pd.DataFrame) -> go.Figure:
    """Build a bar chart of HR screen rate by resume flavor."""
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
                    "%{x}<br>HR screen rate: %{y:.1%}<br>"
                    "HR screens: %{customdata[0]:,}<br>Applications: %{customdata[1]:,}<extra></extra>"
                ),
            )
        ]
    )
    fig.update_layout(
        title="Resume Flavor Effectiveness by HR screen Rate",
        yaxis={"title": "HR Screen rate", "tickformat": ".0%", "range": [0, hr_screen_rate_axis_maximum(column(effectiveness, "hr_screen_rate").fillna(0).astype(float).tolist())], "dtick": 0.05},
        xaxis={"title": None},
        height=420,
        margin={"l": 20, "r": 20, "t": 60, "b": 20},
    )
    return fig


def build_resume_score_hr_screen_box_figure(df: pd.DataFrame) -> go.Figure:
    """Build a box plot comparing resume scores by HR screen result."""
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
                name={"False": "None", "True": "HR screen"}[hr_screen],
                y=hr_scores,
                boxpoints="all",
                jitter=0.25,
                pointpos=0,
                marker={"size": 5, "opacity": 0.55},
                line={"color": line_color},
                fillcolor=fill_color,
                hovertemplate="HR screen: %{x}<br>Resume score: %{y}<extra></extra>",
            )
        )

    fig.update_layout(
        title="Resume score by HR screen outcome",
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
            sentence_case("📅 Date range"),
            value=(min_date, max_date),
            min_value=min_date,
            max_value=max_date,
        )
        resume_type_filter = st.radio(sentence_case("✂️ Resume Tailoring"), RESUME_FILTERS, format_func=sentence_case)

        referral_options = sorted(column(chart_df, "Referral Filter").unique())
        cover_letter_options = sorted(column(chart_df, "Cover Letter Filter").unique())
        with st.container(key="referral_toggle_row", horizontal=True, gap="xsmall", vertical_alignment="center"):
            st.markdown("🤝", width="content")
            referral_only = st.toggle(
                "Referral", value=False, key="filter_referral_only",
                help="Turn this on to include only applications with a referral. Leave it off to include all applications.",
            )
        referral_filter = [option for option in referral_options if option.casefold() == "true"] if referral_only else referral_options
        with st.container(key="cover_letter_toggle_row", horizontal=True, gap="xsmall", vertical_alignment="center"):
            st.markdown("📄", width="content")
            cover_letter_only = st.toggle(
                "Cover letter", value=False, key="filter_cover_letter_only",
                help="Turn this on to include only applications with a cover letter. Leave it off to include all applications.",
            )
        cover_letter_filter = [option for option in cover_letter_options if option.casefold() == "true"] if cover_letter_only else cover_letter_options

    with st.sidebar, st.container(key="sidebar_author"):
        st.divider()
        st.caption(
            "Created by Kenneth A Jensen  \n"
            "[Website](https://kajensen.io) \u00b7 "
            "[GitHub](https://github.com/kennethajensen/Job-Search)"
        )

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
    metric_columns[0].metric(sentence_case("Applications"), f"{len(filtered_df):,}")
    metric_columns[1].metric(
        sentence_case("Avg. Applications per Week"),
        f"{average_applications_per_week(filtered_df, start_date, end_date):,.1f}",
    )
    metric_columns[2].metric(sentence_case("Companies"), f"{filtered_df['Company'].nunique():,}")
    metric_columns[3].metric(sentence_case("Tailored Resume"), f"{tailored_resume_mask(filtered_df).sum():,}")
    metric_columns[4].metric(sentence_case("Standard Resume"), f"{(~tailored_resume_mask(filtered_df)).sum():,}")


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
    trailing_columns = ["Posting Role archetype", "Posting Title level", RESUME_FLAVOR_COLUMN]
    column_names = filtered_df.columns.tolist()
    if "Case or Test" in column_names:
        cutoff = column_names.index("Case or Test")
        visible_columns = column_names[:cutoff + 1]
    else:
        base_columns = {"Date", "Company", "Position Name", "ATS", "Resume Score", "Status",
                        "Tailored Resume", "Cover Letter", "Referral", "HR Screen", "Additional Interviews"}
        visible_columns = [name for name in column_names if name in base_columns]
    visible_columns += [name for name in trailing_columns if name in column_names and name not in visible_columns]
    display_df = columns(filtered_df, visible_columns).drop(columns=hidden_columns, errors="ignore").copy()
    company_codes, _ = pd.factorize(display_df["Company"])
    display_df["Company"] = [
        f"Company {code + 1}" if code >= 0 else UNKNOWN_LABEL
        for code in company_codes
    ]
    for display_column in display_df.columns:
        if display_column == "Status" or display_column.endswith(("classification", "Role archetype", "Title level")):
            display_df[display_column] = column(display_df, display_column).map(
                lambda value: sentence_case(value) if isinstance(value, str) else value
            )
    st.dataframe(
        display_df.sort_values(
            "Date",
            ascending=False,
        ).rename(columns=sentence_case),
        width="stretch",
        hide_index=True,
    )


def render_hr_screen_test(filtered_df: pd.DataFrame) -> None:
    """Render the statistical test comparing HR screen rates by resume type."""
    result = build_hr_screen_test_result(filtered_df)
    # st.subheader("Tailored Resume HR Screen Test")

    if "error" in result:
        st.info(result["error"])
        return

    difference_points = result["rate_difference"] * 100
    comparison_order = "I subtract the standard-resume HR screen rate from the tailored-resume rate. The difference is in percentage points (pp)."
    overall_rate = (result["tailored_successes"] + result["standard_successes"]) / (
        result["tailored_total"] + result["standard_total"]
    )
    tailored_vs_overall = result["tailored_rate"] - overall_rate
    standard_vs_overall = result["standard_rate"] - overall_rate

    metric_columns = st.columns(4)
    render_ratio_rate_metric(metric_columns[0], sentence_case("HR screens · Standard resume"),
                             result["standard_successes"], result["standard_total"],
                             result["standard_rate"], standard_vs_overall)
    render_ratio_rate_metric(metric_columns[1], sentence_case("HR screens · Tailored resume"),
                             result["tailored_successes"], result["tailored_total"],
                             result["tailored_rate"], tailored_vs_overall)
    render_test_metric(metric_columns[2], sentence_case("HR screen rate difference"), f"{difference_points:+.1f} pp",
                       comparison_order)
    render_test_metric(metric_columns[3], sentence_case("p-value (one-sided)"), format_test_p_value(result["p_value"]))

    st.caption(
        f'The counts show how many applications led to an HR screen out of the total in each group. The '
        f"percentage is the group's HR screen rate. The colored pills compare that rate with the combined rate "
        f'of {overall_rate:.1%}; the difference is shown in percentage points (pp).'
    )

    # The alternative hypothesis matches the dashboard question: tailored
    # resumes are more likely to produce an HR screen than standard resumes.
    st.caption(
        'I use a one-sided two-proportion z-test to see whether tailoring my resume is associated with a '
        'higher HR screen rate. The starting assumption is that tailored resumes do not have a higher rate '
        'than standard resumes. This comparison can tell me whether there is evidence of a difference, but it '
        'cannot establish that tailoring the resume caused it.'
    )

    if result["p_value"] < 0.05 and result["rate_difference"] > 0:
        render_test_result("✅ The results support a higher HR screen rate for tailored resumes than for standard resumes (α = 0.05).")
    else:
        render_test_result("⛔ I do not find enough evidence that tailored resumes have a higher HR screen rate than standard resumes (α = 0.05).")


def render_resume_flavor_effectiveness(filtered_df: pd.DataFrame, rate_figure: go.Figure | None = None) -> None:
    """Render the HR screen effectiveness chart for each resume flavor."""
    st.subheader(sentence_case("Resume Flavor Effectiveness"))
    st.write(
        'I have used a few different versions, or flavors, of my resume during this job search. To compare '
        'them, I assign each application the flavor I was using at the time, based on its application date.'
    )
    st.markdown("""
        - [*Legacy*](https://1drv.ms/b/c/3917826facbdd544/IQDgIh7nNdAuQpyRr38lX3TCAcXzEb_dmNXHKtkQc7i5BJc?e=CdB6TC) is the older, three-page resume I had been updating as I gained more experience. I used it through February 14, 2026.
        - [*Jobhelpers*](https://1drv.ms/b/c/3917826facbdd544/IQBE1b2sb4IXIIA5yh0AAAAAAaUd7wlV7MwF2-PL5cTrBWs?e=iEpDGU) is the version I had prepared by a commercial service. I used it from February 15 through May 19, 2026.
        - [*RiseSmart*](https://kajensen.io/resume) is the version I developed with the Randstadt RiseSmart outplacement service and have used since May 20, 2026. This is also the only version I have consistently tailored for each application.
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
    comparison_order = "I subtract the Jobhelpers HR screen rate from the RiseSmart rate. The difference is in percentage points (pp)."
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
    render_test_metric(metric_columns[2], sentence_case("HR screen rate difference"), f"{difference_points:+.1f} pp",
                       comparison_order)
    render_test_metric(metric_columns[3], sentence_case("p-value (one-sided)"), format_test_p_value(result["p_value"]))

    st.caption(
        f'The counts show how many applications led to an HR screen out of the total in each group. The '
        f"percentage is the group's HR screen rate. The colored pills compare that rate with the combined rate "
        f'of {overall_rate:.1%}; the difference is shown in percentage points (pp).'
    )
    st.caption(
        'I use a one-sided two-proportion z-test to see whether the RiseSmart resume has a higher HR screen '
        'rate than the Jobhelpers resume. The starting assumption is that its rate is no higher. Since I used '
        'the two resumes during different periods, a difference could also reflect changes in the jobs I '
        'applied for or in the market.'
    )

    if result["p_value"] < 0.05 and result["rate_difference"] > 0:
        render_test_result("✅ The results support a higher HR screen rate for RiseSmart than for Jobhelpers (α = 0.05).")
    else:
        render_test_result("⛔ I do not find enough evidence that RiseSmart has a higher HR screen rate than Jobhelpers (α = 0.05).")


def render_resume_score_hr_screen_test(filtered_df: pd.DataFrame) -> None:
    """Render the logistic regression test for resume score and HR screen outcome."""
    result = build_resume_score_hr_screen_test_result(filtered_df)
    # st.subheader("Resume Score HR Screen Test")

    if "error" in result:
        st.info(result["error"])
        return

    metric_columns = st.columns(4)
    render_test_metric(metric_columns[0], sentence_case("Scored applications"), f"{result['sample_size']:,}")
    render_test_metric(metric_columns[1], sentence_case("HR screens"), f"{result['successes']:,}")
    render_test_metric(metric_columns[2], sentence_case("Odds ratio per score point"), f"{result['odds_ratio']:.3f}",
                       "This shows how the estimated odds of an HR screen change when the resume score increases by one point. A value of 1 means no association.")
    render_test_metric(metric_columns[3], sentence_case("p-value (two-sided)"), format_test_p_value(result["p_value"]))

    st.caption(
        'I use logistic regression to look at whether resume scores are associated with reaching an HR '
        'screen. The odds ratio shows how the estimated odds change when the score increases by one point. A '
        'value above 1 means higher odds, a value below 1 means lower odds, and a value of 1 means no '
        'association. This does not tell me that changing the score would cause a change in the outcome.'
    )

    if result["p_value"] < 0.05:
        direction = "higher" if result["odds_ratio"] > 1 else "lower"
        render_test_result(
            f"✅ The results suggest that higher resume scores are associated with {direction} HR screen odds (α = 0.05)."
        )
    else:
        render_test_result("⛔ I do not find enough evidence of an association between resume score and HR screen odds (α = 0.05).")


def validate_input(applications: pd.DataFrame) -> None:
    """Stop the app with a helpful message if the CSV is missing required columns."""
    missing_columns = [column for column in REQUIRED_COLUMNS if column not in applications.columns]
    if missing_columns:
        st.error(f"Missing columns in CSV: {missing_columns}")
        st.stop()



@st.cache_data(max_entries=32)
def cached_role_rate_tests(summary: pd.DataFrame) -> RoleRateTests:
    """Recompute tests when the filtered role counts change."""
    return test_role_screen_rates(summary)


def render_role_share_chart(data: ChartData, *, screen_rate: bool,
                            rate_axis_maximum: float) -> None:
    summary = data.summary.loc[data.bar_order]
    field = "screen_pct" if screen_rate else "application_pct"
    values = (np.asarray(summary[field], dtype=float) / 100).tolist()
    maximum = rate_axis_maximum if screen_rate else max(
        0.35, min(1.0, ceil(max(values) * 1.05 / 0.05) * 0.05))
    hover = [f"{role}<br>{value:.1%}<br>HR screens: {int(row['screens'])}/{int(row['applications'])}"
             if screen_rate else f"{role}<br>{value:.1%}<br>Applications: {int(row['applications'])}"
             for (role, row), value in zip(summary.iterrows(), values)]
    render_chart(build_ats_role_style_figure(
        "HR screen rate by role" if screen_rate else "Job applications by role",
        summary.index.tolist(), values, [f"{value:.1%}" for value in values], hover,
        maximum, show_zero_rates=screen_rate,
    ), width="stretch")


def render_stage_flow_charts(figure: go.Figure, *, key_prefix: str) -> None:
    st.caption("Here, I show where the applications went next. Each percentage is based on the number of applications that reached that stage.")
    for index, stage in enumerate(build_stage_flow_figures(figure)):
        render_chart(stage, width="stretch", key=f"{key_prefix}_flow_stage_{index}")


def build_role_test_figure(tests: RoleRateTests, maximum: float) -> go.Figure:
    rates = tests.rates.sort_values("rate", kind="stable")
    fig = go.Figure()
    for row, (role, series) in enumerate(rates.iterrows()):
        record = series.to_dict()
        bar_half_height = THEME.rate_point_size / 2
        fig.add_shape(type="rect", x0=0, x1=maximum,
                      y0=-bar_half_height, y1=bar_half_height,
                      ysizemode="pixel", yanchor=row, yref="y",
                      fillcolor=THEME.track, line=dict(width=0), layer="below")
        if record["applications"] >= 5:
            fig.add_shape(type="rect", x0=record["ci_low"], x1=record["ci_high"],
                          y0=-bar_half_height, y1=bar_half_height,
                          ysizemode="pixel", yanchor=row, yref="y",
                          fillcolor=rgba(THEME.blue, 0.45), line=dict(width=0), layer="below")
            # Invisible line retains confidence-interval hover information.
            fig.add_trace(go.Scatter(
                x=[record["ci_low"], record["ci_high"]], y=[row, row], mode="lines",
                line=dict(color="rgba(0,0,0,0)", width=THEME.rate_point_size), cliponaxis=False,
                hovertemplate=f"{role}<br>95% Wilson CI: {record['ci_low']:.1%}–{record['ci_high']:.1%}<extra></extra>",
                showlegend=False,
            ))
        else:
            fig.add_annotation(x=maximum, y=row, xanchor="right", xshift=-8, yanchor="middle",
                               text="Not enough data", showarrow=False,
                               font=dict(size=THEME.reference_size, color=THEME.text))
        fig.add_trace(go.Scatter(
            x=[record["rate"]], y=[row], mode="markers",
            marker=dict(size=THEME.rate_point_size, color=THEME.blue, line=dict(width=0)), cliponaxis=False,
            hovertemplate=f"{role}<br>HR screen rate: {record['rate']:.1%}<br>"
                          f"{int(record['screens'])}/{int(record['applications'])} applications<extra></extra>",
            showlegend=False,
        ))
        add_plotly_value_box(fig, f"{record['rate']:.1%}", row)
    fig.add_vline(x=tests.overall_rate, line_color=THEME.text, line_dash="dash", line_width=THEME.reference_width)
    fig.add_annotation(x=tests.overall_rate, y=0, yref="paper", showarrow=False,
                       text=f"Overall: {tests.overall_rate:.1%}",
                       xanchor="left", xshift=6, yanchor="bottom",
                       font=dict(size=THEME.reference_size, color=THEME.text))
    fig.update_layout(height=max(280, len(rates) * 34 + 110),
                      meta=dict(role_test_chart=True), showlegend=False)
    fig.update_xaxes(range=[0, maximum], tickformat=".0%", dtick=0.05, side="top", showgrid=False)
    fig.update_yaxes(tickvals=list(range(len(rates))), ticktext=rates.index.tolist(),
                     range=[-0.6, len(rates) - 0.4], showgrid=False,
                     ticklabelstandoff=THEME.category_label_gap)
    return fig


def build_role_median_figure(data: ChartData, maximum: float) -> go.Figure:
    summary = data.summary
    overall = data.overall_screen_rate / 100
    scores = np.asarray(data.processed["resume_score"].dropna(), dtype=float)
    fig = go.Figure()
    unique, counts = np.unique(scores, return_counts=True)
    dot_x, dot_y = [], []
    # Spread repeated scores symmetrically around the overall HR screen rate.
    spacing = maximum / 120
    for score, count in zip(unique, counts):
        dot_x.extend([float(score)] * int(count))
        dot_y.extend((overall + (np.arange(count) - (count - 1) / 2) * spacing).tolist())
    fig.add_trace(go.Scatter(x=dot_x, y=dot_y, mode="markers", zorder=1,
                            marker=dict(size=6, color=THEME.gray_dot, opacity=0.65, line=dict(width=0)),
                            hovertemplate="Resume score: %{x}<extra>Individual application</extra>",
                            showlegend=False))
    for number, (role, series) in enumerate(summary.iterrows(), 1):
        record = series.to_dict()
        if not pd.notna(record["median_score"]):
            continue
        rate = float(record["screen_pct"]) / 100
        color = THEME.bright_blue if rate > overall else THEME.blue
        fig.add_trace(go.Scatter(
            x=[record["median_score"]], y=[rate], mode="markers+text", text=[str(number)], zorder=2,
            textposition="middle center", textfont=dict(color=THEME.box, size=THEME.number_size),
            marker=dict(size=22, color=color, line=dict(width=0)), cliponaxis=False,
            name=f"{number}. {role}",
            hovertemplate=f"{role}<br>Median resume score: {record['median_score']:g}<br>"
                          f"HR screen rate: {rate:.1%}<extra></extra>",
        ))
    median = float(np.median(scores))
    fig.add_vline(x=median, line_color=THEME.text, line_dash="dash",
                  line_width=THEME.reference_width, layer="below")
    fig.add_hline(y=overall, line_color=THEME.text, line_dash="dash",
                  line_width=THEME.reference_width, layer="below")
    fig.add_annotation(x=median, y=1, yref="paper", text=f"Overall median score: {median:g}",
                       xanchor="right", yanchor="top", xshift=-6, showarrow=False,
                       font=dict(size=THEME.reference_size, color=THEME.text))
    fig.add_annotation(x=1, xref="paper", y=overall, text=f"Overall HR screen rate: {overall:.1%}",
                       textangle=-90, xanchor="right", yanchor="top", yshift=-6, showarrow=False,
                       font=dict(size=THEME.reference_size, color=THEME.text))
    lower = floor((float(scores.min()) - 1) / 5) * 5
    upper = ceil((float(scores.max()) + 1) / 5) * 5
    fig.update_xaxes(range=[lower, upper], dtick=5, title="Median resume score")
    # Fit the observed rates and score dots; confidence intervals in the test
    # chart need a wider scale than this scatterplot does.
    highest_rate = float(np.asarray(summary["screen_pct"], dtype=float).max()) / 100
    plotted_top = max(highest_rate, max(dot_y), overall)
    rate_step = 0.05 if plotted_top >= 0.10 else 0.01
    scatter_maximum = max(rate_step, ceil((plotted_top * 1.08) / rate_step) * rate_step)
    # Leave room below zero for the full numbered marker, without negative rate ticks.
    lower_rate = min(-scatter_maximum * 0.04, min(dot_y) - spacing)
    fig.update_yaxes(range=[lower_rate, scatter_maximum],
                     tickvals=np.arange(0, scatter_maximum + 0.001, rate_step).tolist(),
                     tickformat=".0%", title="HR screen rate")
    fig.update_layout(height=580, meta=dict(role_median_chart=True),
                      legend=dict(y=1, yanchor="top", x=1.04, xanchor="left", title_text=""))
    return fig



@st.cache_data(max_entries=32)
def cached_role_score_association(summary: pd.DataFrame) -> RoleScoreAssociation:
    return test_role_score_association(summary)


def render_role_score_association(summary: pd.DataFrame) -> None:
    result = cached_role_score_association(summary)
    st.markdown("**Spearman rank correlation permutation test**")
    if result.p_value is None or result.rho is None:
        st.info(result.unavailable_reason or "There is not enough data to test this relationship.")
        return
    metrics = st.columns(4)
    render_test_metric(metrics[0], "Roles", f"{result.n_roles:,}")
    render_test_metric(metrics[1], "Permutations", f"{result.n_permutations:,}")
    render_test_metric(metrics[2], "Spearman's ρ", f"{result.rho:.3f}",
                       "A positive value means roles with higher median resume scores tend to have higher HR screen rates. "
                       "A negative value means the relationship goes the other way. The value ranges from −1 to 1.")
    render_test_metric(metrics[3], "p-value (one-sided)", format_test_p_value(result.p_value))
    st.caption(
        f"I use Spearman rank correlation to see whether the {result.n_roles} roles with recorded median scores "
        "tend to have higher HR screen rates as their median score increases. This compares their rankings, "
        "so it does not require a straight-line relationship. The starting assumption is that the two measures "
        "are independent, and the one-sided test looks for a positive association."
    )
    if result.exact:
        st.caption(
            f"With this few roles, I can check every possible pairing of the score and rate rankings: "
            f"{result.n_permutations:,} permutations. Tied values keep their average ranks."
        )
    else:
        st.caption(
            f"I estimate the p-value using {result.n_permutations:,} random pairings of the score and rate rankings. "
            "The random seed is fixed so the same selection gives the same result. Tied values keep their average ranks."
        )
    if result.p_value < 0.05 and result.rho > 0:
        render_test_result(
            "✅ The results suggest that roles with higher median resume scores tend to have higher HR screen rates (α = 0.05)."
        )
    else:
        render_test_result(
            "⛔ I do not find enough evidence that roles with higher median resume scores tend to have higher HR screen rates (α = 0.05)."
        )
    st.caption(
        "Each role contributes one point, regardless of how many applications it has. This is a comparison of roles, "
        "not individual applications, and it does not account for the uncertainty in each role's median score or HR screen rate. "
        "A result here would not establish that increasing a resume score would cause more HR screens."
    )

def render_job_role_archetypes(data: ChartData | None, tests: RoleRateTests | None,
                               maximum: float) -> None:
    if data is None or tests is None:
        st.info(
            'None of the applications in this selection have an assigned job role, so there is nothing to compare '
            'here yet.'
        )
        return
    st.caption(
        f'With the current filters, {len(data.processed):,} of the {len(data.applications):,} applications '
        f'have an assigned job role. I can only categorize a role when I have a saved job description, so the '
        f'unassigned applications are left out of the comparisons below. A missing resume score does not '
        f'remove an application from the HR screen rates, although it cannot contribute to the median score.'
    )
    applications_column, hr_screen_column = st.columns(2, gap="small")
    with applications_column:
        render_role_share_chart(data, screen_rate=False, rate_axis_maximum=maximum)
        st.caption(
            'This shows how my applications are distributed across the assigned job roles, starting with the role '
            'I applied for most often.'
        )
    with hr_screen_column:
        render_role_share_chart(data, screen_rate=True, rate_axis_maximum=maximum)
        st.caption(
            'For each role, this shows the percentage of applications that led to an HR screen. The denominator '
            'is the number of applications for that role.'
        )

    st.subheader("Do HR screen rates differ by role?")
    st.caption(
        'The dots show the HR screen rates I observed, while the bars show the 95% Wilson confidence '
        'intervals. A longer bar means there is more uncertainty about the rate. For roles with fewer than '
        'five applications, I keep the dot but leave out the interval and mark it as not enough data.'
    )
    render_chart(build_role_test_figure(tests, maximum), width="stretch")
    if tests.p_value is None:
        st.info(tests.unavailable_reason or "There is not enough data in this selection to run the overall test.")
    else:
        st.markdown("**Monte Carlo Pearson chi-square test**")
        metrics = st.columns(3)
        render_test_metric(metrics[0], "p-value (two-sided)", format_test_p_value(tests.p_value))
        render_test_metric(metrics[1], "Pearson chi-square statistic", f"{tests.statistic:.3f}")
        render_test_metric(metrics[2], "Cramer's V", f"{tests.cramers_v:.3f}", "This describes the strength of the association. A value of zero means no association.")
        st.caption(
            f'I use {tests.n_simulations:,} simulations to compare the roles while keeping the number of '
            f'applications for each role and the total number of HR screens fixed. The starting assumption is that '
            f'role and HR screen outcome are independent. The test looks for evidence that at least one role has a '
            f'different rate.'
        )
        if tests.p_value < 0.05:
            render_test_result("✅ The results suggest that HR screen rates differ across job roles (α = 0.05).")
        else:
            render_test_result("⛔ I do not find enough evidence to conclude that HR screen rates differ across job roles (α = 0.05).")
    pairs = tests.pairwise
    significant = pairs.loc[pairs["significant_0.05"]]
    st.markdown("**Pairwise Fisher exact tests with Holm correction**")
    if pairs.empty:
        st.info(
            'I need applications in at least two job roles to compare one role with another.'
        )
    elif significant.empty:
        render_test_result("⛔ After Holm correction, none of the role pairs show a statistically significant difference in HR screen rates (α = 0.05).")
    else:
        render_test_result("✅ At least one pair of roles still shows a statistically significant difference in HR screen rates after Holm correction (α = 0.05).")
        for _, pair in significant.iterrows():
            higher, lower = (pair["role_a"], pair["role_b"]) if pair["difference_pp"] > 0 else (pair["role_b"], pair["role_a"])
            st.write(
                f"{higher} has a higher observed rate than {lower} by {abs(pair['difference_pp']):.1f} percentage "
                f"points (Holm-adjusted p = {pair['p_holm']:.4f})."
            )
    st.caption(
        'The overall test does not tell me which roles differ, so I also compare every pair using two-sided '
        'Fisher exact tests. I apply Holm correction because making many comparisons increases the chance of '
        'finding a difference by chance. A result that is not significant does not mean the rates are equal, '
        'and these comparisons cannot establish that the role itself caused a difference.'
    )
    if not pairs.empty:
        with st.expander("Pairwise test details"):
            table = pairs[["role_a", "role_b", "difference_pp", "p_raw", "p_holm"]].copy()
            table.columns = ["Role A", "Role B", "Difference (pp)", "Unadjusted p-value", "Holm-adjusted p-value"]
            st.dataframe(table, hide_index=True, width="stretch")

    st.subheader("Do roles with higher median resume scores have higher HR screen rates?")
    st.caption(
        'The gray dots show the individual resume scores, stacked around the overall HR screen rate so that '
        "repeated scores are easier to see. The numbered dots show each role's median score and HR screen "
        'rate. Roles with rates above the overall rate are shown in bright blue, and the numbers follow the '
        'application-count order above. The reference lines mark the overall median score and HR screen rate.'
    )
    if not bool(data.processed["resume_score"].notna().any()):
        st.info(
            'There are no resume scores for the assigned roles in this selection, so I cannot compare their '
            'median scores.'
        )
    else:
        render_chart(build_role_median_figure(data, maximum), width="stretch")
        missing = data.summary.index[column(data.summary, "scored").eq(0)].tolist()
        if missing:
            st.caption("I have left these roles out of the scatterplot because they have no resume scores: " + "; ".join(missing) + ".")
        render_role_score_association(data.summary)


def render_job_role_methodology() -> None:
    """Brief reader-facing explanation based on the categorization documentation."""
    st.subheader("How job roles are categorized")
    st.write(
        'I want to compare similar jobs rather than rely on titles that can mean quite different things from '
        'one company to another. To do this, I use large language models (LLMs) to group the postings into eight role archetypes based on what '
        'the person would actually be responsible for. The responsibilities matter more than the title or the '
        'qualifications listed in the posting. I also keep people management separate from mentoring and '
        'project leadership, since neither of those necessarily means having direct reports. If the posting '
        'explicitly describes an individual contributor, that takes precedence over what the title might '
        'suggest.'
    )
    with st.expander("The eight role archetypes"):
        st.markdown(
            "| Archetype | Primary accountability |\n"
            "|---|---|\n"
            "| Data science & analytics individual contributor | The work focuses on statistics, experimentation, forecasting, analytics, or modeling. Technical leads belong here when they do not have formal responsibility for staff. |\n"
            "| Analytics leader | The role leads a business analytics, BI, measurement, insights, or decision support team or function. |\n"
            "| Data science manager | The role is responsible for a data science team and its delivery, usually through first-line management or equivalent team responsibility. |\n"
            "| Director / head of data science & data | The role has broader responsibility for a function, including multiple teams, strategy, portfolios, or organizational resources. |\n"
            "| AI/ML leader | The role leads a team or function working on AI/ML engineering, applied AI, production ML, or AI adoption. |\n"
            "| Client-facing AI & data consulting | The main purpose is to advise external clients, deliver consulting work, support presales, or develop commercial solutions. |\n"
            "| AI/ML technical specialist | The work focuses on AI engineering, applied science, LLM systems, or production ML without formal responsibility for a team. |\n"
            "| AI & data product leadership | The role is responsible for an AI or data product, including its direction, roadmap, priorities, and outcomes. |"
        )
        st.caption(
            'If consulting or product ownership is the main purpose of the job, that is what determines the '
            'category. Similarly, a director title alone is not enough to establish responsibility for an entire '
            'function.'
        )
    with st.expander("Categorization workflow"):
        st.write(
            'The process starts with an assessment of the title and job description. This proposes a category and '
            'records the supporting evidence, the reasoning, the confidence, and whether the role involves '
            'managing people. An independent review can then be used when the first assessment is uncertain, when '
            'the evidence is missing or does not support the decision, or when management responsibility is '
            'unclear. Review can also be applied to every posting. The second assessment sees the original '
            'description without seeing the first decision, so it is less likely to be influenced by it. If the '
            'two assessments disagree, or the review is still uncertain or unsupported, a third assessment '
            'considers both and makes the final decision.'
        )
        for key, direction in (("desktop_categorization_workflow", "LR"),
                               ("mobile_categorization_workflow", "TD")):
            with st.container(key=key):
                st.mermaid_chart(
                    classification_workflow_diagram(direction), width="stretch",
                    alt="Job posting categorization, conditional independent review, adjudication, evidence validation, and application matching",
                )
        st.write(
            'The supporting quotes are checked against the job description rather than simply taken at face '
            'value. Quotes that cannot be found are removed, and management claims are downgraded when the '
            'required evidence is missing. The final category keeps the evidence, any remaining uncertainty, and '
            'the earlier assessments so that the decision can be traced back. Completed categorizations can be '
            'reused rather than repeating the same work.'
        )
        st.write(
            'Once a posting has been categorized, it is matched to an application using the company, title, date, '
            'and any available job identifiers or source filenames. The interview outcome is not used to make '
            'that match. Applications that cannot be linked remain unassigned and are left out of the role '
            'comparisons.'
        )
        st.write(
            'These categories are an automated interpretation of the postings, so I would not treat them as a '
            'definitive answer about each job. The process still returns a best-fit category when some '
            'uncertainty remains, and the confidence score is not a measured probability of being right. The '
            'model choices described in the project documentation have also not been empirically validated on this set of job '
            'postings.'
        )



@st.fragment(run_every="15s")
def monitor_application_data() -> None:
    """Refresh the whole dashboard when a local data file changes."""
    current = observed_data_revision(MATCHING_PATHS)
    previous = st.session_state.get("application_data_revision")
    st.session_state["application_data_revision"] = current
    if previous is not None and (current != previous or st.session_state.get("matching_retry", False)):
        st.rerun()


def main() -> None:
    """Run the Streamlit dashboard."""
    st.set_page_config(page_title="Job applications in 2026", layout="wide")
    apply_dashboard_style()
    st.logo(str(Path(__file__).resolve().parent / "assets" / "logo_resume.jpeg"), size="large")
    st.title(sentence_case("Job Applications in 2026"))

    monitor_application_data()
    try:
        refresh = refresh_application_matches(MATCHING_PATHS)
    except MatchingBusyError:
        st.session_state["matching_retry"] = True
        st.info("The application data is being refreshed. This page will update when the matching is complete.")
        st.stop()
    except (OSError, ValueError) as exc:
        st.session_state["matching_retry"] = isinstance(exc, OSError)
        st.error(f"I could not refresh the application data: {exc}. No job categorization or API calls were run.")
        st.stop()
    st.session_state["matching_retry"] = False
    st.session_state["application_data_revision"] = observed_data_revision(MATCHING_PATHS)
    applications = load_applications(CSV_PATH, refresh.output_version, date.today())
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
        st.warning(
            'There are no applications left with these filters. Try widening the date range or changing one of '
            'the selections.'
        )
        st.stop()

    # Resume Tailoring and ATS analyses exclude N/A ATS records.
    ats_analysis_df = filtered_copy(filtered_df, normalize_labels(column(filtered_df, "ATS")).ne("N/A"))

    ats_labels = normalize_labels(column(filtered_df, "ATS")).str.casefold()
    resume_flavor_df = filtered_copy(filtered_df, ~ats_labels.isin(["n/a", UNKNOWN_LABEL.casefold()]))
    role_data = None
    role_tests = None
    extra_role_rates: list[float] = []
    if "Posting Final classification" in filtered_df.columns:
        assigned = column(filtered_df, "Posting Final classification").fillna("").astype(str).str.strip()
        if bool((assigned.ne("") & assigned.str.casefold().ne("not processed")).any()):
            role_data = prepare_role_chart_data(filtered_df)
            role_tests = cached_role_rate_tests(role_data.summary)
            extra_role_rates = (np.asarray(role_data.summary["screen_pct"], dtype=float) / 100).tolist()
            interval_rates = role_tests.rates.loc[role_tests.rates["applications"].ge(5), "ci_high"]
            extra_role_rates.extend(np.asarray(interval_rates, dtype=float).tolist())
    resume_rate_figure, flavor_rate_figure, ats_rate_figure = prepare_hr_screen_rate_figures(
        ats_analysis_df, resume_flavor_df, extra_rates=extra_role_rates,
    )
    common_rate_maximum = float(resume_rate_figure.layout.yaxis.range[1])

    application_flow_tab, resume_flavor_tab, hr_screen_tab, ats_tab, role_tab = st.tabs(
        [sentence_case(label) for label in
         ["🔀 Overview", "📄 Resume Flavor", "✂️ Resume Tailoring", "🗂️ Applicant Tracking System", "🧭 Job role archetypes"]],
        key="dashboard_tabs",
    )

    with application_flow_tab:
        st.subheader("Job applications per week")
        st.write(
            "I group applications into Sunday through Saturday weeks and place each week's stack on Wednesday. "
            "Each dot represents one application. "
            "Colors show the furthest stage each application has reached, using the same workflow rules "
            "and colors as the flow chart. They reflect its current progress, even if that happened after "
            "the week I applied. All filters above apply to this chart."
        )
        render_chart(build_weekly_application_figure(filtered_df, start_date, end_date), width="stretch")
        if tokyo_trip_overlap(start_date, end_date):
            st.write(
                "The shaded period marks February 26 through March 13, 2026, when I was traveling in Japan "
                "for the 2026 Tokyo Marathon."
            )
        st.subheader("Application flow")
        st.write(
            "Here, I follow the applications from submission through an HR screen and any additional interviews "
            "to their recorded outcome. Applications that do not move on to the next stage end at their current "
            "status."
        )
        st.write(
            f'I treat an application as “Did not hear back” once more than {STALE_SUBMITTED_DAYS} days have passed '
            f'since I applied, provided that the application has not progressed to the next stage and no other '
            f'communication has been received. Until then, it '
            f'appears as “Awaiting next step”.'
        )
        flow_figure = build_sankey_figure(filtered_df)
        with st.container(key="desktop_application_flow"):
            show_stage_cards = st.toggle(
                sentence_case("Show stage cards"), value=False, key="show_application_stage_cards",
            )
            if show_stage_cards:
                render_stage_flow_charts(flow_figure, key_prefix="desktop")
            else:
                st.caption("The width of each flow shows how many applications followed that path.")
                render_chart(flow_figure, width="stretch")
                st.caption(
                    "The day ranges in parentheses show the middle half of the time from application to last contact "
                    "for applications ending at that outcome: the lower and upper quartiles.  \n"
                    "I do not show day ranges for awaiting next step or did not hear back."
                )
        with st.container(key="mobile_application_flow"):
            render_stage_flow_charts(flow_figure, key_prefix="mobile")

        with st.expander("Filtered data"):
            render_filtered_data_table(filtered_df)

    with hr_screen_tab:
        render_chart(resume_rate_figure, width="stretch")
        st.caption(
            'I count a resume as tailored when I have marked the application as such in my tracker.'
        )
        render_hr_screen_test(ats_analysis_df)

        render_chart(build_resume_score_hr_screen_box_figure(ats_analysis_df), width="stretch")
        render_resume_score_hr_screen_test(ats_analysis_df)

    with resume_flavor_tab:
        # Resume flavor comparisons require a known, applicable ATS.
        render_resume_flavor_effectiveness(resume_flavor_df, flavor_rate_figure)
        render_resume_flavor_hr_screen_test(resume_flavor_df)

    with role_tab:
        render_job_role_methodology()
        render_job_role_archetypes(role_data, role_tests, common_rate_maximum)

    with ats_tab:
        render_ats_application_chart(ats_analysis_df, ats_rate_figure)
        render_linkedin_hr_screen_test(ats_analysis_df)
        render_ats_resume_score_comparison(ats_analysis_df)


if __name__ == "__main__":
    main()
