"""Streamlit dashboard for exploring 2026 job application outcomes.

The app loads the classifier's enriched application tracker, normalizes workflow
fields, and renders summary metrics plus Plotly charts for interview progress
and resume-score comparisons.

Streamlit app : https://kajensen-job-search.streamlit.app/
"""

from datetime import date, timedelta
from math import ceil, erfc, exp, sqrt
from pathlib import Path
from typing import TypeAlias, TypedDict, cast

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from streamlit.delta_generator import DeltaGenerator
from scipy.stats import ttest_ind


# Enriched application tracker written by classify_jobs_llm_with_matching.py.
CSV_PATH = Path("data") / "tracked_jobs_enriched.csv"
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

STATUS_COLORS = {
    "In Progress": "rgba(64, 122, 214, 0.85)",
    "Did Not Hear Back": "rgba(114, 122, 137, 0.85)",
    "Not Selected": "rgba(205, 82, 82, 0.85)",
    "Declined": "rgba(220, 145, 54, 0.85)",
    "Awaiting Next Step": "rgba(42, 157, 143, 0.85)",
    UNKNOWN_LABEL: "rgba(150, 150, 150, 0.75)",
}
NODE_COLORS = {
    ALL_APPLICATIONS_LABEL: "rgba(82, 95, 127, 0.85)",
    "HR Screen": "rgba(64, 164, 117, 0.85)",
    "Additional Interviews": "rgba(126, 87, 194, 0.85)",
    "Status": "rgba(80, 120, 180, 0.85)",
    "Fallback": "rgba(120, 130, 150, 0.75)",
}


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
    return STATUS_COLORS.get(status, "rgba(80, 120, 180, 0.85)")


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
                        "line": {"color": "rgba(0,0,0,0.25)", "width": 0.5},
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
            title="Application Flow: All applications ➔ HR Screen ➔ Additional Interviews ➔ Result",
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
        yaxis={"title": "HR Screen rate", "tickformat": ".0%", "range": [0, 1]},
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
    """Build a horizontal chart of application counts by ATS."""
    counts, _ = prepare_ats_application_counts(df)
    total_applications = column(counts, "count").sum()
    counts["percent"] = column(counts, "count") / total_applications

    fig = go.Figure(
        go.Bar(
            name="Applications",
            y=counts["ATS"],
            x=counts["count"],
            orientation="h",
            text=counts["percent"],
            texttemplate="%{text:.1%}",
            textposition="outside",
            cliponaxis=False,
            marker={"color": NODE_COLORS["Status"]},
            hovertemplate="%{y}<br>Applications: %{x:,.0f}<extra></extra>",
        )
    )

    fig.update_layout(
        title="Applications by Applicant Tracking System",
        xaxis={"title": "Applications", "rangemode": "tozero"},
        yaxis={"title": None},
        showlegend=False,
        height=max(460, 45 * len(counts) + 140),
        margin={"l": 20, "r": 20, "t": 60, "b": 20},
    )
    return fig


def build_ats_hr_screen_rate_figure(df: pd.DataFrame) -> go.Figure:
    """Build a horizontal chart of HR Screen rates by grouped ATS."""
    ats_counts, grouped_names = prepare_ats_application_counts(df)
    ats_order = column(ats_counts, "ATS").tolist()
    ats_df = columns(df, ["ATS", "HR Screen"]).copy()
    ats_df["ATS"] = normalize_labels(column(ats_df, "ATS"))
    ats_df = filtered_copy(ats_df, column(ats_df, "ATS").ne(UNKNOWN_LABEL))
    ats_df["ATS"] = column(ats_df, "ATS").replace(grouped_names, "Other")
    ats_df["Reached HR Screen"] = normalize_labels(column(ats_df, "HR Screen")).eq("True")
    rates = (
        ats_df.groupby("ATS")["Reached HR Screen"]
        .agg(["sum", "count"])
        .reindex(ats_order, fill_value=0)
        .reset_index()
    )
    rates["rate"] = column(rates, "sum") / column(rates, "count").replace(0, float("nan"))
    highest_rate = float(column(rates, "rate").fillna(0).max())
    padded_rate = highest_rate * 1.15
    axis_maximum = min(1.0, max(0.1, ceil(padded_rate / 0.05) * 0.05))
    rates["display_rate"] = column(rates, "rate").fillna(0).mask(
        column(rates, "rate").fillna(0).eq(0), 0.001
    )

    fig = go.Figure(
        go.Bar(
            name="HR Screen rate",
            y=rates["ATS"],
            x=rates["display_rate"],
            orientation="h",
            marker={"color": NODE_COLORS["HR Screen"]},
            text=rates["rate"].fillna(0),
            texttemplate="%{text:.1%}",
            textposition="outside",
            cliponaxis=False,
            customdata=rates[["sum", "count", "rate"]].fillna(0),
            hovertemplate=(
                "%{y}<br>HR Screen rate: %{customdata[2]:.1%}<br>"
                "HR Screens: %{customdata[0]:,.0f}/%{customdata[1]:,.0f}<extra></extra>"
            ),
        )
    )

    fig.update_layout(
        title="HR Screen Rate by Applicant Tracking System",
        xaxis={"title": "HR Screen rate", "tickformat": ".0%", "range": [0, axis_maximum]},
        yaxis={"title": None},
        showlegend=False,
        height=max(460, 45 * len(ats_order) + 140),
        margin={"l": 20, "r": 50, "t": 60, "b": 20},
    )
    return fig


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
    for (name, scores), color in zip(groups.items(), ["#407ad6", "#2a9d8f"]):
        fig.add_trace(go.Box(
            name=f"{name} (n={len(scores)})", y=scores, boxpoints="all",
            jitter=0.25, pointpos=0, marker={"size": 5, "opacity": 0.55},
            line={"color": color},
            hovertemplate="%{x}<br>Resume Score: %{y}<extra></extra>",
        ))
    fig.update_layout(
        yaxis_title="Resume Score", showlegend=False, height=460,
        margin={"l": 20, "r": 20, "t": 30, "b": 20},
    )
    st.plotly_chart(fig, use_container_width=True)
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
        #ats-score-comparison { width: 100%; border-collapse: collapse; }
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
    metrics[0].metric("Mean difference (LinkedIn - Others)", f"{linkedin.mean() - others.mean():+.2f}")
    metrics[1].metric("Welch t-statistic", f"{statistic:.3f}")
    metrics[2].metric("Two-sided p-value", f"{p_value:.4g}")
    st.caption(
        "Two-sided Welch independent-samples t-test: H0 the population mean resume scores "
        "are equal; H1 they differ. Unequal variances are allowed; applications are assumed "
        "independent. This is an observational comparison and does not establish an ATS effect."
    )
    if p_value < 0.05:
        direction = "higher" if linkedin.mean() > others.mean() else "lower"
        st.success(f"LinkedIn's mean resume score is statistically {direction} at alpha = 0.05.")
    else:
        st.info("The filtered data does not show a statistically significant mean score difference at alpha = 0.05.")


def render_ats_application_chart(filtered_df: pd.DataFrame) -> None:
    """Render the ATS application chart and identify systems grouped as Other."""
    _, grouped_names = prepare_ats_application_counts(filtered_df)
    count_column, mix_column = st.columns(2)
    with count_column:
        st.plotly_chart(build_ats_application_figure(filtered_df), use_container_width=True)
    with mix_column:
        st.plotly_chart(build_ats_hr_screen_rate_figure(filtered_df), use_container_width=True)
    if grouped_names:
        st.caption("Grouped as Other (5 or fewer applications each): " + ", ".join(grouped_names))


def render_ratio_rate_metric(
    container: DeltaGenerator,
    label: str,
    successes: int,
    total: int,
    rate: float,
    delta: float,
) -> None:
    """Render a ratio metric with a smaller inline rate and comparison pill."""
    delta_color = "#09ab3b" if delta >= 0 else "#ff4b4b"
    delta_background = "rgba(9, 171, 59, 0.12)" if delta >= 0 else "rgba(255, 75, 75, 0.12)"
    delta_arrow = "↑" if delta >= 0 else "↓"
    container.markdown(
        f"""
        <div style="line-height: 1.25;">
            <div style="font-size: 0.875rem; margin-bottom: 0.25rem;">{label}</div>
            <div style="font-size: 2.25rem; white-space: nowrap;">
                {successes:,}/{total:,}
                <span style="font-size: 1rem;">({rate:.1%})</span>
            </div>
            <span style="display: inline-block; color: {delta_color}; background: {delta_background};
                         border-radius: 0.5rem; padding: 0.05rem 0.35rem; font-size: 0.875rem;">
                {delta_arrow} {abs(delta):.1%}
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
    overall_rate = (result["tailored_successes"] + result["standard_successes"]) / (
        result["tailored_total"] + result["standard_total"]
    )
    linkedin_vs_overall = result["tailored_rate"] - overall_rate
    other_vs_overall = result["standard_rate"] - overall_rate
    metric_columns = st.columns(4)
    render_ratio_rate_metric(
        metric_columns[0],
        "LinkedIn HR Screens",
        result["tailored_successes"],
        result["tailored_total"],
        result["tailored_rate"],
        linkedin_vs_overall,
    )
    render_ratio_rate_metric(
        metric_columns[1],
        "Other ATS HR Screens",
        result["standard_successes"],
        result["standard_total"],
        result["standard_rate"],
        other_vs_overall,
    )
    metric_columns[2].metric("Rate Difference", f"{difference_points:+.1f} %-pts")
    metric_columns[3].metric("One-sided p-value", f"{result['p_value']:.4f}")

    st.caption(f"Metric pills compare each group's HR Screen rate with the overall rate of {overall_rate:.1%}.")
    st.caption(
        "One-sided Welch independent-samples t-test on binary HR Screen outcomes: "
        "H0 the LinkedIn HR Screen rate is greater than or equal to the rate for all other nonblank ATS values; "
        "H1 the LinkedIn rate is lower."
    )
    if result["p_value"] < 0.05:
        st.success("Result: LinkedIn has a statistically lower HR Screen rate than other ATS at alpha = 0.05.")
    else:
        st.info(
            "Result: the current filtered data does not show a statistically lower LinkedIn HR Screen rate "
            "than other ATS at alpha = 0.05."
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
        yaxis={"title": "HR Screen rate", "tickformat": ".0%", "range": [0, 1]},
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
        ("False", "rgba(205, 82, 82, 0.85)", "rgba(205, 82, 82, 0.25)"),
        ("True", NODE_COLORS["HR Screen"], "rgba(64, 164, 117, 0.25)"),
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


def render_filters(chart_df: pd.DataFrame, min_date: date, max_date: date) -> FilterSelections:
    """Render sidebar filters, then return the selected values."""
    with st.sidebar:
        st.header("Filters")
        selected_date_range = st.slider(
            "Date range",
            value=(min_date, max_date),
            min_value=min_date,
            max_value=max_date,
        )
        resume_type_filter = st.radio("Resume Tailoring", RESUME_FILTERS)

        referral_options = sorted(column(chart_df, "Referral Filter").unique())
        cover_letter_options = sorted(column(chart_df, "Cover Letter Filter").unique())
        referral_filter = st.multiselect("Referral", referral_options, default=referral_options)
        cover_letter_filter = st.multiselect(
            "Cover Letter",
            cover_letter_options,
            default=cover_letter_options,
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
        use_container_width=True,
        hide_index=True,
    )


def render_hr_screen_test(filtered_df: pd.DataFrame) -> None:
    """Render the statistical test comparing HR Screen rates by resume type."""
    result = build_hr_screen_test_result(filtered_df)
    # st.subheader("Tailored Resume HR Screen Test")

    if "error" in result:
        st.info(result["error"])
        return

    tailored_label = f"{result['tailored_successes']:,}/{result['tailored_total']:,}"
    standard_label = f"{result['standard_successes']:,}/{result['standard_total']:,}"
    difference_points = result["rate_difference"] * 100
    overall_rate = (result["tailored_successes"] + result["standard_successes"]) / (
        result["tailored_total"] + result["standard_total"]
    )
    tailored_vs_overall = result["tailored_rate"] - overall_rate
    standard_vs_overall = result["standard_rate"] - overall_rate

    metric_columns = st.columns(4)
    metric_columns[0].metric("Standard HR Screens", standard_label, f"{standard_vs_overall:+.1%}")
    metric_columns[1].metric("Tailored HR Screens", tailored_label, f"{tailored_vs_overall:+.1%}")
    metric_columns[2].metric("Rate Difference", f"{difference_points:+.1f} %-pts")
    metric_columns[3].metric("One-sided p-value", f"{result['p_value']:.4f}")

    st.caption(f"Metric pills compare each group's HR Screen rate with the overall rate of {overall_rate:.1%}.")

    # The alternative hypothesis matches the dashboard question: tailored
    # resumes are more likely to produce an HR screen than standard resumes.
    st.caption(
        "One-sided two-proportion z-test: H0 tailored resumes are not more likely "
        "to lead to an HR screen; H1 tailored resumes are more likely."
    )

    if result["p_value"] < 0.05 and result["rate_difference"] > 0:
        st.success("Result: tailored resumes have a statistically higher HR Screen rate at alpha = 0.05.")
    else:
        st.info("Result: the current filtered data does not show a statistically higher tailored-resume HR Screen rate at alpha = 0.05.")


def render_resume_flavor_effectiveness(filtered_df: pd.DataFrame) -> None:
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
    st.plotly_chart(build_resume_flavor_effectiveness_figure(filtered_df), use_container_width=True)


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
    overall_rate = (baseline_counts["hr_screens"] + comparison_counts["hr_screens"]) / (
        baseline_counts["applications"] + comparison_counts["applications"]
    )
    baseline_vs_overall = baseline_counts["rate"] - overall_rate
    comparison_vs_overall = comparison_counts["rate"] - overall_rate

    metric_columns = st.columns(4)
    metric_columns[0].metric(
        f"{baseline_group} HR Screens",
        f"{baseline_counts['hr_screens']:,}/{baseline_counts['applications']:,}",
        f"{baseline_vs_overall:+.1%}",
    )
    metric_columns[1].metric(
        f"{comparison_group} HR Screens",
        f"{comparison_counts['hr_screens']:,}/{comparison_counts['applications']:,}",
        f"{comparison_vs_overall:+.1%}",
    )
    metric_columns[2].metric("Rate Difference", f"{difference_points:+.1f} %-pts")
    metric_columns[3].metric("One-sided p-value", f"{result['p_value']:.4f}")

    st.caption(f"Metric pills compare each group's HR Screen rate with the combined Jobhelpers and RiseSmart rate of {overall_rate:.1%}.")
    st.caption(
        "One-sided two-proportion z-test: H0 RiseSmart is not more likely to lead to an HR screen "
        "than Jobhelpers; H1 RiseSmart is more likely."
    )

    if result["p_value"] < 0.05 and result["rate_difference"] > 0:
        st.success("Result: RiseSmart has a statistically higher HR-screen rate at alpha = 0.05.")
    else:
        st.info("Result: the current filtered data does not show a statistically higher RiseSmart HR-screen rate at alpha = 0.05.")


def render_resume_score_hr_screen_test(filtered_df: pd.DataFrame) -> None:
    """Render the logistic regression test for resume score and HR Screen outcome."""
    result = build_resume_score_hr_screen_test_result(filtered_df)
    # st.subheader("Resume Score HR Screen Test")

    if "error" in result:
        st.info(result["error"])
        return

    metric_columns = st.columns(4)
    metric_columns[0].metric("Scored Applications", f"{result['sample_size']:,}")
    metric_columns[1].metric("HR Screens", f"{result['successes']:,}")
    metric_columns[2].metric("Odds Ratio per Point", f"{result['odds_ratio']:.3f}")
    metric_columns[3].metric("Two-sided p-value", f"{result['p_value']:.4f}")

    st.caption(
        "Logistic regression: HR Screen is the binary outcome and Resume Score is the predictor. "
        "The odds ratio is the estimated change in HR Screen odds for a one-point increase in resume score."
    )

    if result["p_value"] < 0.05:
        direction = "higher" if result["odds_ratio"] > 1 else "lower"
        st.success(
            f"Result: resume score is statistically associated with {direction} HR Screen odds at alpha = 0.05."
        )
    else:
        st.info("Result: the current filtered data does not show a statistically significant resume score effect at alpha = 0.05.")


def validate_input(applications: pd.DataFrame) -> None:
    """Stop the app with a helpful message if the CSV is missing required columns."""
    missing_columns = [column for column in REQUIRED_COLUMNS if column not in applications.columns]
    if missing_columns:
        st.error(f"Missing columns in CSV: {missing_columns}")
        st.stop()


def main() -> None:
    """Run the Streamlit dashboard."""
    st.set_page_config(page_title="Job Applications in 2026", layout="wide")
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

    application_flow_tab, resume_flavor_tab, hr_screen_tab, ats_tab = st.tabs(
        ["Application Flow", "Resume Flavor", "Resume Tailoring", "Applicant Tracking System"]
    )

    with application_flow_tab:
        st.plotly_chart(build_sankey_figure(filtered_df), use_container_width=True)

        with st.expander("Filtered data"):
            render_filtered_data_table(filtered_df)

    with hr_screen_tab:
        st.plotly_chart(build_resume_hr_screen_figure(ats_analysis_df), use_container_width=True)
        st.caption(
            "Tailored resumes are applications marked TRUE in Tailored Resume."
        )
        render_hr_screen_test(ats_analysis_df)

        st.subheader("Resume Score")
        st.plotly_chart(build_resume_score_hr_screen_box_figure(ats_analysis_df), use_container_width=True)
        render_resume_score_hr_screen_test(ats_analysis_df)

    with resume_flavor_tab:
        # Resume flavor comparisons require a known, applicable ATS.
        ats_labels = normalize_labels(column(filtered_df, "ATS")).str.casefold()
        resume_flavor_df = filtered_copy(filtered_df, ~ats_labels.isin(["n/a", UNKNOWN_LABEL.casefold()]))
        render_resume_flavor_effectiveness(resume_flavor_df)
        render_resume_flavor_hr_screen_test(resume_flavor_df)

    with ats_tab:
        render_ats_application_chart(ats_analysis_df)
        render_linkedin_hr_screen_test(ats_analysis_df)
        render_ats_resume_score_comparison(ats_analysis_df)


if __name__ == "__main__":
    main()
