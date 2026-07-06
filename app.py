"""Streamlit dashboard for exploring 2026 job application outcomes.

The app loads a CSV export of application records, normalizes a few workflow
fields, and renders summary metrics plus Plotly charts for interview progress
and resume-score comparisons.
"""

from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st


CSV_PATH = Path("Job Applications (2026) - Applications.csv")
START_DATE = date(2026, 1, 1)
STALE_SUBMITTED_DAYS = 90
UNKNOWN_LABEL = "Unknown"
ALL_APPLICATIONS_LABEL = "All applications"

SANKEY_COLUMNS = ["HR Screen", "Additional Interviews", "Status"]
FILTER_COLUMNS = ["Referral", "Cover Letter"]
REQUIRED_COLUMNS = ["Company", "Date", "Parsed Date", "Resume Score", *SANKEY_COLUMNS, *FILTER_COLUMNS]

RESUME_FILTERS = ["All applications", "Customized Resume", "Standard Resume"]
RESUME_ORDER = ["Standard Resume", "Customized Resume"]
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


@st.cache_data
def load_applications(csv_path: Path) -> pd.DataFrame:
    """Load application data and normalize CSV headers needed by the app."""
    df = pd.read_csv(csv_path)
    df.columns = [column.replace("\n", " ") if isinstance(column, str) else column for column in df.columns]
    df["Parsed Date"] = pd.to_datetime(df["Date"], format="%Y.%m.%d", errors="coerce")
    df = update_stale_submitted_applications(df, date.today())
    return df


def update_stale_submitted_applications(df: pd.DataFrame, today: date) -> pd.DataFrame:
    """Mark old submitted-only applications as Did Not Hear Back."""
    updated_df = df.copy()
    stale_cutoff = today - timedelta(days=STALE_SUBMITTED_DAYS)
    submitted_mask = normalize_labels(updated_df["Status"]).eq("Application Submitted")
    stale_mask = updated_df["Parsed Date"].dt.date.lt(stale_cutoff)

    # After 90 days with only an application-submitted status, the dashboard
    # treats the application as closed without a response.
    updated_df.loc[submitted_mask & stale_mask, "Status"] = "Did Not Hear Back"
    return updated_df


def normalize_labels(series: pd.Series) -> pd.Series:
    """Return display-ready labels, replacing blank and missing values with Unknown."""
    labels = series.fillna(UNKNOWN_LABEL).astype(str).str.strip()
    return labels.mask(labels.eq("") | labels.str.lower().eq("nan"), UNKNOWN_LABEL)


def clean_flow_values(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Clean workflow columns and bucket raw statuses into chart-friendly outcomes."""
    flow_df = df.copy()
    for column in columns:
        flow_df[column] = normalize_labels(flow_df[column])

    # Statuses arrive at different levels of detail; charts use broader outcome buckets.
    if "Status" in flow_df.columns:
        flow_df["Status"] = flow_df["Status"].replace(STATUS_BUCKETS)

    return flow_df


def status_color(status: str) -> str:
    """Return the configured chart color for an application status."""
    return STATUS_COLORS.get(status, "rgba(80, 120, 180, 0.85)")


def transparent_link_color(color: str) -> str:
    """Convert a node rgba color into a lighter Sankey link color."""
    return color.rsplit(",", 1)[0] + ", 0.3)"


def apply_hr_terminal_labels(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Move terminal HR-screen outcomes into the HR Screen step for charting."""
    flow_df = df.copy()
    # Some applications never proceed past the first step, so their final status
    # is shown directly in the HR Screen column of the Sankey.
    terminal_mask = flow_df["Status"].isin(HR_TERMINAL_STATUSES) | flow_df["HR Screen"].eq("False")
    flow_df.loc[terminal_mask, "HR Screen"] = flow_df.loc[terminal_mask, "Status"].replace(HR_TERMINAL_LABELS)
    return flow_df, terminal_mask


def ordered_values(observed_values: pd.Series, preferred_order: list[str]) -> list[str]:
    """Sort observed values by a preferred sequence, then append any new values alphabetically."""
    observed = sorted(observed_values.dropna().unique())
    return [value for value in preferred_order if value in observed] + [
        value for value in observed if value not in preferred_order
    ]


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
        for target_value, count in df[target_column].value_counts(dropna=False).items():
            self.add_link(root_index, target_column, target_value, count)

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
        for (source_value, target_value), count in counts.items():
            source = source_index if source_index is not None else self.node_index(source_column, source_value)
            self.add_link(source, target_column, target_value, count)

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
            title="Application Flow: All applications -> HR Screen -> Additional Interviews -> Status",
            font={"size": 11},
            height=720,
            margin={"l": 20, "r": 20, "t": 60, "b": 20},
        )
        return fig


def build_sankey_figure(df: pd.DataFrame) -> go.Figure:
    """Build the application-flow Sankey chart for the filtered applications."""
    flow_df, hr_terminal_mask = apply_hr_terminal_labels(clean_flow_values(df[SANKEY_COLUMNS], SANKEY_COLUMNS))
    builder = SankeyBuilder()

    # First split outcomes that end at HR Screen from those that continue deeper
    # into the interview process.
    terminal_df = flow_df[hr_terminal_mask]
    active_df = flow_df[~hr_terminal_mask]
    builder.add_root_links(terminal_df, "HR Screen")
    builder.add_root_links(active_df, "HR Screen")

    if not active_df.empty:
        next_step_df = active_df.copy()
        # A False additional-interview flag means the application reached HR
        # screen but ended before another interview, so display its status there.
        terminal_interview_mask = next_step_df["Additional Interviews"].eq("False")
        next_step_df.loc[terminal_interview_mask, "Additional Interviews"] = next_step_df.loc[
            terminal_interview_mask, "Status"
        ]

        terminal_interview_df = next_step_df[terminal_interview_mask]
        continuing_interview_df = next_step_df[~terminal_interview_mask]
        builder.add_grouped_links(terminal_interview_df, "HR Screen", "Additional Interviews")
        builder.add_grouped_links(continuing_interview_df, "HR Screen", "Additional Interviews")
        builder.add_grouped_links(continuing_interview_df, "Additional Interviews", "Status")

    return builder.figure()


def build_resume_hr_screen_figure(df: pd.DataFrame) -> go.Figure:
    """Build a stacked bar chart comparing HR-screen outcomes by resume type."""
    hr_df = clean_flow_values(df[["Resume Score", *SANKEY_COLUMNS]], SANKEY_COLUMNS)
    hr_df["Resume Type"] = hr_df["Resume Score"].notna().map(
        {True: "Customized Resume", False: "Standard Resume"}
    )
    hr_df, _ = apply_hr_terminal_labels(hr_df)
    hr_df["HR Screen"] = hr_df["HR Screen"].replace({"True": "HR Screen"})

    counts = hr_df.groupby(["Resume Type", "HR Screen"], dropna=False).size().reset_index(name="count")
    counts["percent"] = counts["count"] / counts.groupby("Resume Type")["count"].transform("sum")
    hr_screen_order = ordered_values(counts["HR Screen"], PREFERRED_HR_SCREEN_ORDER)

    fig = go.Figure()
    for hr_screen in hr_screen_order:
        # Reindex keeps both resume categories visible even if one has no rows
        # for a particular HR-screen outcome.
        hr_counts = (
            counts[counts["HR Screen"].eq(hr_screen)]
            .set_index("Resume Type")
            .reindex(RESUME_ORDER)
            .reset_index()
        )
        hr_counts[["count", "percent"]] = hr_counts[["count", "percent"]].fillna(0)
        fig.add_trace(
            go.Bar(
                name=hr_screen,
                x=hr_counts["Resume Type"],
                y=hr_counts["percent"],
                marker={
                    "color": status_color(hr_screen)
                    if hr_screen in STATUS_COLORS
                    else NODE_COLORS["HR Screen"]
                },
                customdata=hr_counts["count"].astype(int),
                hovertemplate="%{x}<br>%{fullData.name}: %{y:.1%}<br>Applications: %{customdata:,}<extra></extra>",
            )
        )

    fig.update_layout(
        title="HR Screen Mix by Resume Type",
        barmode="stack",
        yaxis={"title": "Share of applications", "tickformat": ".0%"},
        xaxis={"title": None},
        legend={"title": "HR Screen"},
        height=460,
        margin={"l": 20, "r": 20, "t": 60, "b": 20},
    )
    return fig


def build_resume_score_hr_screen_box_figure(df: pd.DataFrame) -> go.Figure:
    """Build a box plot comparing resume scores by HR-screen result."""
    score_df = clean_flow_values(df[["Parsed Date", "HR Screen", "Resume Score", "Status"]], ["HR Screen", "Status"])
    score_df["Resume Score"] = pd.to_numeric(score_df["Resume Score"], errors="coerce")

    recent_cutoff = date.today() - timedelta(days=14)
    # Recent applications can still be unresolved; exclude them so the box plot
    # compares clearer HR-screen outcomes.
    recent_unresolved_mask = (
        score_df["Parsed Date"].dt.date.ge(recent_cutoff)
        & ~score_df["HR Screen"].eq("True")
        & ~score_df["Status"].eq("Not Selected")
    )
    score_df = score_df[
        ~recent_unresolved_mask
        & score_df["HR Screen"].isin(["True", "False"])
        & score_df["Resume Score"].notna()
    ]

    fig = go.Figure()
    for hr_screen, line_color, fill_color in [
        ("False", "rgba(205, 82, 82, 0.85)", "rgba(205, 82, 82, 0.25)"),
        ("True", NODE_COLORS["HR Screen"], "rgba(64, 164, 117, 0.25)"),
    ]:
        hr_scores = score_df.loc[score_df["HR Screen"].eq(hr_screen), "Resume Score"]
        if hr_scores.empty:
            continue

        fig.add_trace(
            go.Box(
                name=hr_screen,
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
        title="Resume Score by HR Screen Outcome",
        yaxis={"title": "Resume Score"},
        xaxis={"title": "HR Screen"},
        showlegend=False,
        height=460,
        margin={"l": 20, "r": 20, "t": 60, "b": 20},
    )
    return fig


def prepare_chart_data(applications: pd.DataFrame) -> pd.DataFrame:
    """Filter out unusable rows and add normalized helper columns for sidebar filters."""
    chart_df = applications[
        applications["Company"].notna() & applications["Company"].astype(str).str.strip().ne("")
    ].copy()
    chart_df = chart_df[chart_df["Parsed Date"].dt.date.ge(START_DATE)].copy()

    for filter_column in FILTER_COLUMNS:
        chart_df[f"{filter_column} Filter"] = normalize_labels(chart_df[filter_column])

    return chart_df


def render_filters(chart_df: pd.DataFrame, min_date: date, max_date: date) -> tuple:
    """Render sidebar controls and return the selected filter values."""
    with st.sidebar:
        st.header("Filters")
        selected_date_range = st.slider(
            "Date range",
            value=(min_date, max_date),
            min_value=min_date,
            max_value=max_date,
        )
        resume_score_filter = st.radio("Resume Score", RESUME_FILTERS)

        referral_options = sorted(chart_df["Referral Filter"].unique())
        cover_letter_options = sorted(chart_df["Cover Letter Filter"].unique())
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

    return start_date, end_date, resume_score_filter, referral_filter, cover_letter_filter


def filter_applications(
    chart_df: pd.DataFrame,
    start_date: date,
    end_date: date,
    resume_score_filter: str,
    referral_filter: list[str],
    cover_letter_filter: list[str],
) -> pd.DataFrame:
    """Apply date, resume-type, referral, and cover-letter filters to chart data."""
    filtered_df = chart_df[
        chart_df["Parsed Date"].dt.date.between(start_date, end_date)
        & chart_df["Referral Filter"].isin(referral_filter)
        & chart_df["Cover Letter Filter"].isin(cover_letter_filter)
    ].copy()

    if resume_score_filter == "Customized Resume":
        return filtered_df[filtered_df["Resume Score"].notna()]
    if resume_score_filter == "Standard Resume":
        return filtered_df[filtered_df["Resume Score"].isna()]
    return filtered_df


def render_metrics(filtered_df: pd.DataFrame) -> None:
    """Render the top-level application count metrics."""
    metric_columns = st.columns(4)
    metric_columns[0].metric("Applications", f"{len(filtered_df):,}")
    metric_columns[1].metric("Companies", f"{filtered_df['Company'].nunique():,}")
    metric_columns[2].metric("Customized Resume", f"{filtered_df['Resume Score'].notna().sum():,}")
    metric_columns[3].metric("Standard Resume", f"{filtered_df['Resume Score'].isna().sum():,}")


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
    max_date = date.today()
    filters = render_filters(chart_df, min_date, max_date)
    start_date, end_date, resume_score_filter, referral_filter, cover_letter_filter = filters
    filtered_df = filter_applications(
        chart_df,
        start_date,
        end_date,
        resume_score_filter,
        referral_filter,
        cover_letter_filter,
    )

    render_metrics(filtered_df)
    if filtered_df.empty:
        st.warning("No applications match the selected filters.")
        st.stop()

    st.plotly_chart(build_sankey_figure(filtered_df), use_container_width=True)
    with st.expander("Filtered data"):
        st.dataframe(
            filtered_df.drop(columns=["Parsed Date", "Referral Filter", "Cover Letter Filter"]).sort_values(
                "Date",
                ascending=False,
            ),
            use_container_width=True,
            hide_index=True,
        )

    st.plotly_chart(build_resume_hr_screen_figure(filtered_df), use_container_width=True)
    if resume_score_filter != "Standard Resume":
        st.plotly_chart(build_resume_score_hr_screen_box_figure(filtered_df), use_container_width=True)


if __name__ == "__main__":
    main()
