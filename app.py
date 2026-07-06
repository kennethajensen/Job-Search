from pathlib import Path
from datetime import date, timedelta

import pandas as pd
import plotly.graph_objects as go
import streamlit as st


CSV_PATH = Path("Job Applications (2026) - Applications.csv")
START_DATE = date(2026, 1, 1)
SANKEY_COLUMNS = [
    "HR Screen",
    "Additional Interviews",
    "Status",
]
FILTER_COLUMNS = ["Referral", "Cover Letter"]
ALL_APPLICATIONS_LABEL = "All applications"
HR_TERMINAL_STATUSES = {"In Progress", "Did Not Hear Back"}
HR_TERMINAL_LABELS = {
    "In Progress": "Awaiting Next Step",
}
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
    "Unknown": "rgba(150, 150, 150, 0.75)",
}


@st.cache_data
def load_applications(csv_path: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    df.columns = [column.replace("\n", " ") if isinstance(column, str) else column for column in df.columns]
    df["Parsed Date"] = pd.to_datetime(df["Date"], format="%Y.%m.%d", errors="coerce")
    return df


def clean_flow_values(flow_df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    flow_df = flow_df.copy()

    for column in columns:
        flow_df[column] = flow_df[column].fillna("Unknown").astype(str)
        flow_df[column] = flow_df[column].str.strip().replace({"": "Unknown", "nan": "Unknown"})

    if "Status" in flow_df.columns:
        flow_df["Status"] = flow_df["Status"].replace(STATUS_BUCKETS)

    return flow_df


def clean_filter_label(value: object) -> str:
    if pd.isna(value):
        return "Unknown"

    label = str(value).strip()
    if not label or label.lower() == "nan":
        return "Unknown"

    return label


def status_color(status: str) -> str:
    return STATUS_COLORS.get(status, "rgba(80, 120, 180, 0.85)")


def build_sankey_figure(df: pd.DataFrame) -> go.Figure:
    flow_df = clean_flow_values(df[SANKEY_COLUMNS], SANKEY_COLUMNS)
    hr_terminal_mask = flow_df["Status"].isin(HR_TERMINAL_STATUSES) | flow_df["HR Screen"].eq("False")
    flow_df.loc[hr_terminal_mask, "HR Screen"] = flow_df.loc[hr_terminal_mask, "Status"]
    flow_df.loc[hr_terminal_mask, "HR Screen"] = flow_df.loc[hr_terminal_mask, "HR Screen"].replace(
        HR_TERMINAL_LABELS
    )

    labels = [ALL_APPLICATIONS_LABEL]
    label_to_index = {ALL_APPLICATIONS_LABEL: 0}
    node_keys = [ALL_APPLICATIONS_LABEL]
    sources = []
    targets = []
    values = []

    def node_label(column: str, value: str) -> str:
        if column == "HR Screen" and value in HR_TERMINAL_STATUSES:
            return value
        if column == "HR Screen" and value == "True":
            return "HR Screen"
        if column == "HR Screen" and value not in {"False", "Unknown"}:
            return value
        if column == "Additional Interviews" and value == "True":
            return "Additional Interviews"
        if column == "Additional Interviews" and value not in {"False", "Unknown"}:
            return value
        if column == "Status":
            return value
        return f"{column}: {value}"

    def node_index(column: str, value: str) -> int:
        key = f"{column}: {value}"
        if key not in label_to_index:
            label_to_index[key] = len(labels)
            node_keys.append(key)
            labels.append(node_label(column, value))
        return label_to_index[key]

    def node_color(node_key: str) -> str:
        if node_key == ALL_APPLICATIONS_LABEL:
            return "rgba(82, 95, 127, 0.85)"

        column, value = node_key.split(": ", 1)
        if value in STATUS_COLORS:
            return status_color(value)
        if column == "HR Screen":
            return "rgba(64, 164, 117, 0.85)"
        if column == "Additional Interviews":
            return "rgba(126, 87, 194, 0.85)"
        if column == "Status":
            return "rgba(80, 120, 180, 0.85)"
        return "rgba(120, 130, 150, 0.75)"

    def transparent_link_color(color: str) -> str:
        return color.rsplit(",", 1)[0] + ", 0.3)"

    hr_terminal_df = flow_df[hr_terminal_mask]
    active_df = flow_df[~hr_terminal_mask]

    if not hr_terminal_df.empty:
        hr_terminal_counts = hr_terminal_df["HR Screen"].value_counts(dropna=False).reset_index()
        hr_terminal_counts.columns = ["HR Screen", "count"]

        for _, row in hr_terminal_counts.iterrows():
            sources.append(label_to_index[ALL_APPLICATIONS_LABEL])
            targets.append(node_index("HR Screen", row["HR Screen"]))
            values.append(row["count"])

    hr_bypass_df = active_df[active_df["HR Screen"].eq("False")]
    screened_df = active_df[~active_df["HR Screen"].eq("False")]

    if not hr_bypass_df.empty:
        hr_bypass_counts = (
            hr_bypass_df.groupby(["Status"], dropna=False)
            .size()
            .reset_index(name="count")
        )

        for _, row in hr_bypass_counts.iterrows():
            sources.append(label_to_index[ALL_APPLICATIONS_LABEL])
            targets.append(node_index("Status", row["Status"]))
            values.append(row["count"])

    first_step_counts = screened_df[SANKEY_COLUMNS[0]].value_counts(dropna=False).reset_index()
    first_step_counts.columns = [SANKEY_COLUMNS[0], "count"]

    for _, row in first_step_counts.iterrows():
        sources.append(label_to_index[ALL_APPLICATIONS_LABEL])
        targets.append(node_index(SANKEY_COLUMNS[0], row[SANKEY_COLUMNS[0]]))
        values.append(row["count"])

    if not screened_df.empty:
        additional_terminal_mask = screened_df["Additional Interviews"].eq("False")
        screened_df = screened_df.copy()
        screened_df.loc[additional_terminal_mask, "Additional Interviews"] = screened_df.loc[
            additional_terminal_mask, "Status"
        ]
        additional_terminal_df = screened_df[additional_terminal_mask]
        additional_interview_df = screened_df[~additional_terminal_mask]

        if not additional_terminal_df.empty:
            additional_counts = (
                additional_terminal_df.groupby(["HR Screen", "Additional Interviews"], dropna=False)
                .size()
                .reset_index(name="count")
            )

            for _, row in additional_counts.iterrows():
                sources.append(node_index("HR Screen", row["HR Screen"]))
                targets.append(node_index("Additional Interviews", row["Additional Interviews"]))
                values.append(row["count"])

        interview_counts = (
            additional_interview_df.groupby(["HR Screen", "Additional Interviews"], dropna=False)
            .size()
            .reset_index(name="count")
        )

        for _, row in interview_counts.iterrows():
            sources.append(node_index("HR Screen", row["HR Screen"]))
            targets.append(node_index("Additional Interviews", row["Additional Interviews"]))
            values.append(row["count"])

        status_counts = (
            additional_interview_df.groupby(["Additional Interviews", "Status"], dropna=False)
            .size()
            .reset_index(name="count")
        )

        for _, row in status_counts.iterrows():
            sources.append(node_index("Additional Interviews", row["Additional Interviews"]))
            targets.append(node_index("Status", row["Status"]))
            values.append(row["count"])

    node_colors = [node_color(node_key) for node_key in node_keys]
    link_colors = [transparent_link_color(node_colors[target]) for target in targets]

    fig = go.Figure(
        data=[
            go.Sankey(
                arrangement="snap",
                node={
                    "label": labels,
                    "color": node_colors,
                    "align": "left",
                    "pad": 18,
                    "thickness": 16,
                    "line": {"color": "rgba(0,0,0,0.25)", "width": 0.5},
                },
                link={
                    "source": sources,
                    "target": targets,
                    "value": values,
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


def build_resume_hr_screen_figure(df: pd.DataFrame) -> go.Figure:
    hr_df = clean_flow_values(df[["Resume Score"] + SANKEY_COLUMNS], SANKEY_COLUMNS)
    hr_df["Resume Type"] = hr_df["Resume Score"].notna().map(
        {True: "Customized Resume", False: "Standard Resume"}
    )
    hr_terminal_mask = hr_df["Status"].isin(HR_TERMINAL_STATUSES) | hr_df["HR Screen"].eq("False")
    hr_df.loc[hr_terminal_mask, "HR Screen"] = hr_df.loc[hr_terminal_mask, "Status"]
    hr_df.loc[hr_terminal_mask, "HR Screen"] = hr_df.loc[hr_terminal_mask, "HR Screen"].replace(
        HR_TERMINAL_LABELS
    )
    hr_df["HR Screen"] = hr_df["HR Screen"].replace({"True": "HR Screen"})

    counts = (
        hr_df.groupby(["Resume Type", "HR Screen"], dropna=False)
        .size()
        .reset_index(name="count")
    )
    counts["percent"] = counts["count"] / counts.groupby("Resume Type")["count"].transform("sum")

    resume_order = ["Standard Resume", "Customized Resume"]
    preferred_hr_screen_order = [
        "HR Screen",
        "Awaiting Next Step",
        "Did Not Hear Back",
        "Not Selected",
        "Declined",
        "Unknown",
    ]
    observed_hr_screens = sorted(counts["HR Screen"].unique())
    hr_screen_order = [value for value in preferred_hr_screen_order if value in observed_hr_screens] + [
        value for value in observed_hr_screens if value not in preferred_hr_screen_order
    ]

    fig = go.Figure()
    for hr_screen in hr_screen_order:
        hr_counts = (
            counts[counts["HR Screen"].eq(hr_screen)]
            .set_index("Resume Type")
            .reindex(resume_order)
            .fillna({"count": 0, "percent": 0})
            .reset_index()
        )
        hr_counts["count"] = hr_counts["count"].astype(int)
        fig.add_trace(
            go.Bar(
                name=hr_screen,
                x=hr_counts["Resume Type"],
                y=hr_counts["percent"],
                marker={"color": status_color(hr_screen) if hr_screen in STATUS_COLORS else "rgba(64, 164, 117, 0.85)"},
                customdata=hr_counts["count"],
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
    score_df = df[["Parsed Date", "HR Screen", "Resume Score", "Status"]].copy()
    score_df["HR Screen"] = score_df["HR Screen"].fillna("Unknown").astype(str).str.strip()
    score_df["Resume Score"] = pd.to_numeric(score_df["Resume Score"], errors="coerce")
    score_df["Status"] = score_df["Status"].fillna("Unknown").astype(str).str.strip()
    score_df["Status"] = score_df["Status"].replace({"": "Unknown", "nan": "Unknown"})
    score_df["Status"] = score_df["Status"].replace(STATUS_BUCKETS)

    recent_cutoff = date.today() - timedelta(days=14)
    recent_unresolved_mask = (
        score_df["Parsed Date"].dt.date.ge(recent_cutoff)
        & ~score_df["HR Screen"].eq("True")
        & ~score_df["Status"].eq("Not Selected")
    )
    score_df = score_df[~recent_unresolved_mask]
    score_df = score_df[
        score_df["HR Screen"].isin(["True", "False"])
        & score_df["Resume Score"].notna()
    ]

    fig = go.Figure()
    for hr_screen in ["False", "True"]:
        hr_scores = score_df[score_df["HR Screen"].eq(hr_screen)]["Resume Score"]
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
                line={"color": "rgba(64, 164, 117, 0.85)" if hr_screen == "True" else "rgba(205, 82, 82, 0.85)"},
                fillcolor="rgba(64, 164, 117, 0.25)" if hr_screen == "True" else "rgba(205, 82, 82, 0.25)",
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


st.set_page_config(page_title="Job Applications in 2026", layout="wide")
st.title("Job Applications in 2026")

if not CSV_PATH.exists():
    st.error(f"CSV file not found: {CSV_PATH.resolve()}")
    st.stop()

applications = load_applications(CSV_PATH)

required_columns = ["Company", "Date", "Parsed Date", "Resume Score"] + SANKEY_COLUMNS + FILTER_COLUMNS
missing_columns = [column for column in required_columns if column not in applications.columns]
if missing_columns:
    st.error(f"Missing columns in CSV: {missing_columns}")
    st.stop()

chart_df = applications[
    applications["Company"].notna() & applications["Company"].astype(str).str.strip().ne("")
].copy()
chart_df = chart_df[chart_df["Parsed Date"].dt.date.ge(START_DATE)].copy()
for filter_column in FILTER_COLUMNS:
    chart_df[f"{filter_column} Filter"] = chart_df[filter_column].map(clean_filter_label)

valid_dates = chart_df["Parsed Date"].dropna()
if valid_dates.empty:
    st.error("No valid dates were found in the Date column.")
    st.stop()

min_date = max(valid_dates.min().date(), START_DATE)
max_date = date.today()

with st.sidebar:
    st.header("Filters")

    selected_date_range = st.slider(
        "Date range",
        value=(min_date, max_date),
        min_value=min_date,
        max_value=max_date,
    )

    resume_score_filter = st.radio(
        "Resume Score",
        ["All applications", "Customized Resume", "Standard Resume"],
    )

    referral_filter = st.multiselect(
        "Referral",
        sorted(chart_df["Referral Filter"].unique()),
        default=sorted(chart_df["Referral Filter"].unique()),
    )

    cover_letter_filter = st.multiselect(
        "Cover Letter",
        sorted(chart_df["Cover Letter Filter"].unique()),
        default=sorted(chart_df["Cover Letter Filter"].unique()),
    )

if len(selected_date_range) == 2:
    start_date, end_date = selected_date_range
else:
    start_date = end_date = selected_date_range[0]

filtered_df = chart_df[
    chart_df["Parsed Date"].dt.date.between(start_date, end_date)
].copy()

filtered_df = filtered_df[
    filtered_df["Referral Filter"].isin(referral_filter)
    & filtered_df["Cover Letter Filter"].isin(cover_letter_filter)
]

if resume_score_filter == "Customized Resume":
    filtered_df = filtered_df[filtered_df["Resume Score"].notna()]
elif resume_score_filter == "Standard Resume":
    filtered_df = filtered_df[filtered_df["Resume Score"].isna()]

metric_columns = st.columns(4)
metric_columns[0].metric("Applications", f"{len(filtered_df):,}")
metric_columns[1].metric("Companies", f"{filtered_df['Company'].nunique():,}")
metric_columns[2].metric("Customized Resume", f"{filtered_df['Resume Score'].notna().sum():,}")
metric_columns[3].metric("Standard Resume", f"{filtered_df['Resume Score'].isna().sum():,}")

if filtered_df.empty:
    st.warning("No applications match the selected filters.")
    st.stop()

st.plotly_chart(build_sankey_figure(filtered_df), use_container_width=True)

with st.expander("Filtered data"):
    st.dataframe(
        filtered_df.drop(
            columns=["Parsed Date", "Referral Filter", "Cover Letter Filter"]
        ).sort_values("Date", ascending=False),
        use_container_width=True,
        hide_index=True,
    )

st.plotly_chart(build_resume_hr_screen_figure(filtered_df), use_container_width=True)
if resume_score_filter != "Standard Resume":
    st.plotly_chart(build_resume_score_hr_screen_box_figure(filtered_df), use_container_width=True)
