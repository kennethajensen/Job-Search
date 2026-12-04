"""Regression checks for shared application definitions and chart components."""

from dataclasses import replace
from io import StringIO
import unittest
from unittest.mock import patch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

import style_helpers as charts


class ChartDataTests(unittest.TestCase):
    def load_rows(self, rows):
        return charts.load_chart_data(StringIO(pd.DataFrame(rows).to_csv(index=False)))

    def test_shared_denominators_missing_scores_and_stage_precedence(self):
        data = self.load_rows({
            "Posting Final classification": [" Alpha ", "Alpha", "Beta", "  ", None],
            "Resume Score": [90, None, 80, 70, 95],
            "HR\nScreen": [" TRUE ", "false", "true", "true", "false"],
            "Additional Interviews": ["true", "false", "false", "false", "false"],
            "Status": ["Offer Accepted", "Not Selected", "Interviewing", "", ""],
        })
        self.assertEqual(len(data.applications), 5)
        self.assertEqual(len(data.processed), 3)
        self.assertEqual(data.applications["category"].iloc[3:].tolist(), [charts.NOT_PROCESSED] * 2)
        self.assertEqual(data.summary.loc["Alpha", "applications"], 2)
        self.assertEqual(data.summary.loc["Alpha", "scored"], 1)
        self.assertEqual(data.summary.loc["Alpha", "median_score"], 90)
        self.assertEqual(data.summary.loc["Alpha", "screen_pct"], 50)
        self.assertAlmostEqual(data.overall_screen_rate, 200 / 3)
        self.assertEqual(data.processed["stage"].tolist(), ["Offer accepted", "No HR screen", "HR screen"])

    def test_tied_counts_have_stable_role_numbers_after_input_reordering(self):
        rows = {
            "Posting Final classification": ["Zulu", "Alpha", "Beta", "Beta"],
            "Resume Score": [90, 80, 75, 85],
            "HR\nScreen": [False, True, False, True],
            "Additional Interviews": [False] * 4,
            "Status": [""] * 4,
        }
        first = self.load_rows(rows)
        second = self.load_rows({key: list(reversed(values)) for key, values in rows.items()})
        self.assertEqual(first.role_order, ["Beta", "Alpha", "Zulu"])
        self.assertEqual(first.role_order, second.role_order)
        self.assertEqual(first.bar_order, first.role_order[::-1])


class DrawingTests(unittest.TestCase):
    def setUp(self):
        self.theme_patch = patch.object(charts, "THEME", replace(charts.THEME, font="DejaVu Sans"))
        self.theme_patch.start()
        self.rc = plt.rc_context()
        self.rc.__enter__()
        charts.apply_theme()

    def tearDown(self):
        plt.close("all")
        self.rc.__exit__(None, None, None)
        self.theme_patch.stop()

    def test_header_summary_boxes_have_equal_top_and_right_margins(self):
        fig, _ = charts.new_chart("scores")
        boxes = [charts.add_summary_box(fig, label, "12 / 34", charts.THEME.blue, (x, 0.9))
                 for label, x in [("Short", 0.7), ("Longer summary label", 0.9)]]
        for width, dpi in [(14, 100), (18, 300)]:
            fig.set_size_inches(width, 6)
            fig.set_dpi(dpi)
            charts.align_header_summary_boxes(fig)
            renderer = charts.get_renderer(fig)
            bounds = [box.patch.get_window_extent(renderer) for box in boxes]
            expected_margin = renderer.points_to_pixels(charts.THEME.outer_padding / 2)
            self.assertAlmostEqual(fig.bbox.width - bounds[-1].x1, expected_margin)
            for bound in bounds:
                self.assertAlmostEqual(fig.bbox.height - bound.y1, expected_margin)
            self.assertAlmostEqual(bounds[1].x0 - bounds[0].x1,
                                   renderer.points_to_pixels(charts.THEME.summary_gap))

    def test_bottom_margin_matches_for_axis_labels_and_captions(self):
        for with_caption in (False, True):
            fig, ax = charts.new_chart("scores")
            ax.set_xlabel("Resume score")
            if with_caption:
                fig.subplots_adjust(bottom=0.3)
                fig.text(0.035, 0.02, "Caption", fontsize=charts.THEME.small_size)
            charts.align_chart_bottom_margin(fig)
            renderer = charts.get_renderer(fig)
            bottom = fig.get_tightbbox(renderer).y0 * fig.dpi
            self.assertAlmostEqual(bottom, renderer.points_to_pixels(charts.THEME.outer_padding / 2),
                                   delta=0.1)

    def test_equal_width_boxes_keep_alignment_when_dpi_changes(self):
        fig, ax = charts.new_chart("scores")
        labels = charts.add_value_box_columns(ax, [(["0/4", "12/99", "1/23"], 65)])
        for dpi in (100, 200):
            fig.set_dpi(dpi)
            fig.canvas.draw()
            renderer = charts.get_renderer(fig)
            boxes = [label.get_bbox_patch().get_window_extent(renderer) for label in labels]
            self.assertLess(max(box.width for box in boxes) - min(box.width for box in boxes), 0.01)
            self.assertLess(max(box.x1 for box in boxes) - min(box.x1 for box in boxes), 0.01)
            for label, box in zip(labels, boxes):
                self.assertGreaterEqual(box.width, label.get_window_extent(renderer).width)
                self.assertEqual(label.get_fontfamily(), [charts.THEME.font])

    def test_ratio_box_stays_attached_to_axes_after_resize(self):
        fig, ax = charts.new_chart("bar")
        box = charts.add_summary_box(fig, "Processed applications", "308 / 461", charts.THEME.blue,
                                    (1, 1), ax=ax, offset=(-7.5, 30), alignment=(1, 0.5), padding=0.75)
        for width in (14, 18):
            fig.set_size_inches(width, 6)
            fig.canvas.draw()
            right_edge = box.patch.get_window_extent(charts.get_renderer(fig)).x1
            self.assertAlmostEqual(right_edge, ax.bbox.x1, places=5)

    def test_short_and_zero_bars_do_not_overstate_values(self):
        fig, ax = charts.new_chart("bar")
        patch = charts.draw_pill(ax, 0, 0.1, 1, 0.2, charts.THEME.blue)
        assert patch is not None
        vertices = np.asarray(patch.get_path().vertices)
        self.assertLessEqual(float(vertices[:, 0].max()), 0.1 + 1e-10)
        self.assertIsNone(charts.draw_pill(ax, 1, 0, 1, 0.2, charts.THEME.blue))


class DashboardStyleTests(unittest.TestCase):
    def test_dashboard_typography_uses_shared_theme_sizes(self):
        with patch.object(charts, "THEME", replace(charts.THEME, body_size=18, secondary_size=13)):
            css = charts.dashboard_style_css()
        self.assertIn(":root { font-size: 18px;", css)
        self.assertIn('font-size: 13px; opacity: 1;', css)

    def test_shared_style_preserves_chart_data_and_axis_limits(self):
        import plotly.graph_objects as go

        fig = go.Figure(go.Bar(x=[0, 0.2], y=["A", "B"], orientation="h"))
        fig.update_xaxes(range=[0, 0.3])
        data_before = fig.to_plotly_json()["data"]
        charts.style_plotly_figure(fig)
        self.assertEqual(fig.to_plotly_json()["data"], data_before)
        self.assertEqual(tuple(fig.layout.xaxis.range), (0, 0.3))
        self.assertEqual(fig.layout.font.color, charts.THEME.text)
        self.assertEqual(fig.layout.title.font.size, charts.THEME.dashboard_title_size_px)

    def test_native_streamlit_colors_match_shared_theme(self):
        import tomllib
        from pathlib import Path

        config = tomllib.loads((Path(__file__).resolve().parents[1] / ".streamlit/config.toml").read_text())
        theme = config["theme"]
        for key, value in {
            "textColor": charts.THEME.text,
            "greenTextColor": charts.THEME.positive_text,
            "greenBackgroundColor": charts.THEME.positive_background,
            "redTextColor": charts.THEME.negative_text,
            "redBackgroundColor": charts.THEME.negative_background,
        }.items():
            self.assertEqual(theme[key], value)


class MobileFlowTests(unittest.TestCase):
    def test_stage_charts_use_stage_denominators(self):
        import plotly.graph_objects as go

        fig = go.Figure(go.Sankey(
            node=dict(customdata=["All applications", "HR Screen", "Not Selected <test>", "Offer Accepted"],
                      color=[charts.THEME.blue] * 4),
            link=dict(source=[0, 0, 1], target=[1, 2, 3], value=[2, 8, 1]),
        ))
        stages = charts.build_stage_flow_figures(fig)
        self.assertEqual(len(stages), 2)
        first = stages[0].to_plotly_json()
        second = stages[1].to_plotly_json()
        self.assertEqual(first["data"][-1]["x"], [0.8, 0.2])
        self.assertEqual(second["data"][-1]["x"], [1.0])
        self.assertIn("2/10 applications (20%)", first["data"][-1]["hovertext"][1])
        self.assertIn("1/1 applications (100%)", second["data"][-1]["hovertext"][0])
        self.assertTrue(all(trace["type"] == "bar" for trace in first["data"]))

    def test_empty_flow_has_no_empty_stage_cards(self):
        import plotly.graph_objects as go

        fig = go.Figure(go.Sankey(node=dict(customdata=["All applications"], color=[charts.THEME.blue]),
                                 link=dict(source=[], target=[], value=[])))
        self.assertEqual(charts.build_stage_flow_figures(fig), [])


class SharedPlotlyBarTests(unittest.TestCase):
    def test_circular_caps_and_true_values_are_preserved(self):
        fig = charts.build_ats_role_style_figure(
            "HR screen rate by role", ["Alpha", "Beta"], [0, 0.2], ["0%", "20%"],
            ["Alpha: 0/2", "Beta: 1/5"], 0.3, show_zero_rates=True,
        )
        data = fig.to_plotly_json()["data"]
        self.assertEqual(len(data), 3)
        self.assertTrue(all(trace["marker"]["cornerradius"] == "50%" for trace in data[:2]))
        self.assertEqual(data[0]["x"], [0.3, 0.3])
        self.assertEqual(data[0]["base"], 0)
        self.assertEqual(data[1]["base"], 0)
        self.assertEqual(data[1]["x"][1], 0.2)
        self.assertGreater(data[1]["x"][0], 0)
        self.assertEqual(data[-1]["x"], [0, 0.2])


class SentenceCaseTests(unittest.TestCase):
    def test_names_abbreviations_and_generic_headings(self):
        cases = {
            "Job Applications in 2026": "Job applications in 2026",
            "Initial classification": "Initial categorization",
            "Classified postings": "Categorized postings",
            "Posting Final classification": "Posting final categorization",
            "Reclassifying roles": "Recategorizing roles",
            "Resume scores: LinkedIn vs. other ATS": "Resume scores: LinkedIn vs. other ATS",
            "Applications: additional interviews": "Applications: Additional interviews",
            "Application flow: All applications → HR screen → additional interviews → result":
                "Application flow: All applications → HR screen → Additional interviews → Result",
            "applications -> HR screen => offer accepted": "Applications -> HR screen => Offer accepted",
            "applications → <b>additional interviews</b>": "Applications → <b>Additional interviews</b>",
            "applications → iCIMS": "Applications → iCIMS",
            "HR Screen Rate by Resume Type": "HR screen rate by resume type",
            "AI/ML Technical Specialist": "AI/ML technical specialist",
            "LinkedIn vs. Other Applicant Tracking Systems": "LinkedIn vs. other applicant tracking systems",
            "Resume Flavor: Legacy, Jobhelpers, RiseSmart": "Resume flavor: Legacy, Jobhelpers, RiseSmart",
            "Clear Company": "Clear Company",
            "iCIMS": "iCIMS",
            "Monte Carlo Pearson chi-square test": "Monte Carlo Pearson chi-square test",
        }
        for source, expected in cases.items():
            with self.subTest(source=source):
                self.assertEqual(charts.sentence_case(source), expected)


class RoleAnalysisTests(unittest.TestCase):
    def test_filtered_dataframe_controls_all_role_denominators(self):
        rows = pd.DataFrame({
            "Posting Final classification": ["AI/ML Leader", "AI/ML Leader", "Analytics Leader", None],
            "Resume Score": [90, None, 80, 99], "HR Screen": [True, False, False, True],
            "Additional Interviews": [False] * 4, "Status": [""] * 4,
        })
        data = charts.prepare_role_chart_data(rows.iloc[[0, 2, 3]])
        self.assertEqual(len(data.applications), 3)
        self.assertEqual(len(data.processed), 2)
        self.assertEqual(data.summary["application_pct"].tolist(), [50, 50])
        self.assertEqual(data.summary["screen_pct"].tolist(), [100, 0])
        self.assertEqual(data.overall_screen_rate, 50)
        self.assertEqual(data.summary["median_score"].tolist(), [90, 80])
        self.assertEqual(rows["Posting Final classification"].iloc[0], "AI/ML Leader")

    def test_degenerate_filtered_samples_do_not_claim_an_overall_result(self):
        for summary in (
            pd.DataFrame({"screens": [1], "applications": [3]}, index=["Alpha"]),
            pd.DataFrame({"screens": [0, 0], "applications": [3, 4]}, index=["Alpha", "Beta"]),
            pd.DataFrame({"screens": [3, 4], "applications": [3, 4]}, index=["Alpha", "Beta"]),
        ):
            result = charts.test_role_screen_rates(summary, n_simulations=1000)
            self.assertIsNone(result.p_value)
            self.assertIsNotNone(result.unavailable_reason)
            self.assertTrue((result.rates["ci_low"] >= 0).all())
            self.assertTrue((result.rates["ci_high"] <= 1).all())

    def test_known_extreme_pair_and_reproducible_simulation(self):
        summary = pd.DataFrame({"screens": [10, 0], "applications": [10, 10]}, index=["Alpha", "Beta"])
        first = charts.test_role_screen_rates(summary, n_simulations=1000)
        second = charts.test_role_screen_rates(summary.iloc[::-1], n_simulations=1000)
        self.assertEqual(first.p_value, second.p_value)
        assert first.p_value is not None
        assert first.cramers_v is not None
        self.assertLess(first.p_value, 0.05)
        self.assertAlmostEqual(first.cramers_v, 1)
        self.assertAlmostEqual(first.pairwise.iloc[0]["p_holm"], 2 / 184756)
        self.assertAlmostEqual(first.pairwise.iloc[0]["difference_pp"], 100)


class RoleScoreAssociationTests(unittest.TestCase):
    def test_exact_positive_and_negative_relationships(self):
        summary = pd.DataFrame({"median_score": [70, 80, 90, 100], "screen_pct": [0, 10, 20, 30]})
        positive = charts.test_role_score_association(summary)
        assert positive.rho is not None and positive.p_value is not None
        self.assertAlmostEqual(positive.rho, 1)
        self.assertAlmostEqual(positive.p_value, 1 / 24)
        self.assertEqual(positive.n_permutations, 24)
        self.assertTrue(positive.exact)
        summary["screen_pct"] = [30, 20, 10, 0]
        negative = charts.test_role_score_association(summary)
        assert negative.rho is not None and negative.p_value is not None
        self.assertAlmostEqual(negative.rho, -1)
        self.assertAlmostEqual(negative.p_value, 1)

    def test_ties_and_missing_medians(self):
        summary = pd.DataFrame({"median_score": [70, 70, 80, 90, np.nan],
                                "screen_pct": [0, 10, 20, 30, 100]})
        result = charts.test_role_score_association(summary)
        assert result.rho is not None and result.p_value is not None
        self.assertEqual(result.n_roles, 4)
        self.assertAlmostEqual(result.rho, 0.9486832980505138)
        self.assertAlmostEqual(result.p_value, 2 / 24)

    def test_small_or_constant_filtered_samples_have_no_result(self):
        for scores, rates in [([90], [10]), ([90, 90, 90], [0, 10, 20]), ([70, 80, 90], [0, 0, 0])]:
            result = charts.test_role_score_association(pd.DataFrame({"median_score": scores, "screen_pct": rates}))
            self.assertIsNone(result.p_value)
            self.assertIsNotNone(result.unavailable_reason)


class NeutralTextColorTests(unittest.TestCase):
    def test_neutrals_are_normalized_and_accents_are_preserved(self):
        for color in ("black", "gray", "#000", "#888888", "rgb(80, 80, 80)", "rgba(36,36,36,0.6)"):
            self.assertEqual(charts.neutral_text_color(color), "#242424")
            self.assertEqual(charts.neutral_text_color(color, secondary=True), "#6B6B6B")
        for color in (charts.THEME.blue, charts.THEME.bright_blue, charts.THEME.positive_text,
                      charts.THEME.negative_text, "red", "green", "blue", "#FFFFFF", "rgba(0,0,0,0)"):
            self.assertEqual(charts.neutral_text_color(color), color)
            self.assertEqual(charts.neutral_text_color(color, secondary=True), color)

    def test_chart_styling_preserves_colored_fonts(self):
        import plotly.graph_objects as go

        fig = go.Figure(go.Scatter(x=[1], y=[2], text=["1"], textfont=dict(color=charts.THEME.negative_text)))
        fig.update_layout(title=dict(text="Title", font=dict(color=charts.THEME.blue)), font=dict(color="black"))
        fig.update_xaxes(tickfont=dict(color="#999999"))
        fig.update_yaxes(title=dict(text="Rate", font=dict(color=charts.THEME.positive_text)))
        fig.add_annotation(x=1, y=2, text="Reference", font=dict(size=charts.THEME.reference_size, color="#808080"))
        charts.style_plotly_figure(fig)
        self.assertEqual(fig.layout.font.color, charts.THEME.text)
        self.assertEqual(fig.layout.title.font.color, charts.THEME.blue)
        self.assertEqual(fig.layout.xaxis.tickfont.color, charts.THEME.secondary_text)
        self.assertEqual(fig.layout.yaxis.title.font.color, charts.THEME.positive_text)
        self.assertEqual(fig.to_plotly_json()["data"][0]["textfont"]["color"], charts.THEME.negative_text)
        self.assertEqual(fig.layout.annotations[0].font.color, charts.THEME.secondary_text)


if __name__ == "__main__":
    unittest.main()
