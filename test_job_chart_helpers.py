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

import job_chart_helpers as charts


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

        config = tomllib.loads((Path(__file__).parent / ".streamlit/config.toml").read_text())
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
    def test_cards_use_stage_denominators_and_escape_labels(self):
        import plotly.graph_objects as go

        fig = go.Figure(go.Sankey(
            node=dict(customdata=["All applications", "HR Screen", "Not Selected <test>", "Offer Accepted"],
                      color=[charts.THEME.blue] * 4),
            link=dict(source=[0, 0, 1], target=[1, 2, 3], value=[2, 8, 1]),
        ))
        html = charts.mobile_application_flow_html(fig)
        self.assertEqual(html.count('<section class="mobile-flow-card">'), 2)
        self.assertIn('<strong>20%</strong>', html)
        self.assertIn('<strong>100%</strong>', html)
        self.assertIn('Not Selected &lt;test&gt;', html)
        self.assertNotIn('Not Selected <test>', html)

    def test_empty_flow_has_no_empty_stage_cards(self):
        import plotly.graph_objects as go

        fig = go.Figure(go.Sankey(node=dict(customdata=["All applications"], color=[charts.THEME.blue]),
                                 link=dict(source=[], target=[], value=[])))
        self.assertNotIn('<section', charts.mobile_application_flow_html(fig))


if __name__ == "__main__":
    unittest.main()
