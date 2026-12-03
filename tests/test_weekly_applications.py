"""Weekly dot counts and progress must agree with the application-flow rules."""

from datetime import date
import unittest

import pandas as pd

import app


class WeeklyApplicationTests(unittest.TestCase):
    def sample(self):
        return pd.DataFrame({
            "Parsed Date": pd.to_datetime(["2026-11-23"] * 7 + ["2026-11-29", "2026-11-30"]),
            "HR Screen": [False, False, False, True, True, True, False, False, True],
            "Additional Interviews": [False, False, False, False, True, True, False, False, True],
            "Status": ["Application Submitted", "Did Not Hear Back", "Not Selected", "Not Selected",
                       "Not Selected", "Offer Accepted", "Declined", None, "Did Not Hear Back"],
        })

    def test_one_dot_per_application_and_sunday_saturday_weeks(self):
        rows = self.sample()
        original = rows.copy(deep=True)
        dots = app.prepare_weekly_application_dots(rows)
        self.assertEqual(len(dots), len(rows))
        counts = dots.groupby("week").size().to_dict()
        self.assertEqual(counts, {pd.Timestamp("2026-11-22"): 7, pd.Timestamp("2026-11-29"): 2})
        self.assertTrue(dots["dot_date"].dt.day_of_week.eq(2).all())
        self.assertEqual(dots.loc[0, "dot_date"], pd.Timestamp("2026-11-25"))
        self.assertEqual(dots.loc[7, "dot_date"], pd.Timestamp("2026-12-02"))
        for _, group in dots.groupby("week"):
            self.assertEqual(sorted(group["dot_level"]), list(range(1, len(group) + 1)))
        pd.testing.assert_frame_equal(rows, original)

    def test_progress_and_colors_follow_sankey_rules(self):
        dots = app.prepare_weekly_application_dots(self.sample())
        expected = {
            0: ("Awaiting next step", app.STATUS_COLORS["Awaiting Next Step"]),
            1: ("Did not hear back", app.STATUS_COLORS["Did Not Hear Back"]),
            2: ("Not selected", app.STATUS_COLORS["Not Selected"]),
            3: ("HR screen", app.NODE_COLORS["HR Screen"]),
            4: ("Additional interviews", app.NODE_COLORS["Additional Interviews"]),
            5: ("Offer accepted", app.STATUS_COLORS["Offer Accepted"]),
            6: ("Declined", app.STATUS_COLORS["Declined"]),
            7: ("HR screen: Unknown", app.STATUS_COLORS["Unknown"]),
            8: ("Did not hear back", app.STATUS_COLORS["Did Not Hear Back"]),
        }
        for index, (label, color) in expected.items():
            self.assertEqual(dots.loc[index, "progress"], label)
            self.assertEqual(dots.loc[index, "progress_color"], color)

    def test_filtered_rows_and_empty_weeks_are_preserved(self):
        rows = self.sample().iloc[[3, 4, 5]]
        figure = app.build_weekly_application_figure(rows, date(2026, 11, 1), date(2026, 12, 6))
        data = figure.to_plotly_json()["data"]
        self.assertEqual(sum(len(trace["x"]) for trace in data), 3)
        self.assertEqual(max(value for trace in data for value in trace["y"]), 3)
        self.assertLessEqual(pd.Timestamp(figure.layout.xaxis.range[0]), pd.Timestamp("2026-11-01"))
        self.assertGreater(pd.Timestamp(figure.layout.xaxis.range[1]), pd.Timestamp("2026-12-01"))


    def test_travel_shading_follows_selected_dates(self):
        self.assertIsNone(app.tokyo_trip_overlap(date(2026, 1, 1), date(2026, 2, 24)))
        self.assertIsNone(app.tokyo_trip_overlap(date(2026, 3, 14), date(2026, 12, 1)))
        figure = app.build_weekly_application_figure(self.sample(), date(2026, 1, 1), date(2026, 12, 1))
        shade = next(shape for shape in figure.layout.shapes if shape.type == "rect")
        self.assertEqual(shade.x0, "2026-02-26")
        self.assertEqual(shade.x1, "2026-03-14")
        self.assertEqual(shade.layer, "below")
        self.assertEqual(shade.yref, "paper")
        self.assertEqual((shade.y0, shade.y1), (0, 0.80))
        partial = app.build_weekly_application_figure(self.sample(), date(2026, 3, 1), date(2026, 3, 5))
        self.assertEqual(partial.layout.shapes[0].x0, "2026-03-01")
        self.assertEqual(partial.layout.shapes[0].x1, "2026-03-06")
        outside = app.build_weekly_application_figure(self.sample(), date(2026, 4, 1), date(2026, 12, 1))
        self.assertFalse(any(shape.type == "rect" for shape in outside.layout.shapes))


    def test_walgreens_reference_follows_selected_dates(self):
        figure = app.build_weekly_application_figure(self.sample(), date(2026, 9, 1), date(2026, 10, 1))
        data = figure.to_plotly_json()["data"]
        line = next(trace for trace in data if trace.get("name") == "First work day at Walgreens")
        self.assertEqual(line["x"], ["2026-09-14", "2026-09-14"])
        self.assertEqual(line["line"]["color"], app.THEME.blue)
        self.assertEqual(line["mode"], "lines+markers")
        self.assertEqual(line["marker"]["size"], [0, 6])
        self.assertEqual(line["marker"]["color"], app.THEME.blue)
        self.assertEqual(line["zorder"], 0)
        self.assertTrue(all(trace["zorder"] > line["zorder"] for trace in data if trace["mode"] == "markers"))
        self.assertTrue(any(a.text == "First work day<br>at Walgreens" for a in figure.layout.annotations))
        outside = app.build_weekly_application_figure(self.sample(), date(2026, 10, 1), date(2026, 12, 1))
        self.assertEqual(len(outside.layout.shapes), 0)


if __name__ == "__main__":
    unittest.main()
