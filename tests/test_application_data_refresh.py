"""Automatic updates must remain local, safe to retry, and content-versioned."""

import csv
from datetime import date
import json
import os
from pathlib import Path
import shutil
import uuid
import unittest
from unittest.mock import patch

import job_application_data_refresh as refresh
import match_job_application_to_job_posting as matching


class ApplicationRefreshTests(unittest.TestCase):
    def setUp(self):
        workspace = Path(__file__).resolve().parents[1]
        root = workspace / (".matching-test-" + uuid.uuid4().hex)
        root.mkdir()

        def cleanup():
            target = root.resolve()
            assert target.parent == workspace and target.name.startswith(".matching-test-")
            shutil.rmtree(target)

        self.addCleanup(cleanup)
        (root / "data").mkdir()
        self.paths = refresh.MatchingPaths.for_project(root)
        self.paths.aliases.write_text("[]", encoding="utf-8")
        self.paths.postings.write_text(
            "BEGIN JOB DESCRIPTION 0001\nCompany: Example Company\nJob title: Data Scientist\n"
            "Application date: 2026-01-05\nSource file: Example Company - Data Scientist.pdf\n"
            + "-" * 80 + "\nBuild predictive models and analyze business data.\nEND JOB DESCRIPTION 0001\n",
            encoding="utf-8",
        )
        with self.paths.categorizations.open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=matching.FIELDS)
            writer.writeheader()
            writer.writerow({"Posting ID": "1", "Company": "Example Company", "Job title": "Data Scientist",
                             "Application date": "2026-01-05", "Role archetype": "Analytics Leader",
                             "Final classification": "Analytics Leader"})
        self.write_tracker("Not Selected")

    def write_tracker(self, status):
        with self.paths.tracker.open("w", encoding="utf-8-sig", newline="") as handle:
            row = {"Date": "2026.01.05", "Company": "Example Company", "Position Name": "Data Scientist",
                   "Job ID": "", "Job Posting": "Example Company - Data Scientist.pdf", "Status": status,
                   "HR\nScreen": "False", "Additional Interviews": "False", "ATS": "Workday",
                   "Resume Score": "90", "Tailored Resume": "False", "Referral": "False", "Cover Letter": "False"}
            writer = csv.DictWriter(handle, fieldnames=list(row))
            writer.writeheader()
            writer.writerow(row)

    def read_output(self):
        with self.paths.output.open(encoding="utf-8-sig", newline="") as handle:
            return list(csv.DictReader(handle))

    def test_matching_works_with_api_modules_unavailable_and_skips_unchanged_data(self):
        with patch.dict("sys.modules", {"openai": None, "categorize_job_postings_w_llm": None}):
            first = refresh.refresh_application_matches(self.paths)
            self.assertTrue(first.refreshed)
            row = self.read_output()[0]
            self.assertEqual(row["Link status"], "Matched")
            self.assertEqual(row["Posting Final classification"], "Analytics Leader")
            before = self.paths.output.stat().st_mtime_ns
            with patch.object(refresh, "_run_local_matching", side_effect=AssertionError("Matching should be skipped")):
                second = refresh.refresh_application_matches(self.paths)
            self.assertFalse(second.refreshed)
            self.assertEqual(first.output_version, second.output_version)
            self.assertEqual(before, self.paths.output.stat().st_mtime_ns)

    def test_replacement_with_same_filename_size_and_timestamp_refreshes_matches(self):
        first = refresh.refresh_application_matches(self.paths)
        previous_revision = refresh.observed_data_revision(self.paths)
        before = self.paths.tracker.stat()
        self.write_tracker("Interviewing")
        self.assertEqual(before.st_size, self.paths.tracker.stat().st_size)
        os.utime(self.paths.tracker, ns=(before.st_atime_ns, before.st_mtime_ns))
        self.assertNotEqual(refresh.observed_data_revision(self.paths), previous_revision)
        second = refresh.refresh_application_matches(self.paths)
        self.assertTrue(second.refreshed)
        self.assertNotEqual(first.output_version, second.output_version)
        self.assertEqual(self.read_output()[0]["Status"], "Interviewing")

    def test_missing_saved_results_never_fall_back_to_categorization(self):
        self.paths.output.write_bytes(b"previous output")
        self.paths.categorizations.unlink()
        with patch.object(refresh, "_run_local_matching", side_effect=AssertionError("Must not run")):
            with self.assertRaises(FileNotFoundError):
                refresh.refresh_application_matches(self.paths)
        self.assertEqual(self.paths.output.read_bytes(), b"previous output")

    def test_incompatible_saved_results_preserve_output(self):
        self.paths.output.write_bytes(b"previous output")
        text = self.paths.categorizations.read_text(encoding="utf-8-sig")
        self.paths.categorizations.write_text(text.replace("Example Company", "Different Company"), encoding="utf-8-sig")
        with self.assertRaisesRegex(ValueError, "metadata differs"):
            refresh.refresh_application_matches(self.paths)
        self.assertEqual(self.paths.output.read_bytes(), b"previous output")
        self.assertFalse(self.paths.state.exists())

    def test_changing_input_does_not_publish_stale_or_partial_matches(self):
        self.paths.output.write_bytes(b"previous output")
        run = refresh._run_local_matching

        def replace_during_run(paths, destination):
            run(paths, destination)
            self.write_tracker("Interviewing")

        with patch.object(refresh, "_run_local_matching", side_effect=replace_during_run):
            with self.assertRaises(refresh.DataChangingError):
                refresh.refresh_application_matches(self.paths)
        self.assertEqual(self.paths.output.read_bytes(), b"previous output")
        self.assertFalse(self.paths.state.exists())
        self.assertEqual(list(self.paths.output.parent.glob(".matching-*.csv")), [])
        self.assertTrue(refresh.refresh_application_matches(self.paths).refreshed)

    def test_failed_update_can_be_retried_and_lock_prevents_overlapping_runs(self):
        self.paths.output.write_bytes(b"previous output")
        with patch.object(refresh, "_run_local_matching", side_effect=ValueError("incomplete CSV")):
            with self.assertRaises(ValueError):
                refresh.refresh_application_matches(self.paths)
        self.assertEqual(self.paths.output.read_bytes(), b"previous output")
        with refresh._output_lock(self.paths.lock):
            with self.assertRaises(refresh.MatchingBusyError):
                refresh.refresh_application_matches(self.paths)
        self.assertTrue(refresh.refresh_application_matches(self.paths).refreshed)

    def test_missing_output_is_rebuilt_and_dashboard_cache_reads_the_new_version(self):
        from app import load_applications

        first = refresh.refresh_application_matches(self.paths)
        old = load_applications(self.paths.output, first.output_version, date(2026, 12, 2))
        self.paths.output.unlink()
        self.write_tracker("Interviewing")
        second = refresh.refresh_application_matches(self.paths)
        new = load_applications(self.paths.output, second.output_version, date(2026, 12, 2))
        self.assertTrue(second.refreshed)
        self.assertEqual(old["Status"].iloc[0], "Not Selected")
        self.assertEqual(new["Status"].iloc[0], "Interviewing")
        state = json.loads(self.paths.state.read_text(encoding="utf-8"))
        self.assertEqual(state["output"], second.output_version)


class DataMonitorTests(unittest.TestCase):
    def test_monitor_reruns_once_for_a_new_revision(self):
        import app

        monitor = getattr(app.monitor_application_data, "__wrapped__")
        state = {}
        with patch.object(app.st, "session_state", state), patch.object(app.st, "rerun") as rerun:
            with patch.object(app, "observed_data_revision", return_value="first"):
                monitor()
                rerun.assert_not_called()
            with patch.object(app, "observed_data_revision", return_value="replacement"):
                monitor()
                rerun.assert_called_once()
                monitor()
                rerun.assert_called_once()
        self.assertEqual(state["application_data_revision"], "replacement")

    def test_monitor_retries_an_interrupted_update(self):
        import app

        monitor = getattr(app.monitor_application_data, "__wrapped__")
        state = {"application_data_revision": "same", "matching_retry": True}
        with patch.object(app.st, "session_state", state), patch.object(app.st, "rerun") as rerun:
            with patch.object(app, "observed_data_revision", return_value="same"):
                monitor()
                rerun.assert_called_once()


if __name__ == "__main__":
    unittest.main()
