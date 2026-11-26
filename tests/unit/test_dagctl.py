"""Scheduled monitoring must prove a fresh successful run before validation."""

import unittest
from unittest.mock import MagicMock, call, patch

from scripts import dagctl


READ_AIRFLOW_JSON = dagctl.airflow_json


def row(run_id, state):
    """Build the run ID and state returned by the Airflow list command."""
    return {"run_id": run_id, "state": state}


class ScheduledMonitoringGateTests(unittest.TestCase):
    """Verify gate decisions against scripted Airflow run histories."""

    def setUp(self):
        """Keep subprocesses, run receipts and polling isolated."""
        self.airflow = self.enterContext(patch.object(dagctl, "airflow"))
        self.list_runs = self.enterContext(patch.object(dagctl, "airflow_json"))
        self.record = self.enterContext(patch.object(dagctl, "record_run"))
        self.failure = self.enterContext(patch.object(dagctl, "print_failure"))
        self.sleep = self.enterContext(patch.object(dagctl.time, "sleep"))

    def test_fresh_failure_blocks_even_when_success_is_visible(self):
        """Do not mask a new scheduled failure with a later green row."""
        stale = row("scheduled__2026-11-20", "success")
        failed = row("scheduled__2026-11-21T01:00:00", "failed")
        successful = row("scheduled__2026-11-21T01:05:00", "success")
        self.list_runs.side_effect = [[stale], [stale, successful, failed]]

        with self.assertRaises(SystemExit) as rejected:
            dagctl.wait_scheduled("phishing_monitoring", 30)

        self.assertEqual(rejected.exception.code, 1)
        self.record.assert_called_once_with("phishing_monitoring", failed["run_id"], "failed")
        self.failure.assert_called_once_with("phishing_monitoring", failed["run_id"])

    def test_manual_and_stale_success_do_not_replace_fresh_success(self):
        """Wait for a successful scheduled run created after the baseline."""
        stale = row("scheduled__2026-11-20", "success")
        manual = row("manual__2026-11-21", "success")
        fresh = "scheduled__2026-11-21"
        self.list_runs.side_effect = [
            [stale],
            [stale, manual, row(fresh, "running")],
            [stale, manual, row(fresh, "success")],
        ]

        dagctl.wait_scheduled("phishing_monitoring", 30)

        self.record.assert_called_once_with("phishing_monitoring", fresh, "success")
        self.failure.assert_not_called()
        self.sleep.assert_called_once()

    def test_stale_success_alone_times_out(self):
        """Fail when the initial history still contains the only green row."""
        self.list_runs.return_value = [row("scheduled__2026-11-20", "success")]
        with patch.object(dagctl.time, "time", side_effect=[0, 1, 31]):
            with self.assertRaisesRegex(SystemExit, "No successful scheduled run"):
                dagctl.wait_scheduled("phishing_monitoring", 30)

        self.record.assert_not_called()

    def test_baseline_is_read_before_the_command_unpauses_the_dag(self):
        """Capture the initial history before another scheduled run can appear."""
        events = MagicMock()
        events.attach_mock(self.list_runs, "list_runs")
        events.attach_mock(self.airflow, "airflow")
        self.list_runs.side_effect = [[], [row("scheduled__2026-11-21", "success")]]

        dagctl.wait_scheduled("phishing_monitoring", 30, unpause=True)

        self.assertEqual(events.mock_calls[0].args, ("dags", "list-runs", "phishing_monitoring"))
        self.assertEqual(events.mock_calls[1], call.airflow("dags", "unpause", "phishing_monitoring"))
        self.record.assert_called_once_with("phishing_monitoring", "scheduled__2026-11-21", "success")

    def test_unreadable_baseline_does_not_unpause(self):
        """An invalid run list prevents any state-changing Airflow command."""
        self.airflow.return_value = "Airflow emitted a warning and no run table"
        with patch.object(dagctl, "airflow_json", READ_AIRFLOW_JSON):
            with self.assertRaisesRegex(RuntimeError, "valid JSON"):
                dagctl.wait_scheduled("phishing_monitoring", 30, unpause=True)

        self.airflow.assert_called_once_with("dags", "list-runs", "phishing_monitoring", "-o", "json")
        self.record.assert_not_called()


if __name__ == "__main__":
    unittest.main()
