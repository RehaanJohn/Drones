"""Test the QR controller integration without opening a camera."""
import json
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from Drone_Controller import DroneController


class QRScanTests(unittest.TestCase):
    def test_returns_final_content_and_stops_scanner(self):
        process = Mock()
        process.poll.return_value = None

        def launch(command, **kwargs):
            self.assertIn("--competition", command)
            self.assertIn("--no-preview", command)
            output = Path(command[command.index("--output") + 1])
            records = [
                {"type": "decoded", "data": "https://example.com/code"},
                {"type": "result", "status": "resolution_failed", "content": None},
                {"type": "result", "status": "ok", "content": "12"},
            ]
            output.write_text("".join(json.dumps(record) + "\n" for record in records))
            return process

        with patch("Drone_Controller.subprocess.Popen", side_effect=launch):
            self.assertEqual(DroneController().scan_qr(), "12")
        process.wait.assert_called_once_with(timeout=5)

    def test_timeout_stops_scanner_and_reports_no_result(self):
        process = Mock()
        process.poll.return_value = None
        with patch("Drone_Controller.subprocess.Popen", return_value=process):
            with self.assertRaises(TimeoutError):
                DroneController().scan_qr(timeout=.01)
        process.wait.assert_called_once_with(timeout=5)

    def test_exit_without_result_reports_error(self):
        process = Mock()
        process.poll.return_value = 1
        with patch("Drone_Controller.subprocess.Popen", return_value=process):
            with self.assertRaisesRegex(RuntimeError, "exited before a successful scan"):
                DroneController().scan_qr()

    def test_invalid_timeout_is_rejected(self):
        with patch("Drone_Controller.subprocess.Popen") as launch:
            with self.assertRaises(ValueError):
                DroneController().scan_qr(timeout=0)
        launch.assert_not_called()


if __name__ == "__main__":
    unittest.main()
