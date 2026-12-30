import json
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from scripts.run import record_run


class RunTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.output = Path(temp.name)

    def test_repeated_runs_keep_separate_artifacts(self):
        command = [
            sys.executable, "-c",
            "import os, sys; from pathlib import Path; "
            "Path(os.environ['VLA_RUN_DIR'], 'result.txt').write_text(sys.argv[1])",
            "sample with spaces",
        ]
        for _ in range(2):
            self.assertEqual(record_run(command, self.output), 0)
        folders = list(self.output.iterdir())
        self.assertEqual(len(folders), 2)
        for folder in folders:
            record = json.loads((folder / "run.json").read_text())
            self.assertEqual(record["command"], command)
            self.assertEqual(record["exit_code"], 0)
            self.assertEqual((folder / "result.txt").read_text(), command[-1])

    def test_failed_command_preserves_exit_code(self):
        self.assertEqual(record_run([sys.executable, "-c", "exit(7)"], self.output), 7)
        record = json.loads(next(self.output.glob("*/run.json")).read_text())
        self.assertEqual(record["exit_code"], 7)
        self.assertIn("finished_utc", record)

    def test_missing_executable_records_launch_error(self):
        self.assertEqual(record_run([str(self.output / "missing")], self.output), 127)
        record = json.loads(next(self.output.glob("*/run.json")).read_text())
        self.assertIn("launch_error", record)
