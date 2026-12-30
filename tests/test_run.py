import io
import json
import sys
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory

from scripts.run import record_run


class RunTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.output = Path(temp.name)

    def run_command(self, command):
        # Hide temporary paths so the user sees only the outer run record.
        with redirect_stdout(io.StringIO()):
            return record_run(command, self.output)

    def test_repeated_runs_keep_separate_artifacts(self):
        command = [
            sys.executable, "-c",
            "import os, sys; from pathlib import Path; "
            "Path(os.environ['VLA_RUN_DIR'], 'result.txt').write_text(sys.argv[1])",
            "sample with spaces",
        ]
        for _ in range(2):
            self.assertEqual(self.run_command(command), 0)
        folders = list(self.output.iterdir())
        self.assertEqual(len(folders), 2)
        for folder in folders:
            record = json.loads((folder / "run.json").read_text())
            self.assertEqual(record["command"], command)
            self.assertEqual(record["exit_code"], 0)
            self.assertEqual((folder / "result.txt").read_text(), command[-1])

    def test_failed_command_preserves_exit_code(self):
        self.assertEqual(self.run_command([sys.executable, "-c", "raise SystemExit(7)"]), 7)
        record = json.loads(next(self.output.glob("*/run.json")).read_text())
        self.assertEqual(record["exit_code"], 7)
        self.assertIn("finished_utc", record)

    def test_missing_executable_records_launch_error(self):
        with redirect_stderr(io.StringIO()) as errors:
            self.assertEqual(self.run_command([str(self.output / "missing")]), 127)
        self.assertIn("missing", errors.getvalue())
        record = json.loads(next(self.output.glob("*/run.json")).read_text())
        self.assertIn("launch_error", record)
