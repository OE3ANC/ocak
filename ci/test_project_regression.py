import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import project_regression as bench


class Regression(unittest.TestCase):
    def test_incomplete(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            (directory/'runs.jsonl').write_text(json.dumps({'run': 0}))
            with self.assertRaisesRegex(ValueError, 'incomplete'):
                bench.summarize(directory)

    def test_prompt_mismatch(self):
        def samples(directory, lookup):
            return [dict(build=directory.name, case='initial', prompt_hash=directory.name)]

        with patch.object(bench, 'summarize', samples):
            with self.assertRaisesRegex(ValueError, 'different inputs'):
                bench.compare([Path('old'), Path('new')], None)

    def test_fixture_drift(self):
        with patch.object(bench.subprocess, 'check_output', return_value='changed'):
            with self.assertRaisesRegex(ValueError, 'source changed'):
                bench.reference()

    def test_lost_turn(self):
        names = ['initial', 'followup', 'branch', 'tail_edit', 'assembly']
        rows = [dict(case=name, cache_n=n, correct=True)
                for name, n in zip(names, [65556, 65563, 65556, 65536, 65536])]
        bench.check_reuse(rows)
        rows[2]['cache_n'] = 65536
        with self.assertRaisesRegex(ValueError, 'lost project'):
            bench.check_reuse(rows)
