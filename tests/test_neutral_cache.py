"""Cached neutral controls must give exactly the same experiment data."""
from dataclasses import replace
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from psique import experiments as X
from psique.params import make_params


class NeutralReuse(unittest.TestCase):
    def prepare_cache(self, folder):
        p = make_params("core", n_bands=2, init_pop=8, K=12, steps=6, record_every=2)
        baseline = X.invasion(p, seeds=2, n_jobs=1)
        path = Path(folder) / "nested" / "neutral.json"
        X.write_invasion_json(path, p, baseline)
        return p, path

    def test_cached_culture_experiment_matches_fresh_runs_and_halves_work(self):
        with tempfile.TemporaryDirectory() as folder:
            p, path = self.prepare_cache(folder)
            p = replace(p, culture=0.5)
            fresh = X.invasion(p, seeds=2, n_jobs=1)
            with patch.object(X, "_simulate", wraps=X._simulate) as simulate:
                cached = X.invasion(p, seeds=2, n_jobs=1, neutral_from=path)
            self.assertEqual(simulate.call_count, 8)
            self.assertEqual(cached["simulations"], 8)
            self.assertEqual(cached["neutral_cache"]["reused_runs"], 8)
            def cells(result):
                document = json.loads(json.dumps(X.invasion_document(p, result)))
                return {(c["direction"], c["conservation"], c["kind"]): c for c in document["conditions"]}
            self.assertEqual(cells(fresh), cells(cached))

    def test_different_parameters_cannot_reuse_controls(self):
        with tempfile.TemporaryDirectory() as folder:
            p, path = self.prepare_cache(folder)
            with self.assertRaisesRegex(ValueError, "parameters"):
                X.invasion(replace(p, K=13), seeds=2, n_jobs=1, neutral_from=path)

    def test_different_code_cannot_reuse_controls(self):
        with tempfile.TemporaryDirectory() as folder:
            p, path = self.prepare_cache(folder)
            data = json.loads(path.read_text(encoding="utf-8"))
            data["engine_sha256"]["sim.py"] = "wrong"
            path.write_text(json.dumps(data), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "different code"):
                X.invasion(p, seeds=2, n_jobs=1, neutral_from=path)


if __name__ == "__main__":
    unittest.main()
