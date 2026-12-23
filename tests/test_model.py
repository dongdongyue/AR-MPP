import json
import unittest

import numpy as np

from ar_mpp import ROOT, core
from demo import comparison, simulate


class ModelTests(unittest.TestCase):
    def test_likelihood(self):
        core.run_self_check()

    def test_available_actions(self):
        case = json.loads((ROOT / "data/example.json").read_text())
        early = simulate(case, [5, 12, 30])
        later = simulate(dict(case, route_minute=40), [5, 12, 30])
        for row in early + later:
            self.assertAlmostEqual(sum(row.values()), 1)
            self.assertTrue(all(np.isfinite(p) and p >= 0 for p in row.values()))
            self.assertEqual(set(row), {"A", "B", "C", "__NEW__"})
        for a, b in zip(early[:2], later[:2]):
            self.assertAlmostEqual(a["B"], b["B"], places=6)
        self.assertGreater(abs(early[-1]["B"] - later[-1]["B"]), 1e-5)

    def test_video_forecast(self):
        case = json.loads((ROOT / "data/example.json").read_text())
        outputs = comparison(case)
        self.assertEqual([max(p, key=p.get) for _, p in outputs], ["A", "A", "B"])
        np.testing.assert_allclose([[p["A"], p["B"]] for _, p in outputs],
                                   [[.516, .236], [.604, .204], [.207, .728]], atol=.0005)

    def test_baselines(self):
        import transformer_baseline as transformer
        import feature_baseline as features
        features.self_check()
        transformer.self_check()

    def test_recovery_and_curves(self):
        import field_recovery as recovery
        import forecast_diagnostics as curves
        self.assertEqual(recovery.self_check()["status"], "passed")
        curves.run_self_check()


if __name__ == "__main__":
    unittest.main()
