import json
import unittest
from unittest.mock import patch
import importlib
import tempfile
from pathlib import Path
import reproduce

import numpy as np

from ar_mpp import ARMPP, ROOT, core
from ar_mpp.models import ar_mpp as model
from examples.demo import comparison, simulate


class ModelTests(unittest.TestCase):
    @patch("sys.argv", ["train.py"])
    def test_reproduction_paths(self):
        from ar_mpp import MANIFEST
        from ar_mpp.evaluation import diagnostics
        from ar_mpp.models import feature_mtpp, transformer_mtpp
        from ar_mpp.missing_fields import imputation

        train = core.parse_args()
        self.assertEqual(train.config, ROOT / "configs/ar_mpp.json")
        for module in (core, diagnostics, feature_mtpp, transformer_mtpp, imputation):
            args = module.parse_args()
            self.assertEqual(args.manifest, MANIFEST)
            self.assertTrue(args.output_dir.is_relative_to(ROOT / "outputs"))
            for key, path in vars(args).items():
                if key.endswith("config"):
                    self.assertTrue(path.is_file(), path)
                if key == "primary_results":
                    self.assertEqual(path, train.output_dir / "nested_results.json")

    def test_public_stages(self):
        from ar_mpp.evaluation import likelihood
        from experiments import fixed_decay, placebo, type_only

        with patch("sys.argv", ["check"]):
            for module in (likelihood, fixed_decay, placebo, type_only):
                args = module.parse_args()
                self.assertEqual(args.config, ROOT / "configs/ar_mpp.json")
                self.assertEqual(
                    args.primary_results,
                    ROOT / "outputs/cross_validation/nested_results.json",
                )
        for name in (
            "behavior",
            "ranking",
            "encode_fields",
            "fit_embedding_heads",
            "missing_fields",
        ):
            importlib.import_module("experiments." + name)

    @patch("sys.argv", ["reproduce.py", "embeddings", "--allow-jina-code"])
    def test_rq3_checks_inputs_before_encoding(self):
        with (
            tempfile.TemporaryDirectory() as folder,
            patch.object(reproduce, "ROOT", Path(folder)),
            patch("reproduce.run") as run,
        ):
            with patch(
                "argparse.ArgumentParser.error", side_effect=ValueError
            ) as error:
                for stage, path in [
                    ("train", "cross_validation/nested_results.json"),
                    ("diagnostics", "diagnostics/source_data/interval_diagnostics.csv"),
                    ("diagnostics", "ranking/fold_0_learned.pt"),
                ]:
                    with self.assertRaises(ValueError):
                        reproduce.main()
                    self.assertIn("reproduce.py " + stage, error.call_args.args[0])
                    target = Path(folder) / "outputs" / path
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.touch()
            run.assert_not_called()

    def test_missing_field_likelihood(self):
        from ar_mpp.missing_fields import marginalization

        marginalization.self_check()

    def test_likelihood(self):
        self.assertIs(ARMPP, model.ARMPP)
        self.assertIs(core.LamppModel, ARMPP)
        core.run_self_check()

    def test_available_actions(self):
        case = json.loads((ROOT / "examples/example.json").read_text())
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
        case = json.loads((ROOT / "examples/example.json").read_text())
        outputs = comparison(case)
        self.assertEqual([max(p, key=p.get) for _, p in outputs], ["A", "A", "B"])
        np.testing.assert_allclose(
            [[p["A"], p["B"]] for _, p in outputs],
            [[0.516, 0.236], [0.604, 0.204], [0.207, 0.728]],
            atol=0.0005,
        )

    def test_baselines(self):
        import ar_mpp.models.transformer_mtpp as transformer
        import ar_mpp.models.feature_mtpp as features

        features.self_check()
        transformer.self_check()

    def test_recovery_and_curves(self):
        import ar_mpp.missing_fields.imputation as recovery
        import ar_mpp.evaluation.diagnostics as curves

        self.assertEqual(recovery.self_check()["status"], "passed")
        curves.run_self_check()


if __name__ == "__main__":
    unittest.main()
