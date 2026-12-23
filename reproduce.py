"""Run one paper analysis at a time, stopping on the first failed check."""

import argparse
from importlib.util import find_spec
import subprocess
import sys
from http.client import HTTPException
from pathlib import Path

from ar_mpp.data.download import download_if_missing

ROOT = Path(__file__).resolve().parent


def run(module, *args):
    print("Running", module, *args, flush=True)
    subprocess.run([sys.executable, "-m", module, *args], cwd=ROOT, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage",
        choices=[
            "prepare",
            "smoke",
            "train",
            "baselines",
            "diagnostics",
            "controls",
            "missing",
            "embeddings",
        ],
    )
    parser.add_argument("--allow-jina-code", action="store_true")
    args = parser.parse_args()
    if args.stage == "embeddings" and not args.allow_jina_code:
        parser.error(
            "Review the pinned Jina model code before using --allow-jina-code."
        )
    from ar_mpp import DATA, REFERENCE, prepare

    if args.stage == "prepare":
        try:
            download_if_missing(DATA, REFERENCE["input_sha256"])
            intervals, _, _ = prepare()
        except (OSError, HTTPException, ValueError) as exc:
            parser.exit(
                1, f"Preparation failed: {exc}\nSee docs/data.md for manual setup.\n"
            )
        censored = sum(not row.has_event for row in intervals)
        print(
            f"Dataset ready. SHA-256 and counts verified. Right-censored intervals: {censored}"
        )
        return
    if args.stage == "embeddings":
        outputs = ROOT / "outputs"
        required = {
            "train": ["cross_validation/nested_results.json"],
            "diagnostics": [
                "diagnostics/source_data/interval_diagnostics.csv",
                *(f"ranking/fold_{fold}_learned.pt" for fold in range(5)),
            ],
            "missing": [
                "field_recovery/recovery_probabilities_non_llm.npz",
                "field_recovery/recovery_results_non_llm.json",
            ],
        }
        for stage, paths in required.items():
            for path in paths:
                if not (outputs / path).is_file():
                    parser.error(
                        f"Missing outputs/{path}. Run python reproduce.py {stage} first."
                    )
        import torch

        if not torch.cuda.is_available():
            parser.error(
                "RQ3 embeddings require CUDA. See docs/experiments.md#missing-fields"
            )
        for package in ("transformers", "sentence_transformers", "huggingface_hub"):
            if find_spec(package) is None:
                parser.error(
                    f"Missing {package}. See docs/experiments.md#missing-fields"
                )
    prepare()
    if args.stage == "smoke":
        run("train", "--smoke-fold", "0", "--output-dir", "outputs/smoke")
        return
    if args.stage == "train":
        run("train")
        return
    if not (ROOT / "outputs/cross_validation/nested_results.json").is_file():
        parser.error("Run python reproduce.py train first.")
    if args.stage == "baselines":
        run(
            "ar_mpp.models.feature_mtpp", "--secondary-results", "reference/window.json"
        )
        run("ar_mpp.models.transformer_mtpp")
    elif args.stage == "diagnostics":
        run("ar_mpp.evaluation.diagnostics", "--compute-only")
        run("experiments.behavior")
        run("experiments.ranking")
    elif args.stage == "controls":
        for name in (
            "ar_mpp.evaluation.likelihood",
            "experiments.fixed_decay",
            "experiments.placebo",
            "experiments.type_only",
        ):
            run(name)
    elif args.stage == "missing":
        run(
            "ar_mpp.missing_fields.imputation",
            "--stage",
            "non_llm",
            "--output-dir",
            "outputs/field_recovery",
            "--protocol",
            "docs/experiments.md",
            "--implementation-note",
            "docs/data.md",
        )
    elif args.stage == "embeddings":
        for model in ("generic", "jina_v3", "qwen3_4b"):
            run("experiments.encode_fields", "--model", model)
        run(
            "experiments.fit_embedding_heads",
            "--model",
            "generic_qwen",
            "--model",
            "jina_v3",
            "--model",
            "qwen3_4b",
        )
        run("experiments.missing_fields")


if __name__ == "__main__":
    main()
