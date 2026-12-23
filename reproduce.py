"""Run one paper analysis at a time, stopping on the first failed check."""
import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ANALYSIS = ROOT / "study/analysis"
REVISION = ROOT / "study/revision/experiments"


def run(script, *args):
    print("Running", script.name, *args, flush=True)
    subprocess.run([sys.executable, str(script), *args], cwd=ROOT, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["prepare", "smoke", "train", "baselines",
                                         "diagnostics", "controls", "missing", "embeddings"])
    parser.add_argument("--allow-jina-code", action="store_true")
    args = parser.parse_args()
    if args.stage == "embeddings" and not args.allow_jina_code:
        parser.error("Review the pinned Jina model code before using --allow-jina-code.")
    from ar_mpp import prepare
    prepare()
    def analysis(name, *options):
        run(ANALYSIS / (name + ".py"), *options)
    if args.stage == "prepare":
        return
    if args.stage == "smoke":
        analysis("nested_cv", "--smoke-fold", "0", "--output-dir", "outputs/smoke")
        return
    if args.stage == "train":
        analysis("nested_cv")
        return
    if not (ROOT / "study/experiments/results/lampp_v1_nested_converged/nested_results.json").is_file():
        parser.error("Run python reproduce.py train first.")
    if args.stage == "baselines":
        analysis("feature_baseline", "--secondary-results", "reference/window.json")
        analysis("transformer_baseline")
    elif args.stage == "diagnostics":
        analysis("forecast_diagnostics", "--compute-only")
        run(REVISION / "behavioural_analysis.py")
        run(REVISION / "ranking_extension.py")
    elif args.stage == "controls":
        for name in ("likelihood_diagnostics", "fixed_decay", "placebo_tests", "type_only"):
            analysis(name)
    elif args.stage == "missing":
        analysis("field_recovery", "--stage", "non_llm",
                 "--output-dir", "study/revision/experiments/results/recovery_fixed",
                 "--protocol", "docs/experiments.md", "--implementation-note", "docs/data.md")
    elif args.stage == "embeddings":
        for model in ("generic", "jina_v3", "qwen3_4b"):
            run(REVISION / "rebuild_corrected_embeddings.py", "--model", model)
        run(REVISION / "fit_corrected_embedding_heads.py", "--model", "generic_qwen",
            "--model", "jina_v3", "--model", "qwen3_4b")
        run(REVISION / "reevaluate_missing_fields.py")


if __name__ == "__main__":
    main()
