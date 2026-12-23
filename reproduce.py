"""Run one paper analysis at a time, stopping on the first failed check."""
import argparse
import hashlib
import os
import subprocess
import sys
import tempfile
import urllib.request
from http.client import HTTPException
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ANALYSIS = ROOT / "study/analysis"
REVISION = ROOT / "study/revision/experiments"
BENCHMARK_URL = (
    "https://raw.githubusercontent.com/lbs-researcher/LBS-IntentBench/"
    "053d241f143ee7225b441452b3835883624edccf/"
    "data/task3_gmt/next_step_mobility_prediction.csv"
)


def download_if_missing(path, expected_sha256):
    if path.exists():
        print("Using local Task 3 CSV. Checking SHA-256.", flush=True)
        return
    print("Downloading LBS-IntentBench Task 3 (37.35 MB, CC BY-NC 4.0)...", flush=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as folder:
        tmp = Path(folder) / path.name
        digest = hashlib.sha256()
        with urllib.request.urlopen(BENCHMARK_URL, timeout=60) as src, tmp.open("wb") as dst:
            while chunk := src.read(1024 * 1024):
                if dst.tell() + len(chunk) > 37_345_650:
                    raise ValueError("Download exceeds the pinned CSV size.")
                digest.update(chunk)
                dst.write(chunk)
        if digest.hexdigest() != expected_sha256:
            raise ValueError("Downloaded CSV failed SHA-256 verification.")
        # Publish only verified bytes, without overwriting a concurrent download.
        os.link(tmp, path)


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
    from ar_mpp import DATA, REFERENCE, prepare
    if args.stage == "prepare":
        try:
            download_if_missing(DATA, REFERENCE["input_sha256"])
            intervals, _, _ = prepare()
        except (OSError, HTTPException, ValueError) as exc:
            parser.exit(1, f"Preparation failed: {exc}\nSee docs/data.md for manual setup.\n")
        censored = sum(not row.has_event for row in intervals)
        print(f"Dataset ready. SHA-256 and counts verified. Right-censored intervals: {censored}")
        return
    prepare()
    def analysis(name, *options):
        run(ANALYSIS / (name + ".py"), *options)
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
