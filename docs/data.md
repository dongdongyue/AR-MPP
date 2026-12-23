# Setup and data

Use Python 3.11–3.13 in a virtual environment. Run these commands from the repository root.

```bash
python -m venv .venv
# Linux or macOS
source .venv/bin/activate
# Windows PowerShell instead: .\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python demo.py
```

The demo fits the model on 36 synthetic histories on CPU. After installation it runs offline. Edit [the query](../data/example.json) or run `python demo.py path/to/example.json`. Training cases stay fixed.

With the default input, the first table compares the two models and the search-only case at 09:40. The second table uses all actions observed strictly before each query. A custom input skips the fixed comparison. Compare the output with the [36-second video](../assets/city/journey.mp4). The percentages condition on the next stay starting at the specified time.

## Data and split integrity

The synthetic file in [data/example.json](../data/example.json) uses opaque place labels. Times are minutes relative to leaving the last stay. Use at least five stays, a search between −90 and −30 minutes, and positive route and query times. Labels are normalized internally. The demo uses a sentinel to request a score at a hypothetical event time. Its destination is hidden from the predictors.

## Benchmark

Obtain the original Task 3 data from [LBS-IntentBench](https://github.com/lbs-researcher/LBS-IntentBench) under its [CC BY-NC 4.0 terms](https://github.com/lbs-researcher/LBS-IntentBench/blob/main/LICENSE). Follow the upstream data access instructions. Place the original file at this path relative to the project root.

```text
LBS-IntentBench/data/task3_gmt/next_step_mobility_prediction.csv
```

Run `python reproduce.py prepare`. The required SHA-256 is
`f093d275061cd5d42ff43f62dabecf75d06fe70b068ecaac660665ccaede316d`.
Use the original bytes. A spreadsheet export, row sort or newline conversion can change the digest.

[split.txt](../reference/split.txt) holds one label per CSV row in order. The labels d, v and c denote development, validation and confirmatory users. The loader checks the full file digest and unique IDs before mapping rows. It skips confirmatory histories. Development and validation users enter the grouped folds. The local manifest contains IDs and must stay private.

The frozen pipeline merges same-place stays with gaps up to 15 minutes and uses five completed stays for warm-up. Expected totals are 781 users, 24,268 intervals, 23,489 observed starts, 779 censored intervals and 43,569 action components.

Keep the benchmark, generated manifests, per-user diagnostics, embedding caches and model weights out of shared archives. Share only tracked files. For a different dataset, construct UserTimeline records as in [demo.py](../demo.py) and define your own splits. Do not reuse the benchmark row labels.
