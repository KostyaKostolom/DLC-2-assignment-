# Operation Night Shift

Deep Learning in Cybersecurity, Assignment 2 (Astana IT University, CS-2409).
Team: Nurzhan Mustafin (240156), Konstantin Davydov (241762).

Two offline SOC detectors: a character CNN for phishing URLs and a GRU for anomalous HDFS block sequences.

## Contents
- `DLC_A2_CS-2409_report.pdf`: report
- `notebooks/`: tasks 1-5 (01, 02, 04 hold training outputs)
- `models/`: trained models and baselines
- `results/`: metrics, plots, forecast
- `predict.py`: offline inference
- `Kaggle_run_all.ipynb`: all tasks in one notebook (helper)
- `redteam_urls.csv`: ten synthetic red-team URLs

## Run
    pip install -r requirements.txt
    python predict.py redteam_urls.csv redteam_scored.csv

The input CSV needs a `url` or `events` column. URLs are never visited.

## Data
The datasets are not included: UCI PhiUSIIL Phishing URL (dataset 967) and Loghub HDFS_v1.

## AI disclosure
AI tools (ChatGPT, Claude) were used; see Appendix B of the report.
