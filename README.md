# DLC Assignment 2 - Operation Night Shift

Character-level CNN for phishing URLs and an LSTM for HDFS log anomalies.
Labels everywhere: 1 = phishing / anomaly, 0 = legitimate / normal. Seed: 42.

## Datasets (not included)

Put the files here:

    data/PhiUSIIL_Phishing_URL_Dataset.csv
    data/HDFS_v1/preprocessed/Event_traces.csv
    data/HDFS_v1/preprocessed/anomaly_label.csv
    data/HDFS_v1/preprocessed/HDFS.log_templates.csv

- PhiUSIIL: https://archive.ics.uci.edu/dataset/967/phiusiil+phishing+url+dataset
- HDFS_v1.zip: https://zenodo.org/records/8196385

## Run order

    pip install -r requirements.txt
    jupyter nbconvert --to notebook --execute --inplace 01_urls_baseline.ipynb
    jupyter nbconvert --to notebook --execute --inplace 02_char_cnn.ipynb
    jupyter nbconvert --to notebook --execute --inplace 03_redteam.ipynb
    jupyter nbconvert --to notebook --execute --inplace 04_hdfs_rnn.ipynb
    jupyter nbconvert --to notebook --execute --inplace 05_handover.ipynb

Or open them in Jupyter in the same order and use "Run All".
Notebooks save models to `models/`, plots to `figures/` and split files to `work/`.

## Score new data

    python predict.py --input new.csv --output scored.csv

The input needs a column `url` (CNN) or `events` (LSTM, for example `E5 E22 E5 E11`).
The output keeps all rows and adds `score` (0 to 1) and `alert` (0 or 1).
URLs are treated as strings only and are never opened.
