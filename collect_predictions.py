"""Joins the output of 2_classifiers.py and of the notebook into the two prediction files that 3_tables.py reads.

Usage: python collect_predictions.py FOLDER   (the unpacked hreml_kaggle_results.zip)
LR and the Voting Classifier are taken from the notebook, which also applies them to the external texts."""
import sys
import numpy as np, pandas as pd

M = {'BERT': 'bert-base-uncased', 'RoBERTa': 'roberta-base', 'LR': 'LR', 'Voting': 'Voting'}
d = pd.read_csv('work/predictions_tfidf.csv.gz'); e = {}
for l in ('balanced', 'paper'):
    for m, f in M.items():
        z = np.load(f'{sys.argv[1]}/probs_{l}_{f}.npz'); d[f'{l}|{m}'] = z['oof'].argmax(1)
        for i, n in enumerate(('Low', 'Average', 'High')): e[f'{l}|{m}|{n}'] = z['external'].mean(0)[:, i]
O = ['BERT', 'RoBERTa', 'Voting', 'LR', 'SVM', 'NB', 'XGBoost', 'GB', 'RF', 'DT', 'k-NN']
d[[f'{l}|{m}' for l in ('balanced', 'paper') for m in O if f'{l}|{m}' in d]].to_csv('results/predictions_train.csv.gz', index=False)
pd.DataFrame(e).to_csv('results/predictions_external.csv.gz', index=False)
