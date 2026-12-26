"""Five-fold cross-validation of the nine TF-IDF classifiers (Table 9). Writes work/predictions_tfidf.csv.gz.

Gradient Boosting takes most of the time; skip it with --no-gb."""
import argparse
import numpy as np, pandas as pd
import classifiers as K

ap = argparse.ArgumentParser(description=__doc__); ap.add_argument('--no-gb', action='store_true'); a = ap.parse_args()
t = pd.read_csv('work/hreml_train.csv', keep_default_na=False); out = {}
for l in ('balanced', 'paper'):
    y, f = t['y_' + l].values, t['fold_' + l].values
    for k in range(5):
        i, j = np.where(f != k)[0], np.where(f == k)[0]
        v = K.TfidfVectorizer(**K.TFIDF); X, Z = v.fit_transform(t.text[i]), v.transform(t.text[j])
        for n, p in K.fit_fold(X, y[i], Z, gradient_boosting=not a.no_gb).items(): out.setdefault(f'{l}|{n}', np.zeros(len(t), int))[j] = p
        print(l, 'fold', k, {n: round(float((out[f'{l}|{n}'][j] == y[j]).mean()), 4) for n in ('LR', 'Voting')}, flush=True)
d = pd.DataFrame(out); d.to_csv('work/predictions_tfidf.csv.gz', index=False)
for c in d: print(c, round((d[c] == t['y_' + c.split('|')[0]]).mean(), 4))
