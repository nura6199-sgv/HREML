"""Computes the five component scores, A(T), the levels and the folds for all texts (Tables 2, 5, 6 and 7).

Writes data/scores_train.csv.gz, data/scores_external.csv.gz and results/siaa_accuracy.json without any text,
and work/hreml_train.csv and work/hreml_external.csv with the texts, for the classifiers. Do not publish work/."""
import argparse, json, os
import numpy as np, pandas as pd, torch
from sklearn.model_selection import StratifiedKFold
import hreml as H, sources as S

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument('--bert', default='bert-base-uncased', help='model name or local folder')
ap.add_argument('--threads', type=int, default=os.cpu_count())
ap.add_argument('--out', default='.', help='folder that receives data/, results/ and work/')
a = ap.parse_args(); torch.set_num_threads(a.threads)
for d in ('data', 'results', 'work'): os.makedirs(f'{a.out}/{d}', exist_ok=True)
C = ['PAA', 'DAA', 'SAA', 'SIAA', 'CAA']; W = H.CONFIG['weights']

rows = S.training_rows(); u = rows.drop_duplicates('text').reset_index(drop=True); e = S.external_rows(u.text)
print(len(rows), 'rows,', len(u), 'different texts,', len(e), 'external texts', flush=True)
bert, tok = H.load_bert(a.bert)
for d in (u, e):
    for k in ('paa', 'daa', 'saa'): d[k.upper()] = d.text.map(getattr(H, k))
    d['CAA'], _ = H.bert_pass(list(d.text), bert, tok, log=lambda b, n: print('BERT', b, '/', n, flush=True))

# SIAA: every headline is scored by the model that did not see it; other texts get the mean of the five models
h, t = np.where(u.source == 'headline')[0], np.where(u.source == 'tweet')[0]
y = u.sarcasm.values[h].astype(int); x = u.text.values; p, q, acc = np.zeros(len(u)), np.zeros(len(e)), []
for k, (i, j) in enumerate(H.siaa_folds(y)):
    m, hist = H.train_siaa(list(x[h[i]]), y[i], seed=k, val=(list(x[h[j]]), y[j] == 1))
    p[h[j]] = H.predict_siaa(m, list(x[h[j]])); p[t] += H.predict_siaa(m, list(x[t])) / 5; q += H.predict_siaa(m, list(e.text)) / 5
    acc.append([r['val_acc'] for r in hist]); print('SIAA fold', k, np.round(acc[-1], 4), flush=True)
u['SIAA'], e['SIAA'] = p, q

# Effect of duplicates (Section 4.1): one model on all joined rows, random 90:10 split, five epochs
hd = rows[rows.source == 'headline'].reset_index(drop=True); ix = np.random.default_rng(42).permutation(len(hd)); n = round(.1 * len(hd))
va, tr = ix[:n], ix[n:]; yh = hd.sarcasm.values.astype(int)
m, hist = H.train_siaa(list(hd.text[tr]), yh[tr], seed=42, epochs=5); ok = (H.predict_siaa(m, list(hd.text[va])) > .5) == (yh[va] == 1)
seen = hd.text[va].isin(set(hd.text[tr])).values
dup = dict(accuracy=ok.mean(), share_seen=seen.mean(), accuracy_seen=ok[seen].mean(), accuracy_unseen=ok[~seen].mean(), n_unseen=int((~seen).sum())); print(dup)
json.dump(dict(fold_accuracy_by_epoch=acc, with_duplicates=dup), open(f'{a.out}/results/siaa_accuracy.json', 'w'), indent=1)

u['A'] = H.fuse(u); cut = H.balanced_cutoffs(u.A); print('balanced cut-offs', cut)
for d in (u, e):
    d['A'] = H.fuse(d); d['y_paper'] = H.label(d.A, *H.CONFIG['fixed_cutoffs']); d['y_balanced'] = np.digitize(d.A, cut)
e['A_without_SIAA'] = H.fuse(e, {k: v for k, v in W.items() if k != 'SIAA'})
for l in ('paper', 'balanced'):
    f = np.zeros(len(u), int)
    for k, (_, j) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(u, u['y_' + l])): f[j] = k
    u['fold_' + l] = f
u['words'], e['words'] = u.text.str.split().str.len(), e.text.str.split().str.len()

L = ['y_paper', 'y_balanced']; F = ['fold_paper', 'fold_balanced']
u[['file', 'row', 'source', 'words'] + C + ['A'] + L + F].round(6).to_csv(f'{a.out}/data/scores_train.csv.gz', index=False)
e[['set', 'file', 'row', 'field', 'human', 'words'] + C + ['A', 'A_without_SIAA'] + L].round(6).to_csv(f'{a.out}/data/scores_external.csv.gz', index=False)
u[['text', 'source'] + L + F].to_csv(f'{a.out}/work/hreml_train.csv', index=False)
e[['set', 'text', 'human'] + C + ['A', 'A_without_SIAA'] + L].round(6).to_csv(f'{a.out}/work/hreml_external.csv', index=False)
