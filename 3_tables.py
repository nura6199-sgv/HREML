"""Recomputes the numbers of the paper's result tables from data/ and results/. Needs no texts and no GPU (about a minute).

Writes one CSV per table to results/tables/."""
import json, os
import numpy as np, pandas as pd
from scipy.stats import binomtest, spearmanr
from sklearn.metrics import confusion_matrix, f1_score, precision_recall_fscore_support, roc_auc_score

T = 'results/tables/'; os.makedirs(T, exist_ok=True)
W = dict(PAA=.15, DAA=.15, SAA=.20, SIAA=.25, CAA=.25); C = list(W); LEVELS = ['Low', 'Average', 'High']; SETS = ('irony', 'ambient')
u, P = pd.read_csv('data/scores_train.csv.gz'), pd.read_csv('results/predictions_train.csv.gz')
e, Q = pd.read_csv('data/scores_external.csv.gz', keep_default_na=False), pd.read_csv('results/predictions_external.csv.gz')
def save(name, rows): d = pd.DataFrame(rows); d.to_csv(f'{T}{name}.csv', index=False); print(f'\n{name}\n{d.round(4).to_string(index=False)}')
def fuse(w): return sum(u[k] * v for k, v in w.items()) / sum(w.values())
def fixed(a): return np.digitize(a, (.35, .65))
def balanced(a): return np.digitize(a, np.quantile(a, [1/3, 2/3]))

s = json.load(open('results/siaa_accuracy.json')); f = np.array(s['fold_accuracy_by_epoch'])
save('table05_siaa', [dict(epoch=i + 1, accuracy=f[:, i].mean(), sd=f[:, i].std(ddof=1)) for i in range(f.shape[1])]); print('with duplicates', s['with_duplicates'])
save('table06_components', [dict(score=k, mean=u[k].mean(), sd=u[k].std(), above_half=(u[k] > .5).mean(), **{f'mean_{n}': g[k].mean() for n, g in u.groupby('source')}) for k in C + ['A']])
save('table07_levels', [dict(level=n, balanced=(u.y_balanced == i).sum(), fixed=(u.y_paper == i).sum()) for i, n in enumerate(LEVELS)])

rows = []
for k in C:
    a = fuse({x: w for x, w in W.items() if x != k})
    rows.append(dict(component=k, weight=W[k], variance_share=W[k] * np.cov(u[k], u.A)[0, 1] / u.A.var(), changed_balanced=(balanced(a) != u.y_balanced).mean(), changed_fixed=(fixed(a) != u.y_paper).mean()))
save('table08_contribution', rows); a = fuse(dict.fromkeys(C, .2))
print('equal weights: r', round(np.corrcoef(a, u.A)[0, 1], 3), 'changed balanced', round((balanced(a) != u.y_balanced).mean(), 4), 'fixed', round((fixed(a) != u.y_paper).mean(), 4))
print('Low against the rest agrees with SIAA > 0.5:', round(((u.y_paper > 0) == (u.SIAA > .5)).mean(), 4))

P = pd.concat([P, pd.DataFrame({'balanced|Majority class': 0 * u.y_balanced + u.y_balanced.mode()[0], 'paper|Majority class': 0 * u.y_paper})], axis=1)
rows, cls = [], []
for c in P:
    l, m = c.split('|'); y, p, k = u['y_' + l].values, P[c].values, u['fold_' + l].values; acc = (p == y).mean(); z = 1.96 * np.sqrt(acc * (1 - acc) / len(y))
    rows.append(dict(classes=l, model=m, accuracy=acc, sd=np.std([(p == y)[k == i].mean() for i in range(5)], ddof=1), ci_low=acc - z, ci_high=acc + z,
                     macro_f1=np.mean([f1_score(y[k == i], p[k == i], average='macro', labels=[0, 1, 2], zero_division=0) for i in range(5)])))
    if m in ('BERT', 'RoBERTa', 'LR'):
        r = precision_recall_fscore_support(y, p, labels=[0, 1, 2], average=None, zero_division=0)
        cls += [dict(classes=l, model=m, level=n, precision=r[0][i], recall=r[1][i], f1=r[2][i], texts=r[3][i]) for i, n in enumerate(LEVELS)]
save('table09_cross_validation', rows); save('table10_levels', cls); rows = []
for l in ('balanced', 'paper'):
    y = u['y_' + l]; print(f'confusion matrix of BERT, {l} (rows: HREML level)\n', confusion_matrix(y, P[l + '|BERT']))
    for a, b in (('BERT', 'LR'), ('RoBERTa', 'LR'), ('BERT', 'RoBERTa'), ('Voting', 'LR')):
        A, B = P[f'{l}|{a}'] == y, P[f'{l}|{b}'] == y; n, m = int((A & ~B).sum()), int((~A & B).sum())
        rows.append(dict(classes=l, model_a=a, model_b=b, only_a_right=n, only_b_right=m, p=binomtest(n, n + m).pvalue))
save('mcnemar', rows)

rows = []
for s in SETS:
    i = (e['set'] == s).values
    for l in ('balanced', 'paper'):
        y = e['y_' + l][i].values
        rows.append(dict(set=s, classes=l, **{m: (Q.loc[i, [f'{l}|{m}|{n}' for n in LEVELS]].values.argmax(1) == y).mean() for m in ('LR', 'Voting', 'BERT', 'RoBERTa')}, majority=np.bincount(y).max() / len(y)))
save('table11_external', rows)

def auc_ci(h, x, n=1000):
    rng, r = np.random.default_rng(0), []
    while len(r) < n:
        ix = rng.integers(0, len(h), len(h))
        if 0 < h[ix].mean() < 1: r.append(roc_auc_score(h[ix], x[ix]))
    return np.percentile(r, [2.5, 97.5])
score = {'HREML score A(T)': e.A, 'SIAA': e.SIAA, 'A(T) without SIAA': e.A_without_SIAA}
score |= {f'{m}, {l}': Q[[f'{l}|{m}|{n}' for n in LEVELS]].values @ [0, 1, 2] for l in ('balanced', 'paper') for m in ('BERT', 'RoBERTa', 'LR', 'Voting')}
def auc_table(S):
    rows = []
    for s in SETS:
        i = (e['set'] == s).values; h = e.human[i].values.astype(int)
        for n, x in S.items(): x = np.asarray(x)[i]; lo, hi = auc_ci(h, x); rows.append(dict(set=s, score=n, texts=len(h), auc=roc_auc_score(h, x), ci_low=lo, ci_high=hi))
    return rows
save('table12_human_labels', auc_table(score)); save('table13_components', auc_table({**{k: e[k] for k in C}, 'Number of words': e.words}))
d = e[e['set'] == 'ambient']; n = m = 0
for _, g in d.groupby('words'):
    k = g.human.sum() * (len(g) - g.human.sum())
    if k: n += k * roc_auc_score(g.human, g.CAA); m += k
print('CAA and number of words: Spearman', round(spearmanr(d.CAA, d.words)[0], 3), '| AUC of CAA at equal length', round(n / m, 3))
