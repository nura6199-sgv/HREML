"""Reads the original dataset files in raw/. See README.md for where to get them."""
import json, os
import pandas as pd
import hreml as H

RAW = os.environ.get('HREML_RAW', 'raw')
V1, V2 = 'headlines_v1.json', 'headlines_v2.json'
S140 = 'training.1600000.processed.noemoticon.csv'

def path(*p):
    f = os.path.join(RAW, *p)
    if not os.path.exists(f): raise SystemExit(f'{f} is missing. README.md says where to get it.')
    return f

def headlines():
    rows = []
    for name in (V1, V2):
        for i, l in enumerate((l for l in open(path(name), encoding='utf8') if l.strip()), 1):
            x = json.loads(l); rows.append((name, i, x['headline'], x['is_sarcastic']))
    d = pd.DataFrame(rows, columns=['file', 'row', 'raw', 'sarcasm']); d['source'] = 'headline'; return d

def tweets():
    t = pd.read_csv(path(S140), encoding='latin-1', header=None, names=['y', 'id', 'd', 'q', 'u', 'raw'], usecols=['y', 'raw'])
    t['row'] = range(1, len(t) + 1); c = H.CONFIG
    t = pd.concat([t[t.y == k].sample(c['tweets_per_class'], random_state=c['tweet_seed']) for k in (0, 4)])
    t['file'], t['source'] = S140, 'tweet'; return t[['file', 'row', 'raw', 'source']]

def training_rows():
    """All loaded rows, duplicates included, with the cleaned text."""
    d = pd.concat([headlines(), tweets()], ignore_index=True); d['text'] = d.raw.map(H.clean)
    return d[d.text.str.len() >= H.CONFIG['min_chars']].reset_index(drop=True)

def external_rows(train_texts):
    """External texts with human labels: no conflicting labels, no duplicates, no overlap with the training texts."""
    rows = []
    for s in ('train', 'val', 'test'):
        a = open(path('tweeteval_irony', f'{s}_text.txt'), encoding='utf8').read().rstrip('\n').split('\n')
        b = open(path('tweeteval_irony', f'{s}_labels.txt')).read().split(); assert len(a) == len(b)
        rows += [('irony', f'{s}_text.txt', i, '', t, int(l)) for i, (t, l) in enumerate(zip(a, b), 1)]
    for s in ('dev', 'test'):
        for i, l in enumerate(open(path('ambient', f'{s}.jsonl'), encoding='utf8'), 1):
            x = json.loads(l); rows += [('ambient', f'{s}.jsonl', i, k, x[k], int(x[k + '_ambiguous'])) for k in ('premise', 'hypothesis')]
    e = pd.DataFrame(rows, columns=['set', 'file', 'row', 'field', 'raw', 'human']); e['text'] = e.raw.map(H.clean)
    e = e[e.text.str.len() >= H.CONFIG['min_chars']]
    e = e[e.groupby(['set', 'text']).human.transform('nunique') == 1].drop_duplicates(['set', 'text'])
    return e[~e.text.isin(set(train_texts))].reset_index(drop=True)
