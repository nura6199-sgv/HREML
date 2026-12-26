"""HREML scoring method: text cleaning, the five component scores, the weighted sum and the levels.

All constants are in CONFIG."""
import re
from functools import lru_cache
import numpy as np, torch, torch.nn as nn

CONFIG = dict(
    weights=dict(PAA=.15, DAA=.15, SAA=.20, SIAA=.25, CAA=.25),
    fixed_cutoffs=(.35, .65),
    tweets_per_class=20000, tweet_seed=42, min_chars=3,
    saa_scale=0.5,          # SAA = 0.5 * (1 - |compound| + 2 min(pos, neg))
    caa_scale=2.0,          # CAA = 2 * sd(|e_i|) / mean(|e_i|), last BERT layer, [CLS] and [SEP] included
    # BiLSTM of SIAA
    vocab=20000, max_len=50, epochs=3, emb=128, hidden=128, dropout=0.3, lr=1e-3, batch=64,
    folds=5, fold_seed=42,
)

def clean(t):
    t = t.lower()
    t = re.sub(r'http\S+|www\.\S+|@\w+|#\w+', ' ', t)
    t = re.sub(r'[^a-z\s]', ' ', t)
    return re.sub(r'\s+', ' ', t).strip()

@lru_cache(None)
def _word(w):
    from nltk.corpus import wordnet as wn
    s = wn.synsets(w)
    return len({x.pos() for x in s}) > 1, len(s)

def paa(t): k = t.split(); return sum(_word(w)[0] for w in k) / len(k)
def daa(t): k = t.split(); return min(1, sum(_word(w)[1] for w in k) / len(k) / 20)

_sia = None
def saa(t):
    global _sia
    if _sia is None:
        from nltk.sentiment.vader import SentimentIntensityAnalyzer
        _sia = SentimentIntensityAnalyzer()
    p = _sia.polarity_scores(t)
    return min(1, CONFIG['saa_scale'] * (1 - abs(p['compound']) + 2 * min(p['pos'], p['neg'])))

def load_bert(name='bert-base-uncased'):
    """Pretrained BERT from the Hugging Face hub, or from a local folder."""
    from transformers import AutoTokenizer, BertModel
    return BertModel.from_pretrained(name).eval(), AutoTokenizer.from_pretrained(name)

def bert_pass(texts, bert, tok, batch=64, log=None):
    """CAA score and mean-pooled embedding for each cleaned text."""
    ids = tok(texts, truncation=True, max_length=64)['input_ids']
    order = np.argsort([len(i) for i in ids]); caa = np.zeros(len(texts)); emb = np.zeros((len(texts), 768), 'float16')
    for b in range(0, len(order), batch):
        ix = order[b:b + batch]; L = max(len(ids[i]) for i in ix)
        x = torch.zeros(len(ix), L, dtype=torch.long); m = torch.zeros(len(ix), L)
        for r, i in enumerate(ix): x[r, :len(ids[i])] = torch.tensor(ids[i]); m[r, :len(ids[i])] = 1
        with torch.inference_mode(): h = bert(input_ids=x, attention_mask=m).last_hidden_state
        n = h.norm(dim=2); c = m.sum(1); mu = (n * m).sum(1) / c
        sd = (((n - mu[:, None]) ** 2 * m).sum(1) / c).sqrt()
        caa[ix] = (CONFIG['caa_scale'] * sd / mu).clamp(max=1).numpy()
        emb[ix] = ((h * m[..., None]).sum(1) / c[:, None]).numpy()
        if log and b // batch % 100 == 0: log(b, len(order))
    return caa, emb

class BiLSTM(nn.Module):
    def __init__(s, V):
        super().__init__(); c = CONFIG
        s.e = nn.Embedding(V, c['emb'], padding_idx=0); s.l = nn.LSTM(c['emb'], c['hidden'], batch_first=True, bidirectional=True)
        s.d = nn.Dropout(c['dropout']); s.o = nn.Linear(2 * c['hidden'], 1)
    def forward(s, x, n):
        p = nn.utils.rnn.pack_padded_sequence(s.e(x), n, batch_first=True, enforce_sorted=False)
        _, (h, _) = s.l(p); return s.o(s.d(torch.cat([h[0], h[1]], 1))).squeeze(1)

def _enc(texts, voc):
    return [[voc.get(w, 1) for w in t.split()][:CONFIG['max_len']] or [1] for t in texts]
def _batches(E, bs, shuffle, rng):
    o = rng.permutation(len(E)) if shuffle else np.argsort([len(e) for e in E])
    for b in range(0, len(o), bs):
        ix = o[b:b + bs]; n = torch.tensor([len(E[i]) for i in ix]); x = torch.zeros(len(ix), int(n.max()), dtype=torch.long)
        for r, i in enumerate(ix): x[r, :len(E[i])] = torch.tensor(E[i])
        yield ix, x, n

def train_siaa(texts, y, seed=0, val=None, epochs=None):
    from collections import Counter
    torch.manual_seed(seed); rng = np.random.default_rng(seed); y = np.asarray(y, 'float32')
    top = Counter(w for t in texts for w in t.split()).most_common(CONFIG['vocab'] - 2)
    voc = {w: i + 2 for i, (w, _) in enumerate(top)}
    m = BiLSTM(len(voc) + 2); opt = torch.optim.Adam(m.parameters(), CONFIG['lr']); L = nn.BCEWithLogitsLoss(); E = _enc(texts, voc); hist = []
    for ep in range(epochs or CONFIG['epochs']):
        m.train(); tot = 0
        for ix, x, n in _batches(E, CONFIG['batch'], True, rng):
            opt.zero_grad(); l = L(m(x, n), torch.tensor(y[ix])); l.backward(); opt.step(); tot += l.item() * len(ix)
        r = dict(epoch=ep + 1, train_loss=tot / len(E))
        if val: r['val_acc'] = float(((predict_siaa((m, voc), val[0]) > .5) == np.asarray(val[1])).mean())
        hist.append(r)
    return (m, voc), hist

def predict_siaa(mv, texts):
    m, voc = mv; m.eval(); E = _enc(texts, voc); p = np.zeros(len(E))
    with torch.inference_mode():
        for ix, x, n in _batches(E, 512, False, None): p[ix] = torch.sigmoid(m(x, n)).numpy()
    return p

def fuse(df, weights=None):
    w = weights or CONFIG['weights']; s = sum(w.values())
    return sum(df[k] * v for k, v in w.items()) / s

def label(a, t1, t2):
    """0 = Low, 1 = Average, 2 = High"""
    return np.where(a < t1, 0, np.where(a < t2, 1, 2))

def balanced_cutoffs(a):
    """The two values that divide the scores into three groups of equal size."""
    return np.quantile(a, [1/3, 2/3])

def siaa_folds(sarcasm):
    from sklearn.model_selection import StratifiedKFold
    return list(StratifiedKFold(CONFIG['folds'], shuffle=True, random_state=CONFIG['fold_seed']).split(np.zeros(len(sarcasm)), sarcasm))
