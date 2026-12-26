"""Rebuilds work/hreml_train.csv and work/hreml_external.csv from raw/ and the published scores, without recomputing them.

These two files hold the texts. They are the input of 2_classifiers.py and of the notebook. Do not publish them."""
import os
import pandas as pd
import sources as S

os.makedirs('work', exist_ok=True)
rows = S.training_rows().drop_duplicates('text'); t = pd.read_csv('data/scores_train.csv.gz')
t = t.merge(rows[['file', 'row', 'text']], on=['file', 'row'], how='left', validate='1:1')
e = pd.read_csv('data/scores_external.csv.gz', keep_default_na=False)
e = e.merge(S.external_rows(rows.text)[['set', 'file', 'row', 'field', 'text']], on=['set', 'file', 'row', 'field'], how='left', validate='1:1')
assert t.text.notna().all() and e.text.notna().all(), 'The files in raw/ are not the versions used in the paper'
assert (t.text.str.split().str.len() == t.words).all() and (e.text.str.split().str.len() == e.words).all()
t[['text', 'source', 'y_paper', 'y_balanced', 'fold_paper', 'fold_balanced']].to_csv('work/hreml_train.csv', index=False)
e.drop(columns=['file', 'row', 'field', 'words']).to_csv('work/hreml_external.csv', index=False)
print(len(t), 'training texts and', len(e), 'external texts written to work/')
