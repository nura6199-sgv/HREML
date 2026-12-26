# HREML: an automatic scoring method for ambiguity-related signals in short texts

Code, computed scores and model predictions for the paper "HREML: A Hybrid Automatic Scoring Method for Ambiguity-Related Signals in Short Texts, Its Reproducibility by Machine Learning Models, and Its Agreement with Human Labels".

HREML combines five component scores into one score between 0 and 1:

`A(T) = 0.15 PAA + 0.15 DAA + 0.20 SAA + 0.25 SIAA + 0.25 CAA`

The score is then divided into three levels, Low, Average and High. **The levels are the output of a scoring rule and not human judgments of ambiguity.** In the paper, the score did not agree with human labels of irony (AUC 0.506) or ambiguity (AUC 0.518) better than chance.

## Contents

| Path | What it is |
|---|---|
| `hreml.py` | Text cleaning, the five components, the weighted sum and the levels. All constants are in `CONFIG`. |
| `classifiers.py` | The TF-IDF classifiers and their settings |
| `sources.py` | Reads the original dataset files, cleans the texts and removes duplicates |
| `1_score_texts.py` | Computes all scores, levels and folds |
| `2_classifiers.py` | Five-fold cross-validation of the TF-IDF classifiers |
| `notebooks/transformers_and_external_test.ipynb` | BERT and RoBERTa, and the external test (needs a GPU; written for Kaggle) |
| `collect_predictions.py` | Joins the outputs of the two steps above |
| `3_tables.py` | Recomputes the numbers in the paper's result tables |
| `attach_texts.py` | Puts the texts back beside the published scores |
| `data/` | Scores, levels and folds for 67,759 training texts and 7,793 external texts, without the texts |
| `results/` | Predictions of every model, run information, and the tables as CSV files |

## Check the paper's numbers

This needs no dataset download and no GPU, and takes about a minute.

```
pip install -r requirements.txt
python 3_tables.py
```

## Repeat the whole study

1. Download the source datasets and put the files in `raw/` under these names:

| File in `raw/` | Source |
|---|---|
| `headlines_v1.json` (26,709 rows) | News Headlines Dataset for Sarcasm Detection, version 1: https://www.kaggle.com/datasets/rmisra/news-headlines-dataset-for-sarcasm-detection |
| `headlines_v2.json` (28,619 rows) | Version 2: same page, or `Sarcasm_Headlines_Dataset.json` in https://github.com/rishabhmisra/News-Headlines-Dataset-For-Sarcasm-Detection |
| `training.1600000.processed.noemoticon.csv` | Sentiment140: http://help.sentiment140.com/ |
| `tweeteval_irony/` | Folder `datasets/irony` of https://github.com/cardiffnlp/tweeteval (SemEval-2018 Task 3) |
| `ambient/` | Folder `AmbiEnt` of https://github.com/alisawuffles/ambient |

SHA-256 of the files used:

```
a0ef80faee87588f307aceb44eba562bc5c6b6f655c96c91677ae2fcc554ac51  headlines_v1.json
ab0faf86c2dbbef47a95080bc7601981f3ea9dc48ccca73382f90b9a56e02b49  headlines_v2.json
08cba6317a49528fcd074f9043aafcd5ad6c6be45ede159c4e36cec33af24afe  training.1600000.processed.noemoticon.csv
```

2. Download the NLTK data: `python -m nltk.downloader wordnet vader_lexicon`
3. Either rebuild the scores with `python 1_score_texts.py`, or keep the published scores and only add the texts with `python attach_texts.py`. Both write `work/hreml_train.csv` and `work/hreml_external.csv`. The first also replaces the published files in `data/`; use `--out FOLDER` to write elsewhere.
4. Run `python 2_classifiers.py`. Gradient Boosting takes most of the time; `--no-gb` skips it.
5. Run the notebook on Kaggle with the two files from `work/` as a **private** dataset (about 3 hours on a T4 GPU). Unpack its output here.
6. Run `python collect_predictions.py hreml_kaggle_results`, then `python 3_tables.py`.

The sarcasm model (SIAA) and the transformers are trained neural networks, so a new run can differ slightly from the published scores. The other four components do not depend on training.

## Why the texts are not included

No license that allows redistribution was found for the headlines or for Sentiment140, and X (Twitter) does not allow tweet texts to be passed on. Each row in `data/` therefore names its source file and row number, and `attach_texts.py` restores the texts from your own copies. Do not publish the contents of `raw/` or `work/`.

## Columns in `data/`

- `file`, `row`: source file and row number, counted from 1. For AmbiEnt, `field` says whether the text is the premise or the hypothesis.
- `PAA`, `DAA`, `SAA`, `SIAA`, `CAA`, `A`: component scores and the combined score
- `y_balanced`: level with three classes of equal size. `y_paper`: level with the fixed cut-offs 0.35 and 0.65. 0 = Low, 1 = Average, 2 = High.
- `fold_balanced`, `fold_paper`: cross-validation folds
- `human` (external texts): 1 if the dataset's annotators labeled the text ironic or ambiguous, otherwise 0

In `results/`, column names have the form `classes|model` or `classes|model|level`, where `paper` means the fixed cut-offs.

## Use of AI

This code was written with the help of Claude (Anthropic).
