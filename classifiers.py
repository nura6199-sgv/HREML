"""TF-IDF classifiers with the settings in Table 3 of the paper."""
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier

TFIDF = dict(max_features=20000, ngram_range=(1, 2), min_df=2, sublinear_tf=True)

def base():
    return {'SVM': LinearSVC(C=.03, class_weight='balanced'),
            'LR': LogisticRegression(C=.15, max_iter=1000),
            'NB': MultinomialNB(alpha=1.0)}

def fit_fold(Xtr, ytr, Xte, gradient_boosting=True):
    """Predicted levels of all nine classifiers. Voting is the mean probability of LR, NB and a sigmoid-calibrated SVM."""
    from xgboost import XGBClassifier
    out, P = {}, []
    for k, m in base().items():
        m.fit(Xtr, ytr); out[k] = m.predict(Xte)
        if k == 'SVM':
            m = CalibratedClassifierCV(LinearSVC(C=.03, class_weight='balanced'), cv=3).fit(Xtr, ytr)
        P.append(m.predict_proba(Xte))
    out['Voting'] = m.classes_[np.mean(P, 0).argmax(1)]
    out['k-NN'] = KNeighborsClassifier(7).fit(Xtr, ytr).predict(Xte)
    out['DT'] = DecisionTreeClassifier(max_depth=20, class_weight='balanced', random_state=0).fit(Xtr, ytr).predict(Xte)
    out['RF'] = RandomForestClassifier(150, max_depth=12, class_weight='balanced', n_jobs=4, random_state=0).fit(Xtr, ytr).predict(Xte)
    out['XGBoost'] = XGBClassifier(n_estimators=150, max_depth=6, learning_rate=.1, tree_method='hist', n_jobs=4).fit(Xtr, ytr).predict(Xte)
    if gradient_boosting:   # by far the slowest
        out['GB'] = GradientBoostingClassifier(n_estimators=100, learning_rate=.1, random_state=0).fit(Xtr, ytr).predict(Xte)
    return out
