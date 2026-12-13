"""Turn noisy defect codes into reliable issues.

Operators pick defect codes under time pressure and a large share are wrong, so counting
by raw code puts cost in the wrong buckets. We use confident learning: a text model is
trained on the (noisy) codes themselves, out-of-fold probabilities show where the
description strongly contradicts the code, and those events are re-coded. Random coding
noise averages out in training, so the model learns what each code really looks like.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict

FRIENDLY = {
    "DIM-CRK": "Cracked housings", "ASM-TRQ": "Loose fasteners", "LBL-ERR": "Labeling errors",
    "BND-FAIL": "Bond / adhesive failures", "DIM-OOT": "Dimensional rejects", "ASM-MISS": "Missing / unseated seals",
    "COS-SCR": "Cosmetic damage", "PKG-DMG": "Shipping damage", "ELE-FAIL": "Electrical failures",
    "ASM-WRONG": "Wrong part / kitting",
}


@dataclass
class IssueResult:
    code: pd.Series            # corrected defect code
    recoded: pd.Series         # True where the original code was changed
    confidence: pd.Series
    names: dict
    terms: dict
    recode_rate: float


def discover(ev: pd.DataFrame, threshold: float = 0.6, seed: int = 0) -> IssueResult:
    y = ev.defect_code.replace("", "UNCODED").to_numpy()
    word = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, stop_words="english")
    char = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3, sublinear_tf=True, max_features=20000)
    Xw = word.fit_transform(ev.text)
    X = hstack([Xw, char.fit_transform(ev.text)]).tocsr()
    counts = pd.Series(y).value_counts()
    keep = np.isin(y, counts[counts >= 5].index)
    clf = LogisticRegression(C=2.0, max_iter=3000)
    folds = StratifiedKFold(5, shuffle=True, random_state=seed)
    proba = np.zeros((len(y), len(np.unique(y[keep]))))
    proba[keep] = cross_val_predict(clf, X[keep], y[keep], cv=folds, method="predict_proba")
    clf.fit(X[keep], y[keep])
    classes = clf.classes_
    if (~keep).any():
        proba[~keep] = clf.predict_proba(X[~keep])
    best = classes[proba.argmax(1)]
    conf = proba.max(1)
    change = (best != y) & ((conf >= threshold) | (y == "UNCODED") | ~keep)
    code = np.where(change, best, y)

    names_arr = np.array(word.get_feature_names_out())
    names, terms = {}, {}
    for c in np.unique(code):
        m = code == c
        names[c] = FRIENDLY.get(c, c)
        mean_in = np.asarray(Xw[m].mean(0)).ravel()
        mean_out = np.asarray(Xw[~m].mean(0)).ravel() if (~m).any() else 0
        lift = mean_in - mean_out
        terms[c] = [t for t in names_arr[np.argsort(lift)[::-1]] if " " not in t][:6]
    return IssueResult(pd.Series(code, index=ev.index), pd.Series(change, index=ev.index),
                       pd.Series(conf, index=ev.index), names, terms, float(change.mean()))
