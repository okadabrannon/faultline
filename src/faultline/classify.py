"""6M (Ishikawa) category classifier for free-text quality events.

QA teams usually tag only a fraction of events with a fishbone category. We learn from
those tags (plus a small seed lexicon so the model works even with very few tags) and
classify everything else, with a calibrated confidence so uncertain calls go to review.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.preprocessing import OneHotEncoder

from .data import CATEGORIES

SEED_LEXICON = {
    "Materials": ["resin", "brittle", "crack", "material", "supplier", "component", "lot", "fracture"],
    "Machines": ["torque", "driver", "tool", "fixture", "machine", "press", "screw", "fastener"],
    "Methods": ["label", "sop", "procedure", "revision", "traveler", "instruction", "template", "kit"],
    "Measurement": ["cmm", "gauge", "remeasure", "calibration", "oot", "tolerance", "measurement", "inspection"],
    "Environment": ["humidity", "moisture", "cure", "adhesive", "temperature", "transit", "wet", "shipping"],
    "Manpower": ["operator", "missed", "skipped", "training", "oring", "seal", "new hire", "not installed"],
}


def keyword_baseline(text: pd.Series) -> pd.Series:
    def one(t: str) -> str:
        scores = {c: sum(w in t for w in ws) for c, ws in SEED_LEXICON.items()}
        best = max(scores, key=scores.get)
        return best if scores[best] > 0 else ""
    return text.map(one)


@dataclass
class ClassifierResult:
    category: pd.Series
    confidence: pd.Series
    needs_review: pd.Series
    cv_accuracy: float
    n_train: int
    keyword_agreement: float
    top_terms: dict


def classify(ev: pd.DataFrame, review_below: float = 0.55) -> ClassifierResult:
    word = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
    char = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3, sublinear_tf=True, max_features=20000)
    enc = OneHotEncoder(handle_unknown="ignore")
    Xw = word.fit_transform(ev.text)
    Xc = char.fit_transform(ev.text)
    Xd = enc.fit_transform(ev[["defect_code"]].astype(str)) * 0.5  # noisy, down-weighted
    X = hstack([Xw, Xc, Xd]).tocsr()

    tagged = ev.qa_category.isin(CATEGORIES).to_numpy()
    y = ev.qa_category.to_numpy()
    # weak labels from the lexicon fill in categories QA rarely tags
    kw = keyword_baseline(ev.text).to_numpy()
    use_kw = (~tagged) & (kw != "")
    rng = np.random.default_rng(0)
    use_kw &= rng.random(len(ev)) < 0.15
    train = tagged | use_kw
    y_train = np.where(tagged, y, kw)[train]
    w_train = np.where(tagged, 1.0, 0.35)[train]

    clf = LogisticRegression(C=4.0, max_iter=3000, class_weight="balanced")
    cv = StratifiedKFold(5, shuffle=True, random_state=0)
    Xt = X[train]
    pred_cv = cross_val_predict(clf, Xt, y_train, cv=cv, params={"sample_weight": w_train})
    is_qa = tagged[train]
    cv_acc = float((pred_cv[is_qa] == y_train[is_qa]).mean()) if is_qa.any() else float("nan")

    clf.fit(Xt, y_train, sample_weight=w_train)
    proba = clf.predict_proba(X)
    classes = clf.classes_
    pred = classes[proba.argmax(1)]
    conf = proba.max(1)
    # keep QA's own tag where it exists; the model is for the untagged events
    category = np.where(tagged, y, pred)
    confidence = np.where(tagged, 1.0, conf)

    names = np.array(word.get_feature_names_out())
    top = {}
    nw = Xw.shape[1]
    for i, c in enumerate(classes):
        coef = clf.coef_[i][:nw]
        top[c] = [t for t in names[np.argsort(coef)[::-1][:6]]]

    agree = float((kw[~tagged] == pred[~tagged]).mean()) if (~tagged).any() else float("nan")
    return ClassifierResult(
        category=pd.Series(category, index=ev.index),
        confidence=pd.Series(confidence, index=ev.index),
        needs_review=pd.Series(confidence < review_below, index=ev.index),
        cv_accuracy=cv_acc, n_train=int(tagged.sum()), keyword_agreement=agree, top_terms=top,
    )
