"""
Train and evaluate the Data Science Spam Detection Ensemble Pipeline.
Saves the trained pipeline to backend/spam_model.joblib and real
5-fold cross-validated metrics to backend/model_metrics.json.
"""

import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import VotingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import MinMaxScaler
from sklearn.svm import LinearSVC

from dataset import get_dataset
from features import EmailStructuralFeatures, normalize_email_text


def build_pipeline() -> Pipeline:
    """Build a multi-feature TF-IDF + Structural + Soft-Voting Ensemble pipeline."""
    features = FeatureUnion([
        (
            "word_tfidf",
            TfidfVectorizer(
                preprocessor=normalize_email_text,
                ngram_range=(1, 2),
                min_df=1,
                max_df=0.95,
                sublinear_tf=True,
                stop_words="english",
            ),
        ),
        (
            "char_tfidf",
            TfidfVectorizer(
                preprocessor=normalize_email_text,
                analyzer="char_wb",
                ngram_range=(3, 5),
                min_df=2,
                sublinear_tf=True,
            ),
        ),
        (
            "structural",
            Pipeline([
                ("extract", EmailStructuralFeatures()),
                ("scale", MinMaxScaler()),
            ]),
        ),
    ])

    nb_clf = ComplementNB(alpha=0.5)
    lr_clf = LogisticRegression(alpha=1.0 / 3.0, max_iter=1000, class_weight="balanced", random_state=42)
    svm_clf = CalibratedClassifierCV(
        LinearSVC(C=1.0, class_weight="balanced", random_state=42),
        cv=3,
        method="sigmoid",
    )

    ensemble = VotingClassifier(
        estimators=[
            ("complement_nb", nb_clf),
            ("logistic_reg", lr_clf),
            ("calibrated_svm", svm_clf),
        ],
        voting="soft",
        weights=[1, 2, 2],
    )

    return Pipeline([
        ("features", features),
        ("classifier", ensemble),
    ])


def train_and_save():
    rows = get_dataset()
    texts = [r[0] for r in rows]
    labels = np.array([r[1] for r in rows])

    pipeline = build_pipeline()

    # Honest 5-fold Stratified Cross-Validation metrics
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof_preds = cross_val_predict(pipeline, texts, labels, cv=cv)

    accuracy = round(float(accuracy_score(labels, oof_preds)) * 100, 1)
    precision = round(float(precision_score(labels, oof_preds)) * 100, 1)
    recall = round(float(recall_score(labels, oof_preds)) * 100, 1)
    f1 = round(float(f1_score(labels, oof_preds)) * 100, 1)
    cm = confusion_matrix(labels, oof_preds).tolist()

    # Fit final production model on all samples
    pipeline.fit(texts, labels)

    out_dir = Path(__file__).resolve().parent
    joblib.dump(pipeline, out_dir / "spam_model.joblib")

    metrics = {
        "model_name": "TF-IDF (Word+Char) + Soft-Voting Ensemble (NB + LogReg + Calibrated SVM)",
        "dataset_size": len(texts),
        "spam_samples": int(np.sum(labels == 1)),
        "ham_samples": int(np.sum(labels == 0)),
        "cv_folds": 5,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "confusion_matrix": cm,
    }
    (out_dir / "model_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print("Training complete! 5-fold CV metrics:")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    train_and_save()
