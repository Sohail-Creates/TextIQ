"""
pipeline.py
-----------
TextIQ machine learning pipeline.

Covers all Lab 7 objectives:
    1. TF-IDF feature extraction        - sklearn TfidfVectorizer
    2. Naive Bayes classifier            - MultinomialNB
    3. Support Vector Machine            - LinearSVC
    4. Logistic Regression              - LogisticRegression
    5. Compare model performance         - compare_results()
    6. Standard evaluation metrics       - accuracy, precision, recall, F1
"""

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes              import MultinomialNB
from sklearn.svm                      import LinearSVC
from sklearn.linear_model             import LogisticRegression
from sklearn.model_selection          import train_test_split
from sklearn.metrics                  import (accuracy_score, precision_score,
                                              recall_score, f1_score,
                                              confusion_matrix, classification_report)
from sklearn.pipeline                 import Pipeline
from sklearn.calibration              import CalibratedClassifierCV
import numpy as np


# ---------------------------------------------------------------------------
# TF-IDF settings
# ---------------------------------------------------------------------------

TFIDF_PARAMS = dict(
    max_features = 5000,
    ngram_range  = (1, 2),      # unigrams and bigrams
    sublinear_tf = True,        # apply log normalisation to TF
    min_df       = 1,
    max_df       = 0.95,
    strip_accents= "unicode",
    analyzer     = "word",
    stop_words   = "english",
)


# ---------------------------------------------------------------------------
# Build the three classifier pipelines
# ---------------------------------------------------------------------------

def build_pipelines(nb_alpha, svm_c, lr_c, lr_max_iter):
    """
    Each pipeline is: TfidfVectorizer -> Classifier.
    All three receive identical TF-IDF settings so the comparison is fair.
    SVM is wrapped in CalibratedClassifierCV to produce probability outputs.
    """
    nb_pipe = Pipeline([
        ("tfidf", TfidfVectorizer(**TFIDF_PARAMS)),
        ("clf",   MultinomialNB(alpha=nb_alpha)),
    ])

    svm_base = LinearSVC(C=svm_c, max_iter=2000, random_state=42)
    svm_pipe = Pipeline([
        ("tfidf", TfidfVectorizer(**TFIDF_PARAMS)),
        ("clf",   CalibratedClassifierCV(svm_base, cv=3)),
    ])

    lr_pipe = Pipeline([
        ("tfidf", TfidfVectorizer(**TFIDF_PARAMS)),
        ("clf",   LogisticRegression(C=lr_c, max_iter=lr_max_iter,
                                     solver="lbfgs",
                                     random_state=42)),
    ])

    return {"Naive Bayes": nb_pipe, "SVM": svm_pipe, "Logistic Regression": lr_pipe}


# ---------------------------------------------------------------------------
# Training and evaluation
# ---------------------------------------------------------------------------

def train_and_evaluate(texts, labels, test_size=0.20, seed=42,
                       nb_alpha=0.1, svm_c=1.0, lr_c=1.0, lr_max_iter=1000):
    """
    Split data, train all three pipelines, evaluate on the test set.

    Returns a dict with:
        results     - per-model metrics dict
        X_test      - held-out text documents
        y_test      - true labels for test set
        y_preds     - predicted labels per model
        pipelines   - fitted pipeline objects (used for prediction later)
        classes     - sorted list of category names
        split_info  - sizes of train and test sets
    """
    X_train, X_test, y_train, y_test = train_test_split(
        texts, labels, test_size=test_size, random_state=seed, stratify=labels
    )

    pipelines = build_pipelines(nb_alpha, svm_c, lr_c, lr_max_iter)
    classes   = sorted(set(labels))
    results   = {}
    y_preds   = {}

    for name, pipe in pipelines.items():
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)
        y_preds[name] = y_pred

        results[name] = {
            "accuracy" : round(accuracy_score(y_test, y_pred), 4),
            "precision": round(precision_score(y_test, y_pred, average="weighted",
                                               zero_division=0), 4),
            "recall"   : round(recall_score(y_test, y_pred, average="weighted",
                                            zero_division=0), 4),
            "f1"       : round(f1_score(y_test, y_pred, average="weighted",
                                        zero_division=0), 4),
            "confusion_matrix": confusion_matrix(y_test, y_pred, labels=classes).tolist(),
            "report"   : classification_report(y_test, y_pred, target_names=classes,
                                               zero_division=0),
        }

    return {
        "results"   : results,
        "X_test"    : X_test,
        "y_test"    : y_test,
        "y_preds"   : y_preds,
        "pipelines" : pipelines,
        "classes"   : classes,
        "split_info": {"train": len(X_train), "test": len(X_test)},
    }


# ---------------------------------------------------------------------------
# Predict a new document
# ---------------------------------------------------------------------------

def predict_text(text, pipelines, classes):
    """
    Run all three fitted pipelines on a single new text.

    Returns a dict:
        {model_name: {"label": str, "confidence": float, "proba": {class: prob}}}
    """
    out = {}
    for name, pipe in pipelines.items():
        label = pipe.predict([text])[0]
        proba = pipe.predict_proba([text])[0]
        out[name] = {
            "label"     : label,
            "confidence": round(float(proba.max()), 4),
            "proba"     : {cls: round(float(p), 4) for cls, p in zip(classes, proba)},
        }
    return out


# ---------------------------------------------------------------------------
# TF-IDF feature inspection
# ---------------------------------------------------------------------------

def get_top_features(pipeline, class_names, top_n=15):
    """
    Extract the top TF-IDF feature weights per class from a Naive Bayes pipeline.
    These are the words most associated with each category.

    Returns: {class_name: [(word, score), ...]}
    """
    vectorizer = pipeline.named_steps["tfidf"]
    clf        = pipeline.named_steps["clf"]
    feature_names = vectorizer.get_feature_names_out()

    top_features = {}
    if hasattr(clf, "feature_log_prob_"):
        log_probs = clf.feature_log_prob_    # shape (n_classes, n_features)
        for i, cls in enumerate(class_names):
            scores = log_probs[i]
            top_idx = np.argsort(scores)[::-1][:top_n]
            top_features[cls] = [(feature_names[j], float(scores[j])) for j in top_idx]
    return top_features


def get_tfidf_weights(pipeline, text, top_n=12):
    """
    Get the TF-IDF weight of each word in a specific input text.
    Used to explain why the model classified the text a certain way.
    """
    vectorizer = pipeline.named_steps["tfidf"]
    vec        = vectorizer.transform([text])
    feature_names = vectorizer.get_feature_names_out()
    scores     = vec.toarray()[0]

    word_scores = [
        (feature_names[i], float(scores[i]))
        for i in range(len(scores))
        if scores[i] > 0
    ]
    word_scores.sort(key=lambda x: x[1], reverse=True)
    return word_scores[:top_n]