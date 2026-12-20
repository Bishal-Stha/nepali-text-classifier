"""Classical baseline pipelines for Nepali sentiment classification.

Note on Devanagari tokenization:
scikit-learn's default ``token_pattern=r"(?u)\\b\\w\\w+\\b"`` splits Devanagari
words at combining vowel signs (matras like ``ा``, ``ि``, ``े``) because regex
``\\w`` omits Unicode combining marks. Since ``src.clean.clean_text`` already
strips punctuation and danda, we use ``token_pattern=r"\\S+"`` so full Nepali
words stay intact.
"""

from __future__ import annotations

from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline

WORD_TOKEN_PATTERN = r"\S+"


def build_dummy_baseline() -> Pipeline:
    """Stratified-random / most-frequent reference dummy baseline."""
    return Pipeline(
        [
            ("clf", DummyClassifier(strategy="most_frequent")),
        ]
    )


def build_word_tfidf_logreg(random_state: int = 42) -> Pipeline:
    """Simple word-only TF-IDF + balanced Logistic Regression baseline."""
    return Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    analyzer="word",
                    token_pattern=WORD_TOKEN_PATTERN,
                    ngram_range=(1, 2),
                    min_df=1,
                    sublinear_tf=True,
                ),
            ),
            (
                "clf",
                LogisticRegression(
                    C=2.0,
                    class_weight="balanced",
                    max_iter=1000,
                    random_state=random_state,
                ),
            ),
        ]
    )


def build_word_char_features() -> FeatureUnion:
    """Combined word (1-2) and char_wb (3-5) TF-IDF features.

    Character n-grams help absorb Nepali inflection, spelling variation
    (e.g., ``धेरै`` vs ``धेरइ``), and unseen compound forms.
    """
    return FeatureUnion(
        [
            (
                "word",
                TfidfVectorizer(
                    analyzer="word",
                    token_pattern=WORD_TOKEN_PATTERN,
                    ngram_range=(1, 2),
                    min_df=1,
                    sublinear_tf=True,
                ),
            ),
            (
                "char",
                TfidfVectorizer(
                    analyzer="char_wb",
                    ngram_range=(3, 5),
                    min_df=2,
                    sublinear_tf=True,
                ),
            ),
        ]
    )


def build_word_char_logreg(random_state: int = 42) -> Pipeline:
    """Primary classical baseline: word + char_wb TF-IDF + LogisticRegression."""
    return Pipeline(
        [
            ("features", build_word_char_features()),
            (
                "clf",
                LogisticRegression(
                    C=3.0,
                    class_weight="balanced",
                    max_iter=1000,
                    random_state=random_state,
                ),
            ),
        ]
    )
