"""Tests for stratified splits and model quality against the dummy baseline."""

from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_score

from src.baseline import build_dummy_baseline, build_word_char_logreg
from src.data_utils import RANDOM_STATE, create_or_load_splits, get_split_frames, load_dataset
from src.models import build_word_char_linear_svc


def test_splits_are_disjoint_and_stratified():
    df = load_dataset()
    splits = create_or_load_splits(df)
    train_set = set(splits["train"])
    val_set = set(splits["val"])
    test_set = set(splits["test"])

    # Strictly disjoint and complete coverage
    assert train_set.isdisjoint(val_set)
    assert train_set.isdisjoint(test_set)
    assert val_set.isdisjoint(test_set)
    assert len(train_set | val_set | test_set) == len(df)

    # Approximate 70 / 15 / 15 split
    assert len(train_set) == 201
    assert len(val_set) == 43
    assert len(test_set) == 44

    # Every split contains all 3 classes in balanced proportions
    for split_name in ("train", "val", "test"):
        counts = df.iloc[splits[split_name]]["label"].value_counts().to_dict()
        assert set(counts.keys()) == {"negative", "neutral", "positive"}
        assert max(counts.values()) - min(counts.values()) <= 1


def test_both_models_outperform_dummy_baseline():
    df = load_dataset()
    train_df, _, test_df = get_split_frames(df)

    dummy = build_dummy_baseline()
    dummy.fit(train_df["clean_text"], train_df["label"])
    dummy_test_f1 = f1_score(
        test_df["label"], dummy.predict(test_df["clean_text"]), average="macro"
    )

    logreg = build_word_char_logreg(RANDOM_STATE)
    logreg.fit(train_df["clean_text"], train_df["label"])
    logreg_test_f1 = f1_score(
        test_df["label"], logreg.predict(test_df["clean_text"]), average="macro"
    )

    svc = build_word_char_linear_svc(RANDOM_STATE)
    svc.fit(train_df["clean_text"], train_df["label"])
    svc_test_f1 = f1_score(
        test_df["label"], svc.predict(test_df["clean_text"]), average="macro"
    )

    assert logreg_test_f1 > dummy_test_f1 + 0.25
    assert svc_test_f1 > dummy_test_f1 + 0.25

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    logreg_cv = cross_val_score(
        build_word_char_logreg(RANDOM_STATE),
        df["clean_text"],
        df["label"],
        cv=cv,
        scoring="f1_macro",
    ).mean()
    dummy_cv = cross_val_score(
        build_dummy_baseline(),
        df["clean_text"],
        df["label"],
        cv=cv,
        scoring="f1_macro",
    ).mean()
    assert logreg_cv > dummy_cv + 0.25
