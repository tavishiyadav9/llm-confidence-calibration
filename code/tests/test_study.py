import numpy as np
import pytest

from config import LETTERS, Settings
from data import overlap, split_passages, to_row
from metrics import answers, auroc, ece, fit_temperature, paired_bootstrap, softmax, summarize, temperature_split
from prompts import build_prompt, encode_example, letter_token_ids
from run_study import evaluate


class WordTokenizer:
    """Splits on spaces, like the parts of a real tokenizer these functions rely on."""

    def __init__(self):
        self.words = {}

    def __call__(self, text):
        return {"input_ids": [1] + [self.words.setdefault(w, len(self.words) + 3)
                                    for w in text.split()]}


ROW = to_row("Who wins?", ["w", "x", "y", "z"], 1)


def test_ece_counts_confidence_of_exactly_one():
    assert ece([1.0, 1.0], [0, 0]) == pytest.approx(1.0)
    assert ece([1.0, 1.0, 0.5, 0.5], [1, 0, 1, 0]) == pytest.approx(0.25)


def test_ece_is_zero_when_calibrated():
    assert ece([0.75] * 4, [1, 1, 1, 0]) == pytest.approx(0)


def test_choice_is_always_the_top_score():
    scores = np.random.default_rng(0).normal(size=(500, 4)) * 20
    choice, confidence = answers(scores)
    assert (choice == scores.argmax(axis=1)).all()
    assert (confidence >= 0.25).all()


def test_softmax_handles_large_scores():
    assert softmax([[1000, 0, 0, 0]])[0, 0] == pytest.approx(1)


def test_auroc_with_ties():
    assert auroc([0.9, 0.8, 0.2, 0.1], [1, 1, 0, 0]) == 1
    assert auroc([0.5, 0.5, 0.5, 0.5], [1, 0, 1, 0]) == 0.5
    assert auroc([0.9, 0.5, 0.5, 0.1], [1, 1, 0, 0]) == pytest.approx(0.875)


def test_temperature_recovers_known_value():
    rng = np.random.default_rng(1)
    true = rng.normal(size=(20000, 4)) * 2
    key = np.array([rng.choice(4, p=p) for p in softmax(true)])
    assert fit_temperature(true * 3, key) == pytest.approx(3, rel=0.05)


def test_temperature_keeps_the_same_answers():
    scores = np.random.default_rng(2).normal(size=(200, 4))
    assert (answers(scores)[0] == answers(scores, 7)[0]).all()


def test_split_has_no_shared_questions():
    fit, held_out = temperature_split(1534)
    assert not set(fit) & set(held_out)
    assert len(fit) + len(held_out) == 1534


def test_summary_counts_sure_and_wrong():
    result = summarize([[50, 0, 0, 0], [50, 0, 0, 0], [0.1, 0, 0, 0], [0, 50, 0, 0]], [0, 1, 0, 1])
    assert result["sure_and_wrong"] == 0.25 and result["sure_and_right"] == 0.5
    assert result["answers_by_letter"] == [3, 1, 0, 0]


def test_bootstrap_of_identical_systems_is_zero():
    scores = np.random.default_rng(3).normal(size=(60, 4))
    result = paired_bootstrap(scores, scores, np.zeros(60, int), "accuracy", repeats=50)
    assert result == {"difference": 0, "low": 0, "high": 0}


def test_prompt_is_the_same_apart_from_background():
    plain, with_background = build_prompt(ROW), build_prompt(ROW, ["Some law."])
    assert "Background" not in plain and "Some law." in with_background
    assert plain.split("Who wins?")[1] == with_background.split("Who wins?")[1]


def test_braces_in_a_question_are_safe():
    assert "{x}" in build_prompt({**ROW, "question": "What is {x}?"})


def test_training_never_cuts_the_answer():
    tokenizer = WordTokenizer()
    ids, labels = encode_example(tokenizer, build_prompt({**ROW, "question": "word " * 5000}), "B")
    assert labels[-1] == ids[-1] == tokenizer("B")["input_ids"][1]
    assert set(labels[:-1]) == {-100}


def test_letter_tokens_are_distinct():
    assert len(set(letter_token_ids(WordTokenizer()))) == len(LETTERS)


def test_overlap_ignores_case_and_punctuation():
    assert overlap([{**ROW, "question": "WHO wins"}, {**ROW, "question": "New"}], [ROW]) == [0]


def test_passages_cover_the_text():
    words = [str(i) for i in range(400)]
    parts = split_passages(" ".join(words), 150, 30)
    assert set(" ".join(parts).split()) == set(words)
    assert all(len(p.split()) <= 150 for p in parts)


def test_report_covers_every_system():
    rng = np.random.default_rng(4)
    key = rng.integers(0, 4, 80)
    report = evaluate({n: rng.normal(size=(80, 4)) for n in ("base", "rag", "fine_tuned")}, key, Settings())
    assert set(report["systems"]) == {"base", "rag", "fine_tuned"}
    assert set(report["differences_from_base"]) == {"rag", "fine_tuned"}
