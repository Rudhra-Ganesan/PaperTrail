from pathlib import Path

from papertrail.evaluate import match
from papertrail.pdf import Paper
from papertrail.verify import check_answer_numbers, check_claim

PAPER = Paper(
    "synthetic",
    Path("synthetic.pdf"),
    [
        "Introduction. We study dysarthric speech on UASpeech.",
        "Table 2: WER (%) on UASpeech by severity. Proposed Conformer: very low 62.4, low 31.8, mid 18.2, high 4.75. "
        "Baseline TDNN: very low 70.1.",
    ],
)

GOOD = {"metric": "WER", "value": "18.2", "dataset": "UASpeech", "model": "Conformer", "condition": "mid severity",
        "page": 2, "quote": "Proposed Conformer: very low 62.4, low 31.8, mid 18.2"}


def test_verified():
    assert check_claim(GOOD, PAPER)["status"] == "verified"


def test_markdown_table_quote_matches_linebroken_page():
    p = Paper("t", Path("t.pdf"), ["Model\nParams\nMacro F1\nQwen3-Emb-0.6B\n0.6B\n0.953\n0.929\n0.893\n0.689"])
    c = {"metric": "F1", "value": "0.689", "dataset": "", "model": "Qwen3-Emb-0.6B", "page": 1,
         "quote": "| Qwen3-Emb-0.6B | 0.6B | 0.953 | 0.929 | 0.893 | 0.689 |"}
    assert check_claim(c, p)["status"] == "verified"


def test_made_up_number_is_unsupported():
    r = check_claim({**GOOD, "value": "17.9", "quote": "mid 17.9"}, PAPER)
    assert r["status"] == "unsupported"


def test_real_number_wrong_page_is_weak():
    r = check_claim({**GOOD, "page": 1, "quote": "Conformer achieves 18.2 on mid"}, PAPER)
    assert r["status"] == "weak"


def test_unit_conversion_is_caught():
    assert check_claim({**GOOD, "value": "0.182", "quote": "mid 0.182"}, PAPER)["status"] == "unsupported"


def test_hallucinated_dataset_flagged():
    r = check_claim({**GOOD, "dataset": "TORGO"}, PAPER)
    assert any("dataset" in x for x in r["reasons"])


def test_answer_number_check():
    assert check_answer_numbers("Conformer gets 18.2 [synthetic p.2] and 12.9 elsewhere", "18.2 62.4") == ["12.9"]


def test_match_requires_context():
    gold = [{"metric": "WER", "value": "18.2", "dataset": "UASpeech"}]
    assert match([{"metric": "WER", "value": "18.20", "dataset": "UA-Speech"}], gold) == [(0, 0)]
    assert match([{"metric": "accuracy", "value": "18.2", "dataset": "ImageNet"}], gold) == []
