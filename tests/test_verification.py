"""Reviewing a report sentence by sentence."""

import json

from pythia.verification import review_report

SOURCES = [
    {"index": 1, "snippet": "Delphi", "evidence": "The oracle sat at Delphi. It closed in 393."},
    {"index": 2, "snippet": "Priestesses held the office for life and gave answers on 9 days."},
]


class Reviewer:
    """Answers with the given reviews, and keeps what it was asked."""

    def __init__(self, *reviews):
        self.reviews = list(reviews)
        self.prompts = []

    async def generate(self, system, user, json_mode=False, model=None):
        self.prompts.append(user)
        review = self.reviews.pop(0)
        return review if isinstance(review, str) else json.dumps({"unsupported": review})


async def test_a_report_that_matches_its_sources_needs_no_model():
    report = "# Delphi\n\nThe oracle sat at Delphi [1]."
    llm = Reviewer()
    fixed, result = await review_report(llm, report, SOURCES, "m")
    assert (fixed, result.status, llm.prompts) == (report, "pass", [])


async def test_the_model_can_clear_a_sentence_the_word_check_doubted():
    report = "Its seat was a famous sanctuary [1]."
    llm = Reviewer([])
    fixed, result = await review_report(llm, report, SOURCES, "m")
    assert (fixed, result.status) == (report, "pass")
    assert "1 kept after a second look" in result.summary
    assert "Claim 1: Its seat was a famous sanctuary" in llm.prompts[0]


async def test_only_the_failing_sentences_change():
    report = (
        "## Life\n\n"
        "The oracle sat at Delphi [1]. Its priestess ruled Greece for centuries [2]. It is famous.\n\n"
        "- **Office:** Rotated among rich families every decade [2].\n"
        "- **Closing:** The oracle closed in 393 [1].\n\n"
        "## Wealth\n\n"
        "The treasury was the largest in the ancient world [1].\n"
    )
    fixed, result = await review_report(
        Reviewer(
            [
                {"claim": 1, "why": "Nothing about ruling.", "fix": ""},
                {"claim": 2, "why": "It was for life.", "fix": "**Office:** Held for life"},
                {"claim": 3, "why": "Not mentioned.", "fix": None},
            ]
        ),
        report,
        SOURCES,
        "m",
    )
    assert fixed == (
        "## Life\n\n"
        "The oracle sat at Delphi [1]. It is famous.\n\n"
        "- **Office:** Held for life [2]\n"
        "- **Closing:** The oracle closed in 393 [1]."
    )
    assert [i["action"] for i in result.issues] == ["removed", "corrected", "removed"]
    assert result.status == "fail"
    assert "3 of 5 cited sentences" in result.summary


async def test_a_correction_with_a_new_number_is_not_trusted():
    report = "The temple hosted visitors for weeks [2]. The oracle sat at Delphi [1]."
    fixed, result = await review_report(
        Reviewer([{"claim": 1, "why": "?", "fix": "Answers were given on 12 days [2]."}]),
        report,
        SOURCES,
        "m",
    )
    assert fixed == "The oracle sat at Delphi [1]."
    assert result.issues[0]["action"] == "removed"


async def test_table_rows_are_reported_but_kept():
    report = "| Site | Open |\n|---|---|\n| Delphi oracle | always, every day [2] |"
    fixed, result = await review_report(
        Reviewer([{"claim": 1, "why": "9 days.", "fix": "x"}]), report, SOURCES, "m"
    )
    assert fixed == report
    assert result.issues[0]["action"] == "kept"


async def test_a_review_that_did_not_happen_is_not_a_pass():
    report = "Its seat was a famous sanctuary [1]."
    for answer in ("not json", "{}", '{"unsupported": [{"claim": "first"}]}'):
        fixed, result = await review_report(Reviewer(answer), report, SOURCES, "m")
        assert (fixed, result.status) == (report, "unchecked")


async def test_a_report_without_citations_fails():
    _, result = await review_report(Reviewer(), "The oracle sat at Delphi.", SOURCES, "m")
    assert result.status == "fail"


async def test_a_correction_keeps_its_citation_inside_the_sentence():
    report = "Its seat was a famous sanctuary [1]. It is old."
    review = [{"claim": 1, "why": "Fame.", "fix": "It sat in a sanctuary at Delphi. [1]"}]
    fixed, _ = await review_report(Reviewer(review), report, SOURCES, "m")
    assert fixed == "It sat in a sanctuary at Delphi [1]. It is old."
