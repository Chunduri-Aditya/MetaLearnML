"""The study says what the committed files say, and no more."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
STUDY = ROOT / "docs" / "STUDY.md"
PLACE = re.compile(r"`([\w./-]+):(\d+)`")
NUMBER = re.compile(r"-?\d[\d,]*(?:\.\d+)?%?")


def _figures() -> list[tuple[str, list[str], str]]:
    """The rows of the tables that name a file and a line: what, the figures, the cited lines."""
    rows = []
    for line in STUDY.read_text(encoding="utf-8").splitlines():
        cells = [cell.strip() for cell in line.strip("|").split("|")]
        places = PLACE.findall(cells[-1]) if line.startswith("|") else []
        if places:
            cited = [
                (ROOT / name).read_text(encoding="utf-8").splitlines()[int(number) - 1]
                for name, number in places
            ]
            rows.append((cells[0], NUMBER.findall(cells[1]), "\n".join(cited)))
    return rows


def test_every_figure_in_a_table_of_the_study_stands_on_the_line_that_it_cites():
    rows = _figures()
    assert len(rows) >= 15
    for what, figures, cited in rows:
        assert figures, f"{what}: no figure"
        found = iter(NUMBER.findall(cited))
        # Each figure has to come after the one before it.
        missing = [figure for figure in figures if figure not in found]
        assert not missing, f"{what}: {missing} not in this order in {cited!r}"


def test_the_study_opens_with_the_negative_result():
    opening = STUDY.read_text(encoding="utf-8").split("\n## ")[1]
    assert opening.startswith("The answer\n")
    first = opening.split("\n\n")[1]
    assert "was not met" in first
    assert "15 OpenML datasets" in first and "`balanced-15-v1`" in first


@pytest.mark.parametrize("document", ["docs/STUDY.md", "README.md"])
def test_no_exploratory_saving_is_stated_outside_the_recorded_output(document):
    text = (ROOT / document).read_text(encoding="utf-8")
    recorded = (ROOT / "docs/showcase/evidence/12-study.txt").read_text(encoding="utf-8")
    for saving in ("32.4%", "29.7%"):
        assert saving in recorded
        assert saving not in text


def test_the_readme_links_the_study():
    assert "](docs/STUDY.md)" in (ROOT / "README.md").read_text(encoding="utf-8")


def test_the_readme_opens_as_a_study_and_holds_the_finding_in_one_section():
    opening, *sections = (ROOT / "README.md").read_text(encoding="utf-8").split("\n## ")
    _title, question, answer, *_ = opening.split("\n\n")
    assert question.startswith("A study")
    assert "was not met" in answer
    assert "15 OpenML datasets" in answer and "`balanced-15-v1`" in answer
    assert "](docs/STUDY.md)" in opening
    # The only saving that the opening names is the one of the rule, with its interval.
    assert set(re.findall(r"[\d.]+%", opening)) == {"0.0%", "50.0%", "95%"}

    assert sections[0].startswith("The finding\n")
    holding = [section.split("\n")[0] for section in sections if "Median saving" in section]
    assert holding == ["The finding"]


def test_the_study_puts_the_count_against_a_random_order_in_no_table():
    """It was made after the results were known: the study names its status and its file."""
    text = STUDY.read_text(encoding="utf-8")
    for row in ("12-study.txt:64", "12-study.txt:65", "14 / 0 / 1", "13 / 0 / 2"):
        assert row not in text
    words = " ".join(text.split())
    count = words.index("holds an exploratory count, test by test, of both orders against a random")
    assert "`docs/showcase/evidence/12-study.txt` (lines 64 and 65)" in words[count - 80 : count]
    assert "is no result of this study" in words[count : count + 200]
    assert "ahead of a random one" not in words


@pytest.mark.parametrize("document", ["README.md", "docs/showcase/index.html"])
def test_the_count_against_a_random_order_comes_after_its_status_and_its_file(document):
    words = " ".join((ROOT / document).read_text(encoding="utf-8").split())
    assert words.count("n exploratory count in the recorded run") == 1
    status = words.index("n exploratory count in the recorded run")
    number = words.index("on 14 of the 15")
    assert "12-study.txt" in words[status:number]
    assert "made after the results were known" in words[status:number]
    # The number stands there and nowhere else, and nothing argues from it.
    assert words.count("on 14 of the 15") == 1
    assert not re.search(r"14 of 15 tables|does not mean that no order helps", words)


def test_the_cost_of_the_stored_notes_is_counted_from_its_record_and_names_who_chose_the_tables():
    record = (ROOT / "docs/showcase/evidence/13-benchmark-notes.txt").read_text(encoding="utf-8")
    runs = re.findall(
        r"--autopilot (\w+)\.csv .*--max-candidates 5( --benchmark-notes)?\n(?:.+\n)*?"
        r"Cross validation: ([\d.]+)",
        record,
    )
    without = {table: float(score) for table, notes, score in runs if not notes}
    with_notes = {table: float(score) for table, notes, score in runs if notes}
    assert set(without) == set(with_notes) == {"breast_cancer", "wine", "diabetes", "digits"}
    same = sum(with_notes[table] == without[table] for table in without)
    lower = sum(with_notes[table] < without[table] for table in without)
    assert (same, lower) == (1, 3)

    for document in ("README.md", "docs/STUDY.md", "docs/showcase/index.html"):
        words = " ".join((ROOT / document).read_text(encoding="utf-8").split())
        assert "the same score on one and a lower one on three" in words, document
    for document in ("README.md", "docs/STUDY.md"):
        words = " ".join((ROOT / document).read_text(encoding="utf-8").split())
        assert "The builder of the option chose the first three before the first run" in words
        assert "`digits` was added after their results were known" in words
