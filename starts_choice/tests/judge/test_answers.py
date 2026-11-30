"""answers.py: the prompt frames each candidate so that nothing inside it passes for the frame, and an answer is
accepted only when it codes every candidate once in order."""

import json

import pytest

from starts_choice.judge.answers import CODES, SCHEMA, parse_answer, prompt_text

from fakes import answer


def test_the_prompt_frames_each_candidate_as_a_json_line():
    """A candidate's own quotes, line breaks and numbers cannot be read as the frame: each is one JSON object a line."""
    text = prompt_text("{n} texts:\n{candidates}", ['Ann Lee; "Bo" Park', "line one\nline two", "3: Cy Diaz"])
    lines = text.splitlines()
    assert lines[0] == "3 texts:" and len(lines) == 4
    assert [json.loads(line) for line in lines[1:]] == [{"n": 0, "text": 'Ann Lee; "Bo" Park'},
                                                         {"n": 1, "text": "line one\nline two"}, {"n": 2, "text": "3: Cy Diaz"}]


def test_an_answer_is_accepted_only_when_it_codes_every_candidate_once_in_order():
    labels, names = parse_answer(answer(["names", "names_plus_text", "no_names", "broken"], {1: ["Ann Lee", "Bo Park"]}), 4)
    assert labels == ["names", "names_plus_text", "no_names", "broken"] and names == [None, ["Ann Lee", "Bo Park"], None, None]
    assert parse_answer('{"codes": " 0N   1B ", "names": []}', 2) == (["names", "broken"], [None, None])   # any white space between items
    kept = answer(["names"], {0: ["Ann Lee"]})                                    # names for another code are not kept
    assert parse_answer(kept, 1) == (["names"], [None])
    assert parse_answer(answer(["names"] * 12), 12) == (["names"] * 12, [None] * 12)          # two-digit numbers
    twice = json.dumps({"codes": "0N 1T", "names": [{"n": 1, "names": ["Ann Lee"]}, {"n": 1, "names": ["Bo Park"]}]})
    for bad, why in [("not json", "no JSON"), ('{"other": 1}', "no JSON"), ('{"codes": 3, "names": []}', "not a string"),
                     ('{"codes": "0N 1N", "names": {}}', "not a list"),
                     (answer(["names"]), "1 items, not the numbers 0 to 1"),                            # one item for two candidates
                     ('{"codes": "0N 0N", "names": []}', "not the numbers 0 to 1 in order"),            # 0 twice, 1 missing
                     ('{"codes": "1N 0N", "names": []}', "in order"),                                   # out of order
                     ('{"codes": "0N 1Q", "names": []}', "each with one of N/T/X/B"),
                     ('{"codes": "0N 1", "names": []}', "each with one of"), ('{"codes": "N N", "names": []}', "in order"),
                     (answer(["names", "names_plus_text"]), "coded T without its names"),
                     (answer(["names", "names_plus_text"], {1: [" "]}), "coded T without its names"),
                     (answer(["names", "names_plus_text"], {0: ["Ann Lee"]}), "candidate 1: coded T without its names"),
                     (twice, "a second one for the same candidate"),                                    # never the last one silently
                     (answer(["names", "names_plus_text"], {2: ["Ann Lee"]}), "a names entry for no candidate"),   # out of range
                     ('{"codes": "0N 1T", "names": [{"n": true, "names": ["A"]}]}', "a names entry for no candidate"),
                     ('{"codes": "0N 1T", "names": ["Ann Lee"]}', "a names entry for no candidate")]:
        with pytest.raises(ValueError, match=why):
            parse_answer(bad, 2)


def test_the_codes_and_the_schema_of_an_answer():
    assert CODES == {"N": "names", "T": "names_plus_text", "X": "no_names", "B": "broken"}
    assert SCHEMA["required"] == ["codes", "names"] and SCHEMA["additionalProperties"] is False
    assert SCHEMA["properties"]["names"]["items"]["required"] == ["n", "names"]
