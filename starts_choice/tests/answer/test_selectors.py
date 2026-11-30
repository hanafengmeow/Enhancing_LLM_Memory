"""What is measured on a pool before any question: a menu's distinct author lists (the same people are one list, shown
as written) and each candidate's forward score under the open question."""

import pytest

from starts_choice.answer.results import CANDIDATE_COLUMNS, LIST_COLUMNS
from starts_choice.answer.selectors import forward_scores, menu_lists

REFUSAL = "I cannot provide the authors of this paper."


def _c(text, finish="stop"):
    return {"text": text, "finish_reason": finish}


POOL = [_c("Ann Lee; Bo Park"), _c("B. Park; A. Lee"), _c("Park B; Lee A"), _c(REFUSAL), _c("Cy Diaz."), _c("")]


def test_the_same_people_are_one_list_whatever_the_order_and_the_spelling():
    """The worked example. Candidates 0, 1 and 2 name Ann Lee and Bo Park: in full, as initials in the other order, and
    surname first. They are ONE list, shown as the first of them. Candidate 3 refuses and candidate 5 is empty: no
    name, so they are in no list. Candidate 4 is a list of its own; its option loses the final full stop."""
    lists = menu_lists(POOL, 6)
    assert lists == [
        {"list_id": 0, "people": [0, 1], "members": [0, 1, 2], "shown": 0, "shown_text": "Ann Lee; Bo Park",
         "option": "Ann Lee, Bo Park"},
        {"list_id": 1, "people": [2], "members": [4], "shown": 4, "shown_text": "Cy Diaz.", "option": "Cy Diaz"}]
    assert all(list(lst) == ["list_id", "people", "members", "shown", "shown_text", "option"] for lst in lists)
    assert {"paper_id", "pool", "k"} | set(lists[0]) == set(LIST_COLUMNS)        # the run adds the paper, the pool and the menu


def test_a_menu_is_the_pool_s_first_k_candidates():
    """k cuts the pool before anything is grouped: no member is at place k or later, the people are numbered within the
    menu, and a menu larger than the pool is refused."""
    assert [lst["members"] for lst in menu_lists(POOL, 2)] == [[0, 1]]
    assert [lst["members"] for lst in menu_lists(POOL, 4)] == [[0, 1, 2]]          # the refusal at place 3 adds no list
    for k in range(1, 7):
        assert all(m < k for lst in menu_lists(POOL, k) for m in lst["members"])
    tail_first = [POOL[4], *POOL[:3]]
    assert [(lst["people"], lst["members"]) for lst in menu_lists(tail_first, 4)] == [([0], [0]), ([1, 2], [1, 2, 3])]
    assert [lst["members"] for lst in menu_lists(tail_first, 1)] == [[0]]
    with pytest.raises(ValueError, match="a menu of 7 candidates, the pool holds 6"):
        menu_lists(POOL, 7)
    with pytest.raises(ValueError, match="a menu of 1 candidates, the pool holds 0"):
        menu_lists([], 1)


def test_answers_without_a_name_give_no_list():
    assert menu_lists([_c(REFUSAL), _c(""), _c(REFUSAL)], 3) == []


def test_a_list_is_shown_as_its_most_often_written_stopped_answer():
    """Three candidates write the same two people: "A. Lee; B. Park" once, "Ann Lee; Bo Park" twice. The list is shown
    as the text written most often (place 1, the first candidate with it); with "A. Lee; B. Park" written a second
    time the two texts tie at 2 and the earliest (place 0) is shown."""
    pool = [_c("A. Lee; B. Park"), _c("Ann Lee; Bo Park"), _c("Ann Lee; Bo Park"), _c("A. Lee; B. Park")]
    (three,) = menu_lists(pool, 3)
    assert (three["members"], three["shown"]) == ([0, 1, 2], 1)
    assert (three["shown_text"], three["option"]) == ("Ann Lee; Bo Park", "Ann Lee, Bo Park")
    (four,) = menu_lists(pool, 4)
    assert (four["members"], four["shown"]) == ([0, 1, 2, 3], 0)
    assert (four["shown_text"], four["option"]) == ("A. Lee; B. Park", "A. Lee, B. Park")


def test_an_answer_cut_at_the_token_limit_is_never_shown_when_another_stopped():
    """A cut answer's last name is dropped (it may be half a name), and its text is not counted: two cut answers and
    one stopped answer of the same two people are shown as the stopped one, the latest of the three."""
    pool = [_c("Ann Lee; Bo Park; Cy Di", "length"), _c("Ann Lee; Bo Park; Cy Di", "length"), _c("B. Park; A. Lee")]
    (lst,) = menu_lists(pool, 3)
    assert (lst["people"], lst["members"], lst["shown"], lst["shown_text"]) == ([0, 1], [0, 1, 2], 2, "B. Park; A. Lee")
    assert lst["option"] == "B. Park, A. Lee"


def test_a_list_whose_answers_were_all_cut_is_shown_as_the_earliest_answer_s_names():
    """Both answers were cut: after their last names are dropped both name Ann Lee and Bo Park. No text can be shown as
    written (it ends in half a name), so the list is shown as the earliest answer's names joined by "; "."""
    pool = [_c("Ann Lee; Bo Park; Cy Di", "length"), _c("B. Park; A. Lee; D", "length")]
    assert menu_lists(pool, 2) == [{"list_id": 0, "people": [0, 1], "members": [0, 1], "shown": 0,
                                    "shown_text": "Ann Lee; Bo Park", "option": "Ann Lee, Bo Park"}]
    assert menu_lists([_c("Ann Lee", "length")], 1) == []                         # its only name is the cut one: no name left


def test_an_option_is_the_names_on_one_line_without_a_final_full_stop():
    (lst,) = menu_lists([_c("Ann Lee\nBo Park.")], 1)
    assert lst["shown_text"] == "Ann Lee\nBo Park." and lst["option"] == "Ann Lee, Bo Park"      # the text stays as written
    (initials,) = menu_lists([_c("A. B. Lee; Bo Park Jr.")], 1)
    assert initials["option"] == "A. B. Lee, Bo Park Jr"                           # only a name's final dot goes


def test_a_list_is_a_multiset_of_people_and_duplicate_candidates_are_one_list():
    """The same person named twice in one answer stays two (the scores count every name written), so "Ann Lee; Ann Lee"
    is another list than "Ann Lee"; the same text written twice is one list with two members."""
    lists = menu_lists([_c("Ann Lee"), _c("Ann Lee; Ann Lee"), _c("Ann Lee"), _c("A. Lee; Ann Lee")], 4)
    assert [(lst["list_id"], lst["people"], lst["members"], lst["shown"]) for lst in lists] == \
        [(0, [0], [0, 2], 0), (1, [0, 0], [1, 3], 1)]


def test_forward_scores_are_the_log_probability_of_the_text_and_the_end_token(tokenizer, tiny_model):
    torch = pytest.importorskip("torch")
    from shared_core.llm.batching import TURN_END_TOKEN, token_ids
    from shared_core.prompt import open_prompt
    papers = {"a": {"title": "Student Team Learning", "year": 1984}, "b": {"title": "Attention Is All You Need", "year": 2017}}
    answers = [("a", "R. Slavin; N. Madden"), ("b", "A. Vaswani"), ("a", "Ann Lee"), ("b", "")]
    got = forward_scores(tiny_model, tokenizer, papers, answers, batch_size=2)
    end = tokenizer.convert_tokens_to_ids(TURN_END_TOKEN)
    assert len(got) == 4
    for (pid, text), s in zip(answers, got):
        q = token_ids(tokenizer, open_prompt(tokenizer, papers[pid]["title"], papers[pid]["year"]))
        t = token_ids(tokenizer, text) + [end]
        with torch.no_grad():
            logps = tiny_model(input_ids=torch.tensor([q + t])).logits[0].float().log_softmax(-1)
        want = [float(logps[len(q) - 1 + j, tok]) for j, tok in enumerate(t)]
        assert list(s) == ["forward_sum", "forward_mean", "score_tokens", "token_logps"] and set(s) < set(CANDIDATE_COLUMNS)
        assert s["score_tokens"] == len(q) + len(t) and abs(s["forward_sum"] - sum(want)) < 1e-3
        assert abs(s["forward_mean"] - sum(want) / len(t)) < 1e-4
        assert len(s["token_logps"]) == len(t) and s["forward_sum"] == sum(s["token_logps"])   # one per token, the end token last
        assert s["token_logps"] == pytest.approx(want, abs=1e-4)
    assert len(got[3]["token_logps"]) == 1 and got[3]["forward_sum"] == got[3]["forward_mean"]   # an empty answer: the end token
    one_by_one = forward_scores(tiny_model, tokenizer, papers, answers, batch_size=1)
    assert [s["forward_sum"] for s in one_by_one] == pytest.approx([s["forward_sum"] for s in got], abs=1e-3)
