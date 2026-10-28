"""Rule A: more answers first; equal answers: higher name frequency first; then the earliest."""

from gen_select.group.rankings.count_then_names import order_key

LISTS = [{"list_id": 0, "n_answers": 1, "name_frequency": 0.1, "first_sample": 0},
         {"list_id": 1, "n_answers": 1, "name_frequency": 0.3, "first_sample": 1},
         {"list_id": 2, "n_answers": 2, "name_frequency": 0.2, "first_sample": 2},
         {"list_id": 3, "n_answers": 1, "name_frequency": 0.3, "first_sample": 3}]


def test_the_order():
    assert [lst["list_id"] for lst in sorted(LISTS, key=order_key)] == [2, 1, 3, 0]
