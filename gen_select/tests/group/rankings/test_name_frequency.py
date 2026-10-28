"""Rule B: higher name frequency first, however many answers wrote the list; then the earliest."""

from gen_select.group.rankings.name_frequency import order_key

LISTS = [{"list_id": 0, "n_answers": 5, "name_frequency": 0.1, "first_sample": 0},
         {"list_id": 1, "n_answers": 1, "name_frequency": 0.3, "first_sample": 1},
         {"list_id": 2, "n_answers": 1, "name_frequency": 0.3, "first_sample": 2}]


def test_the_order():
    assert [lst["list_id"] for lst in sorted(LISTS, key=order_key)] == [1, 2, 0]
