from warthemes.filters import war_related, war_term_count


def test_war_passage_passes():
    assert war_related("Our troops fought bravely, and the enemy was driven back across the river.")


def test_domestic_passage_fails():
    assert not war_related("The tariff on imported wool shall be reduced, and the railroads regulated.")


def test_state_of_the_union_and_soviet_union_dont_count():
    text = "In this State of the Union address I speak of the Union and the Soviet Union."
    assert war_term_count(text) == 0


def test_single_mention_is_not_enough():
    assert not war_related("Veterans will receive improved housing loans under this bill.")


def test_conflict_names_count():
    assert war_related("Our policy in Vietnam is clear. The people of South Viet-Nam deserve peace.")
