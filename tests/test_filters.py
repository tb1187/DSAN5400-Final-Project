from warthemes.filters import war_related, war_term_count


def test_war_passage_passes():
    """A passage with two or more war terms passes the filter."""
    assert war_related("Our troops fought bravely, and the enemy was driven back across the river.")


def test_domestic_passage_fails():
    """A passage with no war terms fails the filter."""
    assert not war_related("The tariff on imported wool shall be reduced, and the railroads regulated.")


def test_state_of_the_union_and_soviet_union_dont_count():
    """State of the union and soviet union dont count."""
    text = "In this State of the Union address I speak of the Union and the Soviet Union."
    assert war_term_count(text) == 0


def test_single_mention_is_not_enough():
    """Single mention is not enough."""
    assert not war_related("Veterans will receive improved housing loans under this bill.")


def test_conflict_names_count():
    """Conflict names (Vietnam, Viet-Nam) count as war terms."""
    assert war_related("Our policy in Vietnam is clear. The people of South Viet-Nam deserve peace.")
