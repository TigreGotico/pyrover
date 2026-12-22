from __future__ import annotations

from pyrover import Hypothesis, ROVER


def test_fiscus_1997_section_2_1_gives_the_figure_5_network_slot_by_slot():
    """The three WTNs of Fiscus 1997, section 2.1, figures 2 to 5.

    `@` in the paper is the null arc, represented by an empty cell here.
    """
    sources = [
        Hypothesis.of("a b c d", source="WTN-1"),
        Hypothesis.of("b z d e", source="WTN-2"),
        Hypothesis.of("b c d e f", source="WTN-3"),
    ]

    network = ROVER().align(sources)

    assert network.order == (0, 1, 2)
    assert len(network.slots) == 6
    expected_cells = [
        (("a",), (), ()),
        (("b",), ("b",), ("b",)),
        (("c",), ("z",), ("c",)),
        (("d",), ("d",), ("d",)),
        ((), ("e",), ("e",)),
        ((), (), ("f",)),
    ]
    expected_weights = [
        {"a": 1.0, None: 2.0},
        {"b": 3.0},
        {"c": 2.0, "z": 1.0},
        {"d": 3.0},
        {None: 1.0, "e": 2.0},
        {None: 2.0, "f": 1.0},
    ]
    for slot, (cells, weights) in enumerate(zip(expected_cells, expected_weights)):
        assert tuple(network.values(slot, source) for source in network.order) == cells
        assert network.slots[slot].weights == weights
    assert network.pretty() == "a b c d * *\n* b z d e *\n* b c d e f"
