import pytest

from robotune.adapters import make_adapter
from robotune.space import ConfigSpace, Knob


def test_grid_size_and_keys(space):
    configs = space.configs()
    assert len(configs) == len(space) == 6 * 2 * 2 * 3 * 2 * 7
    keys = {space.key(c) for c in configs}
    assert len(keys) == len(configs)
    for c in configs[:50]:
        assert space.parse_key(space.key(c)) == c


def test_default_and_reference_are_valid(space):
    assert space.validate(space.default()) == space.default()
    assert space.validate(space.reference()) == space.reference()
    assert space.default()["precision"] == "mixed"  # what LeRobot loads out of the box
    assert space.reference()["precision"] == "fp32"


def test_validate_coerces_strings_and_rejects_unknown(space):
    cfg = {k: str(v) for k, v in space.default().items()}
    out = space.validate(cfg)
    assert out["image_size"] == 512 and isinstance(out["image_size"], int)
    with pytest.raises(ValueError):
        space.validate({**space.default(), "precision": "int8"})
    with pytest.raises(ValueError):
        space.validate({**space.default(), "bogus": 1})
    with pytest.raises(ValueError):
        space.validate({"precision": "fp32"})


def test_load_groups_share_everything_but_run_knobs(space):
    groups = space.group_by_load(space.configs())
    assert len(groups) == 6 * 2 * 2 * 3 * 2
    for members in groups.values():
        assert len(members) == 7
        assert len({space.load_key(m) for m in members}) == 1
        assert {m["num_steps"] for m in members} == {10, 8, 6, 5, 4, 3, 2}


def test_neighbours_differ_in_one_knob(space):
    base = space.default()
    for n in space.neighbours(base):
        assert sum(n[k] != base[k] for k in space.names) == 1


def test_knob_rejects_bad_default():
    with pytest.raises(ValueError):
        Knob("x", (1, 2), default=3, reference=1)
    with pytest.raises(ValueError):
        ConfigSpace([Knob("x", (1, 2), 1, 1), Knob("x", (1, 2), 1, 1)])


def test_toy_adapter_space_is_small():
    assert len(make_adapter("toy").space()) == 2 * 2 * 2 * 3
