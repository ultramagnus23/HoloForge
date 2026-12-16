import os
import sys

import yaml

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts"))
import set_field as sf  # noqa: E402


def test_replaces_wrapped_value_and_keeps_the_rest():
    text = ("# comment\nreadout: real_time\nintensity_definition: 'TODO: total or per_arm. long\n"
            "  continuation'\nx_units: s\n")
    new = sf.set_key(text, "intensity_definition", "total")
    d = yaml.safe_load(new)
    assert d == dict(readout="real_time", intensity_definition="total", x_units="s")
    assert new.startswith("# comment\n")


def test_missing_key_is_reported():
    assert sf.set_key("a: 1\n", "b", "2") is None
