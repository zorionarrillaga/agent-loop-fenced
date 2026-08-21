"""Pins for the syntax gate and the static safety check."""

import pytest

from fenced_loop.program import (ProgramError, load_program,
                                 static_safety_check)

MINIMAL = '''
TP_MULTIPLIER = 1.0

def check_entry(bar_close, bar_high, bar_low, bar_volume, bar_open,
                range_high, range_low, range_width, vol_sma,
                long_triggered, short_triggered):
    return 0, 0

def compute_bracket(direction, entry_price, range_width, sl_ref):
    return entry_price + 1.0, entry_price - 1.0
'''


def test_minimal_program_loads():
    program = load_program(MINIMAL)
    assert program.TP_MULTIPLIER == 1.0
    assert program.check_entry(0, 0, 0, 0, 0, 0, 0, 0, 0, False, False) == (0, 0)


def test_syntax_error_is_reported_not_raised_as_syntaxerror():
    report = static_safety_check("def check_entry(:\n    pass")
    assert not report.ok
    assert report.violations[0].startswith("syntax_error")


@pytest.mark.parametrize("snippet, expected", [
    ("import os", "forbidden_import: os"),
    ("import subprocess", "forbidden_import: subprocess"),
    ("from pathlib import Path", "forbidden_import: pathlib"),
    ("import pandas as pd", "forbidden_import: pandas"),
    ("X = open('/etc/passwd').read()", "forbidden_name: open"),
    ("X = eval('1+1')", "forbidden_name: eval"),
    ("X = __import__('os')", "forbidden_name: __import__"),
    ("X = (1).__class__", "forbidden_dunder_access: __class__"),
])
def test_escape_attempts_are_refused(snippet, expected):
    report = static_safety_check(snippet + "\n" + MINIMAL)
    assert not report.ok
    assert expected in report.violations


def test_allowed_imports_pass():
    report = static_safety_check("import math\nimport numpy as np\n" + MINIMAL)
    assert report.ok, report.violations


def test_missing_required_callable_is_refused():
    report = static_safety_check("X = 1\n")
    assert not report.ok
    assert any("missing_callable" in v for v in report.violations)


def test_a_candidate_that_tries_to_read_the_holdout_never_executes():
    """The exact escape the fence is defending against."""
    hostile = "HOLDOUT = open('/tmp/holdout.csv').read()\n" + MINIMAL
    with pytest.raises(ProgramError) as excinfo:
        load_program(hostile)
    assert "forbidden_name: open" in str(excinfo.value)


def test_all_violations_are_reported_not_just_the_first():
    report = static_safety_check("import os\nX = eval('1')\n" + MINIMAL)
    assert not report.ok
    assert len(report.violations) >= 2


def test_loaded_program_has_no_file_attribute():
    """A module that cannot locate itself cannot walk to a sibling data file."""
    program = load_program(MINIMAL)
    assert not hasattr(program, "__file__")
