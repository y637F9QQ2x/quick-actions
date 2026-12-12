"""The exception hierarchy of the core."""

from __future__ import annotations

import pytest

from quick_actions.core import errors
from quick_actions.core.errors import EncodingError, ParseError, QuickActionsError, UnsupportedArchitectureError


def test_every_error_derives_from_the_base_class():
    for cls in (ParseError, EncodingError, UnsupportedArchitectureError):
        assert issubclass(cls, QuickActionsError)
    assert issubclass(QuickActionsError, Exception) and not issubclass(QuickActionsError, ValueError)


def test_the_concrete_errors_are_value_errors():
    assert issubclass(ParseError, ValueError)
    assert issubclass(EncodingError, ValueError)
    assert issubclass(UnsupportedArchitectureError, EncodingError)
    assert not issubclass(ParseError, EncodingError) and not issubclass(EncodingError, ParseError)


@pytest.mark.parametrize("cls", [ParseError, EncodingError, UnsupportedArchitectureError])
def test_errors_carry_their_message(cls):
    with pytest.raises(ValueError, match="bad input"):
        raise cls("bad input")


def test_the_module_exports_every_error():
    assert set(errors.__all__) == {"EncodingError", "ParseError", "QuickActionsError", "UnsupportedArchitectureError"}
    for name in errors.__all__:
        assert issubclass(getattr(errors, name), Exception)
