"""Unit tests that an argument that can't be pickled doesn't freeze the slave."""

import threading
from typing import Any, Dict, List, Optional

import pytest

from scivianna.enums import PanelType
from scivianna.interface.generic_interface import GenericInterface
from scivianna.slave import ComputeSlave


class LabelInterface(GenericInterface):
    """Minimal interface returning a constant field list."""

    def __init__(self):
        """Interface built to test the requests sending."""
        pass

    def get_labels(self, panel_type: Optional[PanelType] = None) -> List[str]:
        """Returns the fields names providable."""
        return ["field"]


def _call_with_timeout(function, timeout: float = 20.0) -> Dict[str, Any]:
    """Calls the function in a thread, fails if it doesn't return in the given time."""
    result = {}

    def target():
        try:
            result["value"] = function()
        except Exception as e:
            result["error"] = e

    thread = threading.Thread(target=target, daemon=True)
    thread.start()
    thread.join(timeout)
    assert not thread.is_alive(), "The slave is frozen"
    return result


@pytest.mark.default
@pytest.mark.parametrize("allow_errors", [True, False])
def test_unpicklable_argument(allow_errors):
    """The error is reported, and the slave is still usable afterwards."""
    slave = ComputeSlave(LabelInterface, allow_errors=allow_errors)
    try:
        result = _call_with_timeout(
            lambda: slave.call_custom_function("get_labels", {"panel_type": lambda: None})
        )
        if allow_errors:
            assert result == {"value": None}
        else:
            assert isinstance(result["error"], TypeError)

        assert _call_with_timeout(slave.get_labels) == {"value": ["field"]}
    finally:
        slave.terminate()
