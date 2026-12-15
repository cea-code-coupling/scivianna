"""Unit tests that the requesting panel type reaches ``get_labels`` through the slave."""

from typing import List, Optional

import pytest

from scivianna.constants import MESH
from scivianna.enums import PanelType
from scivianna.interface.generic_interface import GenericInterface
from scivianna.slave import ComputeSlave


class PanelTypeSwitchInterface(GenericInterface):
    """Interface returning different labels depending on the requesting panel."""

    def get_labels(self, panel_type: Optional[PanelType] = None) -> List[str]:
        """Returns the labels associated to the requesting panel type.

        Parameters
        ----------
        panel_type : Optional[PanelType]
            Kind of panel requesting the labels, None for an API call.

        Returns
        -------
        List[str]
            Fields names
        """
        if panel_type is None:
            return ["API"]
        return [panel_type.name]


class LegacyInterface(GenericInterface):
    """Interface whose get_labels does not accept the panel type."""

    def get_labels(self) -> List[str]:
        """Returns the labels.

        Returns
        -------
        List[str]
            Fields names
        """
        return [MESH]


@pytest.mark.default
def test_get_labels_panel_type_forwarded():
    """The panel type given to the slave is forwarded to the interface."""
    slave = ComputeSlave(PanelTypeSwitchInterface)
    try:
        assert slave.get_labels() == ["API"]
        for panel_type in PanelType:
            assert slave.get_labels(panel_type) == [panel_type.name]
    finally:
        slave.terminate()


@pytest.mark.default
def test_get_labels_legacy_interface():
    """An interface whose get_labels takes no panel type still works."""
    slave = ComputeSlave(LegacyInterface)
    try:
        assert slave.get_labels() == [MESH]
        assert slave.get_labels(PanelType.PLOT_2D) == [MESH]
    finally:
        slave.terminate()
