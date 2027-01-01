"""Single MED file example served as a panel."""

from scivianna.display import serve
from scivianna.layout.split import SplitLayout
from scivianna.panel.visualisation_panel import VisualizationPanel
from scivianna_example.med.layout import get_med_panel


def get_panel(*args, return_slaves=False, **kwargs) -> VisualizationPanel:
    """Build a single MED panel."""
    med_1 = get_med_panel(geo=None, title="MEDCoupling visualizer XY")

    if return_slaves:
        return SplitLayout(med_1), [med_1.get_slave()]
    else:
        return SplitLayout(med_1)


if __name__ == "__main__":
    serve(get_panel)
