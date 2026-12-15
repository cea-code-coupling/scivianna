"""Sorting utilities for polygon lists in Data2D objects."""

import numbers
from typing import Any, Optional, Sequence

import numpy as np

from scivianna.data.data2d import Data2D, DataType
from scivianna.logging_config import get_logger

logger = get_logger(__name__)


def _is_missing(value: Any) -> bool:
    """Tells whether a cell value is a missing value (None or NaN)."""
    if value is None:
        return True
    return isinstance(value, (float, np.floating)) and bool(np.isnan(value))


def compute_sort_indexes(values: Sequence[Any]) -> np.ndarray:
    """Returns the indexes sorting a list of cell values.

    The sort is stable, and missing values (None or NaN) are placed last.
    Numbers are sorted numerically and strings alphabetically; if both are
    present, numbers come before strings. Non-scalar values (such as the
    components of a vector field) cannot be ordered: the original order is
    then kept.

    Parameters
    ----------
    values : Sequence[Any]
        Cell values to sort

    Returns
    -------
    np.ndarray
        Integer indexes sorting the values
    """
    if isinstance(values, np.ndarray):
        if values.ndim == 1 and values.dtype.kind in "biuf":
            # NaN are placed last by numpy
            return np.argsort(values.astype(float), kind="stable")
        if values.ndim == 1 and values.dtype.kind == "U":
            return np.argsort(values, kind="stable")
        if values.ndim != 1:
            logger.warning(
                "Cell values of shape %s are not scalar, polygons are not sorted.", values.shape
            )
            return np.arange(len(values))

    values = list(values)

    if any(np.ndim(v) != 0 for v in values):
        logger.warning("Cell values are not scalar, polygons are not sorted.")
        return np.arange(len(values))

    missing = [i for i, v in enumerate(values) if _is_missing(v)]
    present = [i for i, v in enumerate(values) if not _is_missing(v)]
    present_array = np.array(present, dtype=int)

    is_string = [isinstance(values[i], str) for i in present]

    if all(is_string):
        keys = np.array([str(values[i]) for i in present], dtype=str)
        order = present_array[np.argsort(keys, kind="stable")]
    elif not any(is_string) and all(isinstance(values[i], numbers.Number) for i in present):
        keys = np.array([values[i] for i in present], dtype=float)
        order = present_array[np.argsort(keys, kind="stable")]
    else:
        # Mixed types: numbers first (numerical order), then anything else (alphabetical order)
        def key(i: int):
            value = values[i]
            if isinstance(value, numbers.Number):
                return (0, float(value), "")
            return (1, 0.0, str(value))

        order = np.array(sorted(present, key=key), dtype=int)

    return np.concatenate([order, np.array(missing, dtype=int)]).astype(int)


class PolygonSorter:
    """Object used to sort a list of polygons per field value.

    Sorting the polygons by their value prevents edges of different colors from
    overlapping in the plot. The sort order is saved so that subsequent calls
    reapply it without recomputing it."""

    def __init__(self):
        """Initialize an empty sorter (no sort order computed yet)."""
        self.sort_indexes: Optional[np.ndarray] = None
        """Indexes sorting the cells of the data the sort order was computed on"""
        self._source_cell_ids: Optional[np.ndarray] = None
        """Cell ids of the data the sort order was computed on, before sorting"""
        self._sorted_cell_ids: Optional[np.ndarray] = None
        """Cell ids of the data the sort order was computed on, after sorting"""

    def sort_from_value(self, data: Data2D):
        """Sorts a set of polygons per field

        Parameters
        ----------
        data : Data2D
            Data2D object containing the geometry properties
        """
        assert len(data.cell_ids) == len(
            data.cell_colors
        ), "The Data2D object must have the same number of cell id and colors"
        assert len(data.cell_ids) == len(
            data.cell_edge_colors
        ), "The Data2D object must have the same number of cell id and edge colors"
        assert len(data.cell_values) == len(
            data.cell_colors
        ), "The Data2D object must have the same number of cell values and colors"
        if data.data_type == DataType.POLYGONS:
            assert len(data.cell_values) == len(
                data.polygons
            ), "The Data2D object must have the same number of cell values and polygons"

        # Sorting the polygons per color in order to prevent overlaping edges of different colors
        self.sort_indexes = compute_sort_indexes(data.cell_values)
        self._source_cell_ids = np.array(data.cell_ids)
        self._sorted_cell_ids = self._source_cell_ids[self.sort_indexes]

        self._apply(data, self.sort_indexes)

    def _realign_indexes(self, cell_ids: np.ndarray) -> Optional[np.ndarray]:
        """Returns the indexes ordering cell_ids like the saved sorted cell ids, if possible.

        Parameters
        ----------
        cell_ids : np.ndarray
            Cell ids of the data to sort

        Returns
        -------
        Optional[np.ndarray]
            Indexes to apply, None if the cells differ from the saved ones
        """
        if self.sort_indexes is None or len(cell_ids) != len(self.sort_indexes):
            return None

        if np.array_equal(cell_ids, self._source_cell_ids):
            return self.sort_indexes

        # Same cells in another order: order them by cell id
        position = {cell_id: i for i, cell_id in enumerate(cell_ids.tolist())}
        if len(position) != len(cell_ids):
            # Duplicated cell ids, the cells can't be matched by id
            return None
        try:
            return np.array([position[c] for c in self._sorted_cell_ids.tolist()], dtype=int)
        except KeyError:
            return None

    def sort_list(self, data: Data2D) -> bool:
        """Sorts the value and color lists of a Data2D object with the saved sort order.

        The cells are put in the order of the data the sort order was computed on,
        matching them by cell id. If no sort order was saved yet, or if the cells
        differ from the ones it was computed on, a new sort order is computed from
        the cell values.

        Parameters
        ----------
        data : Data2D
            Data2D object whose lists are sorted in place

        Returns
        -------
        bool
            True if a new sort order was computed: the cells order differs from
            the previous call.
        """
        indexes = self._realign_indexes(np.array(data.cell_ids))

        if indexes is None:
            self.sort_from_value(data)
            return True

        self._apply(data, indexes)
        return False

    @staticmethod
    def _apply(data: Data2D, indexes: np.ndarray):
        """Reorders the lists of a Data2D object in place.

        Parameters
        ----------
        data : Data2D
            Data2D object whose lists are sorted in place
        indexes : np.ndarray
            New cells order
        """
        assert len(data.cell_values) == len(
            indexes
        ), f"Given cell values list has a different length from the sorted indexes, respectively found {len(data.cell_values)} and {len(indexes)}."
        assert len(data.cell_colors) == len(
            indexes
        ), f"Given cell colors list has a different length from the sorted indexes, respectively found {len(data.cell_colors)} and {len(indexes)}."
        assert len(data.cell_edge_colors) == len(
            indexes
        ), f"Given cell edge colors list has a different length from the sorted indexes, respectively found {len(data.cell_edge_colors)} and {len(indexes)}."

        data.cell_ids = np.array(data.cell_ids)[indexes]
        data.cell_colors = np.array(data.cell_colors)[indexes]
        try:
            values = np.array(data.cell_values)
        except ValueError:
            # Ragged non-scalar values
            values = None
        if values is None or values.ndim != 1:
            # Non-scalar values (vector field): one object per cell
            values = np.empty(len(data.cell_values), dtype=object)
            values[:] = list(data.cell_values)
        data.cell_values = values[indexes]
        data.cell_edge_colors = np.array(data.cell_edge_colors)[indexes]

        if data.data_type == DataType.POLYGONS:
            data.polygons = [data.polygons[i] for i in indexes]

    def reset_indexes(self, *args, **kwargs):
        """Clears the saved sort indexes."""
        self.sort_indexes = None
        self._source_cell_ids = None
        self._sorted_cell_ids = None
