"""Label operations for skeleton-like objects, in napari or Python."""

try:
    from ._version import version as __version__
except ImportError:
    __version__ = 'unknown'

from .labels import (
    connect_breaks_between_labels,
    convert_float_to_int,
    exclude_labels_on_edges,
    filter_labels_by_size,
    label_voronoi_based_on_intensity,
)
from .skeleton import (
    fill_skeleton_gaps,
    separate_touching_skeleton_labels,
    skeletonize_labels,
)

__all__ = [
    '__version__',
    'connect_breaks_between_labels',
    'convert_float_to_int',
    'exclude_labels_on_edges',
    'fill_skeleton_gaps',
    'filter_labels_by_size',
    'label_voronoi_based_on_intensity',
    'separate_touching_skeleton_labels',
    'skeletonize_labels',
]
