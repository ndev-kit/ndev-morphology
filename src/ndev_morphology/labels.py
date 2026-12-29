"""Clean up and split label images, in 2D or 3D."""

from __future__ import annotations

from typing import TYPE_CHECKING, Annotated

import numpy as np
from scipy import ndimage
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from skimage import measure, morphology, segmentation

if TYPE_CHECKING:
    import napari.types

__all__ = [
    'connect_breaks_between_labels',
    'convert_float_to_int',
    'exclude_labels_on_edges',
    'filter_labels_by_size',
    'label_voronoi_based_on_intensity',
]


def connect_breaks_between_labels(
    labels: napari.types.LabelsData,
    connect_distance: Annotated[
        float, {'min': 0, 'max': 1000, 'step': 0.5}
    ] = 4.0,
) -> napari.types.LabelsData:
    """
    Give labels that are close together the same label.

    Use this to turn the pieces of a broken neurite into one object. Only the
    label values change, so the objects keep their shape and the gaps stay
    empty.

    Parameters
    ----------
    labels : np.ndarray
        Label image.
    connect_distance : float
        How far apart labels can be, in pixels. Each label grows by half of
        this distance, and labels that then touch are connected. Labels that
        already touch are always connected, unless this is 0.

    Returns
    -------
    np.ndarray
        Label image of the same type. Connected labels all get the lowest of
        their values, and the others keep theirs.

    """
    labels = np.asarray(labels)
    mask = labels != 0
    if connect_distance <= 0 or not mask.any():
        return labels.copy()

    grown = ndimage.distance_transform_edt(~mask) <= connect_distance / 2
    regions = measure.label(grown, connectivity=labels.ndim)

    # Link each label to the grown regions it is in. Labels linked through any
    # number of regions belong together, so a label in pieces stays whole.
    values, label_index = np.unique(labels[mask], return_inverse=True)
    region_index = len(values) + regions[mask] - 1
    size = len(values) + regions.max()
    # not coo_array, which gives wrong groups on scipy 1.11
    links = coo_matrix(
        (np.ones(len(label_index), dtype=bool), (label_index, region_index)),
        shape=(size, size),
    )
    _, group = connected_components(links, directed=False)

    # values are sorted, so the first one in a group is the lowest
    _, first, group_index = np.unique(
        group[: len(values)], return_index=True, return_inverse=True
    )
    connected = np.zeros_like(labels)
    connected[mask] = values[first][group_index][label_index]
    return connected


def filter_labels_by_size(
    labels: napari.types.LabelsData,
    min_size: Annotated[int, {'min': 0, 'max': 1_000_000_000}] = 50,
    max_size: Annotated[int, {'min': 0, 'max': 1_000_000_000}] = 0,
) -> napari.types.LabelsData:
    """
    Remove labels that are too small or too large.

    Parameters
    ----------
    labels : np.ndarray
        Label image.
    min_size : int
        The fewest pixels a label can have and stay.
    max_size : int
        The most pixels a label can have and stay. 0 means no limit.

    Returns
    -------
    np.ndarray
        Label image without the removed labels.

    """
    labels = np.asarray(labels)
    values, index, sizes = np.unique(
        labels, return_inverse=True, return_counts=True
    )
    remove = sizes < min_size
    if max_size > 0:
        remove |= sizes > max_size
    values[remove] = 0
    return values[index].reshape(labels.shape)


def exclude_labels_on_edges(
    labels: napari.types.LabelsData,
) -> napari.types.LabelsData:
    """
    Remove labels that touch the edge of the image.

    A label in pieces is removed completely if any piece touches the edge. In
    3D the first and last slices are edges too.

    Parameters
    ----------
    labels : np.ndarray
        Label image.

    Returns
    -------
    np.ndarray
        Label image without the removed labels.

    """
    labels = np.asarray(labels)
    edge = np.ones(labels.shape, dtype=bool)
    edge[(slice(1, -1),) * labels.ndim] = False
    on_edge = np.isin(labels, np.unique(labels[edge]))
    return np.where(on_edge, 0, labels).astype(labels.dtype)


def label_voronoi_based_on_intensity(
    labels: napari.types.LabelsData,
    image: napari.types.ImageData,
    sigma: Annotated[float, {'min': 0, 'max': 100, 'step': 0.5}] = 1.0,
) -> napari.types.LabelsData:
    """
    Split labels into one region around each intensity peak.

    Every labeled pixel goes to the closest peak, measured inside the labels.
    The original label values aren't used, so labels that touch are treated as
    one. A label without a peak inside it is removed.

    Parameters
    ----------
    labels : np.ndarray
        Label image.
    image : np.ndarray
        Intensity image of the same shape.
    sigma : float
        How much to blur the image in Y and X before looking for peaks, in
        pixels. More blur gives fewer regions.

    Returns
    -------
    np.ndarray
        New label image, with one label for each peak.

    """
    mask = np.asarray(labels) != 0
    image = np.asarray(image)
    if image.shape != mask.shape:
        raise ValueError(
            f'The labels {mask.shape} and image {image.shape} need the same '
            'shape.'
        )
    blurred = ndimage.gaussian_filter(
        image.astype(float), sigma=(0,) * (image.ndim - 2) + (sigma, sigma)
    )
    peaks = measure.label(morphology.local_maxima(blurred) & mask)
    # flooding a flat image grows every peak at the same speed
    return segmentation.watershed(
        np.zeros(mask.shape, dtype=np.uint8),
        markers=peaks,
        connectivity=mask.ndim,
        mask=mask,
    )


def convert_float_to_int(
    labels: napari.types.LabelsData,
) -> napari.types.LabelsData:
    """
    Convert labels stored as decimal numbers to whole numbers.

    Multiplying label images can turn them into decimal numbers, which other
    functions don't accept as labels.

    Parameters
    ----------
    labels : np.ndarray
        Label image.

    Returns
    -------
    np.ndarray
        Label image as uint32.

    """
    return np.asarray(labels).astype(np.uint32)
