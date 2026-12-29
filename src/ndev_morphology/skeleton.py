"""Skeletonize labels while keeping their values, in 2D or 3D."""

from __future__ import annotations

from typing import TYPE_CHECKING, Annotated

import numpy as np
from scipy import ndimage
from skimage import measure, morphology

if TYPE_CHECKING:
    import napari.types

__all__ = [
    'fill_skeleton_gaps',
    'separate_touching_skeleton_labels',
    'skeletonize_labels',
]


def skeletonize_labels(
    labels: napari.types.LabelsData,
) -> napari.types.LabelsData:
    """
    Thin each label to its skeleton.

    Labels are thinned one at a time, so labels that touch each get their own
    skeleton.

    Parameters
    ----------
    labels : np.ndarray
        Label image.

    Returns
    -------
    np.ndarray
        Label image of the skeletons, with the values of the labels.

    """
    labels = np.asarray(labels)
    skeletons = np.zeros_like(labels)
    for region in measure.regionprops(labels):
        skeleton = morphology.skeletonize(region.image) > 0
        skeletons[region.slice][skeleton] = region.label
    return skeletons


def separate_touching_skeleton_labels(
    skeletons: napari.types.LabelsData,
) -> napari.types.LabelsData:
    """
    Remove the pixels where skeletons of different labels touch.

    Tools that ignore label values see touching skeletons as one. This leaves
    a gap between them. Touching at a corner counts too.

    Parameters
    ----------
    skeletons : np.ndarray
        Label image of skeletons, such as from `skeletonize_labels`.

    Returns
    -------
    np.ndarray
        Label image without the touching pixels.

    """
    skeletons = np.asarray(skeletons)
    background = skeletons == 0
    # In a 3-pixel window, both the highest and the lowest label must be the
    # pixel's own. Background counts as the highest value for the lowest.
    highest = ndimage.maximum_filter(skeletons, size=3, mode='nearest')
    lowest = ndimage.minimum_filter(
        np.where(background, np.iinfo(skeletons.dtype).max, skeletons),
        size=3,
        mode='nearest',
    )
    touching = (highest != skeletons) | (lowest != skeletons)
    return np.where(touching, 0, skeletons).astype(skeletons.dtype)


def fill_skeleton_gaps(
    skeletons: napari.types.LabelsData,
    max_gap: Annotated[float, {'min': 0, 'max': 1000, 'step': 0.5}] = 4.0,
) -> napari.types.LabelsData:
    """
    Close small gaps within each skeleton.

    Only gaps between pixels with the same label are closed. Use
    `connect_breaks_between_labels` first for pieces with different labels.

    Each skeleton is thickened and thinned again, so it can shift by a pixel
    or so. Small loops narrower than the gap are filled in.

    Parameters
    ----------
    skeletons : np.ndarray
        Label image of skeletons, such as from `skeletonize_labels`.
    max_gap : float
        About how wide a gap can be, in pixels. Each skeleton grows by half of
        this distance, and pieces that then touch are joined.

    Returns
    -------
    np.ndarray
        Label image of the skeletons. Where two would overlap, the one that
        was there first stays.

    """
    skeletons = np.asarray(skeletons)
    if max_gap <= 0:
        return skeletons.copy()

    pad = int(np.ceil(max_gap / 2)) + 1
    filled = np.zeros_like(skeletons)
    for region in measure.regionprops(skeletons):
        # grow past the region's box, but not past the image
        window = tuple(
            slice(max(part.start - pad, 0), min(part.stop + pad, length))
            for part, length in zip(region.slice, skeletons.shape, strict=True)
        )
        own = skeletons[window] == region.label
        thick = ndimage.distance_transform_edt(~own) <= max_gap / 2
        thin = morphology.skeletonize(thick) > 0
        free = (skeletons[window] == 0) | own
        target = filled[window]
        target[thin & free & (target == 0)] = region.label
    return filled
