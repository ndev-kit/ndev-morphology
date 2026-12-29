import numpy as np
import pytest
from skimage.morphology import skeletonize

from ndev_morphology import (
    fill_skeleton_gaps,
    separate_touching_skeleton_labels,
    skeletonize_labels,
)


def test_skeletonize_keeps_values_and_type():
    labels = np.zeros((20, 40), dtype=np.uint16)
    labels[5:10, 3:17] = 7
    labels[12:18, 20:38] = 300

    skeletons = skeletonize_labels(labels)

    np.testing.assert_array_equal(skeletons, labels * skeletonize(labels > 0))
    assert skeletons.dtype == labels.dtype
    assert set(np.unique(skeletons)) == {0, 7, 300}


def test_skeletonize_gives_touching_labels_their_own_skeleton():
    labels = np.zeros((20, 30), dtype=np.uint16)
    labels[3:10, 3:27] = 1
    labels[10:17, 3:27] = 2

    skeletons = skeletonize_labels(labels)

    # a line through the middle of each, not one along the border
    assert skeletons[6, 15] == 1
    assert skeletons[13, 15] == 2
    assert not skeletons[9:11, 10:20].any()


def test_skeletonize_3d():
    labels = np.zeros((9, 9, 30), dtype=np.uint8)
    labels[2:7, 2:7, 3:27] = 4

    skeletons = skeletonize_labels(labels)

    assert 0 < (skeletons == 4).sum() < 40


@pytest.mark.parametrize('ndim', [2, 3])
def test_separate_touching_skeletons_at_corners(ndim):
    skeletons = np.zeros((9,) * ndim, dtype=np.uint16)
    for i in range(1, 8):
        skeletons[(i,) * ndim] = 1 if i < 4 else 2

    separated = separate_touching_skeleton_labels(skeletons)

    assert [separated[(i,) * ndim] for i in range(1, 8)] == [
        1, 1, 0, 0, 2, 2, 2,
    ]  # fmt: skip
    assert separated.dtype == skeletons.dtype


def test_separate_leaves_other_skeletons_alone():
    skeletons = np.zeros((9, 9), dtype=np.uint16)
    skeletons[0] = 1
    skeletons[4] = 2

    np.testing.assert_array_equal(
        separate_touching_skeleton_labels(skeletons), skeletons
    )


def test_fill_gaps_within_a_label_only():
    skeletons = np.zeros((9, 40), dtype=np.uint16)
    skeletons[4, 2:10] = 1
    skeletons[4, 13:20] = 1  # 3 empty pixels
    skeletons[4, 23:30] = 2  # 3 empty pixels, but another label

    filled = fill_skeleton_gaps(skeletons, 4)

    assert (filled[4, 5:17] == 1).all()
    assert filled[4, 21] == 0
    assert set(np.unique(filled)) == {0, 1, 2}
    np.testing.assert_array_equal(fill_skeleton_gaps(skeletons, 0), skeletons)
    assert filled.dtype == skeletons.dtype


def test_fill_leaves_wide_gaps():
    skeletons = np.zeros((9, 40), dtype=np.uint16)
    skeletons[4, 2:10] = 1
    skeletons[4, 20:30] = 1

    assert not fill_skeleton_gaps(skeletons, 4)[4, 13:17].any()


def test_empty_images():
    empty = np.zeros((5, 5), dtype=np.uint16)

    for function in (
        skeletonize_labels,
        separate_touching_skeleton_labels,
        fill_skeleton_gaps,
    ):
        assert not function(empty).any()
