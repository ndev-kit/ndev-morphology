import numpy as np
import pytest

from ndev_morphology import (
    connect_breaks_between_labels,
    convert_float_to_int,
    exclude_labels_on_edges,
    filter_labels_by_size,
    label_voronoi_based_on_intensity,
)


def line(*values):
    """Turn a row of values into a thick 2D label image."""
    return np.tile(np.array(values, dtype=np.uint16), (3, 1))


def test_connect_joins_close_labels_and_leaves_the_gap_empty():
    labels = line(5, 5, 0, 0, 3, 3, 0, 0, 0, 0, 0, 0, 8)

    connected = connect_breaks_between_labels(labels, 2)

    np.testing.assert_array_equal(
        connected, line(3, 3, 0, 0, 3, 3, 0, 0, 0, 0, 0, 0, 8)
    )
    assert connected.dtype == labels.dtype


def test_connect_joins_a_chain_of_labels():
    labels = line(1, 0, 0, 2, 0, 0, 3, 0, 0, 4)

    connected = connect_breaks_between_labels(labels, 2)

    assert set(np.unique(connected)) == {0, 1}


def test_connect_keeps_a_label_in_pieces_whole():
    labels = line(1, 1, 0, 0, 0, 0, 0, 0, 1, 1)

    np.testing.assert_array_equal(
        connect_breaks_between_labels(labels, 2), labels
    )


def test_connect_with_no_distance_changes_nothing():
    labels = line(1, 1, 2, 2)

    np.testing.assert_array_equal(
        connect_breaks_between_labels(labels, 0), labels
    )
    assert set(np.unique(connect_breaks_between_labels(labels, 1))) == {1}


def test_connect_3d():
    labels = np.zeros((8, 5, 5), dtype=np.uint8)
    labels[1, 2, 2] = 1
    labels[4, 2, 2] = 2

    assert connect_breaks_between_labels(labels, 1)[4, 2, 2] == 2
    assert connect_breaks_between_labels(labels, 2)[4, 2, 2] == 1


def test_filter_by_size():
    labels = line(1, 0, 2, 2, 0, 3, 3, 3)  # 3, 6 and 9 pixels

    def kept(*args):
        return set(np.unique(filter_labels_by_size(labels, *args))) - {0}

    assert kept(6) == {2, 3}
    assert kept(0, 6) == {1, 2}
    assert kept(4, 8) == {2}
    assert kept(0) == {1, 2, 3}


def test_exclude_on_edges_removes_the_whole_label():
    labels = np.zeros((9, 9), dtype=np.uint16)
    labels[0:3, 2] = 1
    labels[5, 5] = 1  # a second piece, away from the edge
    labels[4:6, 7] = 2

    assert set(np.unique(exclude_labels_on_edges(labels))) == {0, 2}


def test_voronoi_makes_a_region_for_each_peak_inside_the_labels():
    labels = np.zeros((11, 31), dtype=np.uint16)
    labels[3:8, 2:22] = 1
    labels[3:8, 25:30] = 2  # no peak in here
    image = np.zeros(labels.shape)
    image[5, 5] = image[5, 18] = 100
    image[0, 12] = 100  # a peak outside the labels

    regions = label_voronoi_based_on_intensity(labels, image)

    assert set(np.unique(regions)) == {0, 1, 2}
    np.testing.assert_array_equal(regions > 0, labels == 1)
    assert regions[5, 5] == regions[3, 2] == regions[7, 11]
    assert regions[5, 18] == regions[3, 21] == regions[7, 12]
    assert regions[5, 5] != regions[5, 18]


def test_voronoi_needs_matching_shapes():
    with pytest.raises(ValueError, match='need the same shape'):
        label_voronoi_based_on_intensity(np.ones((3, 3), int), np.ones((4, 4)))


def test_convert_float_to_int():
    converted = convert_float_to_int(np.array([[0.0, 70_000.0]]))

    assert converted.dtype == np.uint32
    assert converted.tolist() == [[0, 70_000]]
