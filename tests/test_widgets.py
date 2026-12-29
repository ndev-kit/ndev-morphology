"""The widgets that napari builds from the functions."""

import napari
import numpy as np
import pytest
from npe2 import PluginManifest
from packaging.version import Version

import ndev_morphology

WIDGETS = PluginManifest.from_distribution(
    'ndev-morphology'
).contributions.widgets


def test_every_function_has_a_widget():
    commands = {widget.command.split('.')[1] for widget in WIDGETS}

    assert commands == set(ndev_morphology.__all__) - {'__version__'}


@pytest.mark.parametrize(
    'name', [widget.display_name for widget in WIDGETS], ids=str
)
def test_widget_adds_a_labels_layer(make_napari_viewer, name):
    viewer = make_napari_viewer()
    labels = np.zeros((30, 60), dtype=np.uint16)
    labels[5:12, 5:25] = 1
    labels[5:12, 28:50] = 2
    rng = np.random.default_rng(0)
    viewer.add_image(rng.random(labels.shape), scale=(0.5, 0.5))
    viewer.add_labels(labels, scale=(0.5, 0.5))

    _, widget = viewer.window.add_plugin_dock_widget('ndev-morphology', name)
    widget()

    result = viewer.layers[-1]
    assert len(viewer.layers) == 3
    assert type(result).__name__ == 'Labels'
    assert result.data.any()
    if Version(napari.__version__) >= Version('0.6.1'):
        np.testing.assert_allclose(result.scale, (0.5, 0.5))
