from npe2 import PluginManifest

import ndev_morphology


def test_version():
    assert ndev_morphology.__version__ != 'unknown'


def test_manifest_is_valid():
    manifest = PluginManifest.from_distribution('ndev-morphology')

    assert manifest.name == 'ndev-morphology'
