# ndev-morphology

[![License BSD-3](https://img.shields.io/pypi/l/ndev-morphology.svg?color=green)](https://github.com/ndev-kit/ndev-morphology/raw/main/LICENSE)
[![ci](https://github.com/ndev-kit/ndev-morphology/actions/workflows/ci.yml/badge.svg)](https://github.com/ndev-kit/ndev-morphology/actions/workflows/ci.yml)
[![codecov](https://codecov.io/gh/ndev-kit/ndev-morphology/branch/main/graph/badge.svg)](https://codecov.io/gh/ndev-kit/ndev-morphology)

Label operations for skeleton-like objects such as neurites, in [napari](https://napari.org) or Python. Part of the [ndev-kit](https://ndev-kit.github.io).

Nothing is released yet.

## In napari

Each function is a widget under `Plugins > ndev Morphology`. They all work in 2D and 3D, and the result is a new layer. It has the scale of the original layer on napari 0.6.1 or newer; on older versions, set it yourself.

| Widget | What it does |
|---|---|
| Connect breaks between labels | Gives labels that are close together the same label |
| Filter labels by size | Removes labels that are too small or too large |
| Exclude labels on edges | Removes labels that touch the edge of the image |
| Split labels by intensity peaks | Makes one region around each bright spot in the labels |
| Convert decimal labels to whole numbers | Fixes label images that turned into decimal numbers |
| Skeletonize labels | Thins each label to its skeleton |
| Separate touching skeletons | Removes the pixels where skeletons touch |
| Fill skeleton gaps | Closes small gaps within each skeleton |

## From Python

```python
from ndev_morphology import connect_breaks_between_labels, skeletonize_labels

neurites = connect_breaks_between_labels(labels, connect_distance=6)
skeletons = skeletonize_labels(neurites)
```

## Contributing

Run the tests with `uv run pytest`.

## License

BSD-3-Clause
