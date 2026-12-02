# spatialbatch

[![Tests][badge-tests]][tests]
[![Documentation][badge-docs]][documentation]

[badge-tests]: https://img.shields.io/github/actions/workflow/status/rushin682/spatialbatch/test.yaml?branch=main
[badge-docs]: https://app.readthedocs.org/projects/spatialbatch/badge/

A minibatch loader for on-disk [SpatialData][spatialdata] stores: tiles of every image and labels element, centered on each cell,
together with the cell's expression and annotations, streamed in large preloaded chunks.

`spatialbatch` is built on, and has [annbatch][] as a dependency. It follows the same design: a `Sampler` emits requests for chunks of
consecutive cells, one request is read from disk at once (concurrently for every modality, through async `zarr` and
optionally [zarrs-python][]), shuffled in memory and split into batches. The `Loader` does its own batching and
shuffling, so iterate it directly rather than wrapping it in a torch `DataLoader`.
It reimplements `spatialstream.dataloaders.XeniumDataset`, which it reproduces exactly (see `tests/test_parity.py`).

```python
import spatialdata as sd
import zarr
from spatialbatch import Loader

zarr.config.set({"codec_pipeline.path": "zarrs.ZarrsCodecPipeline"})  # optional, see docs/zarr-configuration.md

loader = Loader(
    images=["morphology_focus"],
    labels=["cell_labels"],
    tile_dim_in_units=224,
    rasterize=True,
    rasterize_kwargs={"target_unit_to_pixels": 1.0},
    return_annotations=["cell_labels"],
    batch_size=32,
    shuffle=True,
    to="torch",
).add_sdata(sd.read_zarr("xenium.zarr"))

for batch in loader:
    batch["images"]["morphology_focus"]  # (32, 1, 224, 224)
    batch["labels"]["cell_labels"]  # (32, 224, 224)
    batch["X"]  # (32, n_genes) sparse CSR expression
```

> [!NOTE]
> Use `spatialbatch.Loader` itself as the training loop's data source; we discourage wrapping it in a
> `torch.utils.data.DataLoader`. The `Loader` already reads, shuffles and batches cells in large chunks, and a
> `DataLoader` on top would re-batch them (unless `batch_size=None`) and adds worker processes on top of the loader's own
> concurrent reads.
> Pass `to="torch"` to get torch tensors, and `transform=...` for per-batch augmentation such as cropping or resizing.

For the best throughput, write the stores once into a spatially sorted, sharded `SpatialDatasetCollection`, with
every element you may need. Each loader then streams any subset of them (the table, images, labels), and never reads
the others. Tiles are 1024 x 1024 pixels by default: crop them to your model's input in `transform`.

```python
from torchvision.transforms import v2

from spatialbatch import Loader, SpatialDatasetCollection

collection = SpatialDatasetCollection("collection.zarr")
collection.add_sdatas(["a.zarr", "b.zarr"], images=["morphology_focus"], labels=["cell_labels"])

crop = v2.CenterCrop(224)  # tiles are centered on their cell, so the cell stays at the center
tiles = Loader(
    table=False,
    images=["morphology_focus"],
    to="torch",
    transform=lambda b: {**b, "images": {k: crop(v) for k, v in b["images"].items()}},
    shuffle=True,
).use_collection(collection)  # image tiles only, (32, 1, 224, 224)
expression = Loader(images=(), batch_size=4096, chunk_size=512, preload_nchunks=32, shuffle=True).use_collection(
    collection
)  # the table only, like a single-cell loader
```

See the [tutorials][documentation] for the table, images and multi-modal workflows.

Images that are not in the pixel grid of the coordinate system, such as an H&E image registered to the slide with a
rotation or a scaling, are tiled with one spatialdata call per tile, which is much slower, and cannot be written to a
collection. Resample them once with `align_to_cs` to read them by slicing (about 50x faster on Xenium H&E):

```python
from spatialbatch import align_to_cs

sdata = align_to_cs("xenium.zarr", "he_image", like="morphology_focus")  # adds `he_image_aligned` to the store
# or: align_to_cs("xenium.zarr", "he_image", out_path="xenium_aligned.zarr")  # a copy, `he_image` replaced
loader = Loader(images=["morphology_focus", "he_image_aligned"], tile_dim_in_units=224).add_sdata(sdata)
```

## Getting started

Please refer to the [documentation][],
in particular, the [API documentation][].

## Installation

You need to have Python 3.12 or newer installed on your system.
If you don't have Python installed, we recommend installing [uv][].

We recommend managing dependencies in project-specific virtual environments to avoid dependency conflicts.
This is most convenient using package managers such as [uv][].
Choose from the options below to install spatialbatch:

1. Add the latest release of `spatialbatch` from [PyPI][] to your `uv` project:

    ```bash
    uv add spatialbatch
    ```

1. Install the latest release into a [standard virtual environment][venv]:

    ```bash
    (after activating your venv)
    pip install spatialbatch
    ```

    To get a pre-release (e.g. a release candidate) once a final release exists,
    use `pip install --pre spatialbatch` (or `uv add --prerelease allow spatialbatch`).

1. Install the latest development version:

    ```bash
    pip install git+https://github.com/rushin682/spatialbatch.git  # (or `uv add`)
    ```

## Release notes

See the [changelog][].

## Contact

For questions and help requests, you can reach out in the [scverse discourse][].
If you found a bug, please use the [issue tracker][].

## Citation

> t.b.a

[spatialdata]: https://spatialdata.scverse.org
[annbatch]: https://github.com/scverse/annbatch
[zarrs-python]: https://zarrs-python.readthedocs.io
[uv]: https://github.com/astral-sh/uv
[scverse discourse]: https://discourse.scverse.org/
[issue tracker]: https://github.com/rushin682/spatialbatch/issues
[tests]: https://github.com/rushin682/spatialbatch/actions/workflows/test.yaml
[documentation]: https://spatialbatch.readthedocs.io
[changelog]: https://spatialbatch.readthedocs.io/page/changelog.html
[api documentation]: https://spatialbatch.readthedocs.io/page/api.html
[pypi]: https://pypi.org/project/spatialbatch
[venv]: https://docs.python.org/3/tutorial/venv.html
