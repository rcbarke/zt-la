# `dataset/manifests/`

Top-level pointer for Wheatley-CSI release archives.

The canonical, versioned manifests live one level deeper at `dataset/wheatley_csi/manifests/<sweep>/`. This directory exists so that a `pip install` of the dataset wheel surfaces a stable, well-known location for release archives independent of the sweep tree.

For the v1 release narrative, cardinality, and acceptance gates, see `../README.md`. For the per-sweep on-disk layout (smoke, dryrun_tier_a, dryrun_multiue, v1), see `../wheatley_csi/README.md` §2.
