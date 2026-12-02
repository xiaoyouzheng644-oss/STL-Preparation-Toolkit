# Cavity-preserving cleanup variant

This local package is based on the PyPI source distribution of PyMeshFix 0.18.1
(https://pypi.org/project/pymeshfix/0.18.1/). The upstream source and AGPL license
are retained here. Build from the repository root:

```sh
.venv/bin/python -m pip install --no-deps ./vendor/pymeshfix-cavity
```

The two automatic `removeSmallestComponents()` calls inside
`strongDegeneracyRemoval` and `strongIntersectionRemoval` are disabled.
Removing a defective patch can separate a cavity wall from the outer boundary;
keeping only the largest remaining component then fills that cavity silently.
The variant retains those components for the pipeline's containment,
orientation, cavity correspondence, intersection and geometry checks.

The public, explicitly requested `remove_smallest_components()` operation is
unchanged. No other repair algorithm is changed. The binding class is renamed
internally to `CavityTMesh` to coexist with the upstream binary in one process;
its Python name remains `PyTMesh`. Packaging uses `pymeshfix_cavity` and version
`0.18.1.post1`. The standard installed `pymeshfix` is left intact and continues
to serve the default/exterior-only pipeline and independent intersection checks.

`mesh_pipeline.py` selects this variant only for `preserve_cavities: true`.
The optional cache includes the toolkit version, repair options, source arrays,
Python/platform/dependency versions, pipeline code hash and backend binary hash.
A regression test demonstrates that upstream cleanup loses an intact inner
shell when repairing an exterior fold, while this variant retains both shells.
