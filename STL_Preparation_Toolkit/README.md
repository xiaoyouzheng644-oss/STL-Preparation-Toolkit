# STL Preparation Toolkit 1.3.0

Repair and validate STL components while preserving their shared coordinate system. The toolkit supports enclosed cavities, channel checks and optional Bambu Studio import validation. Each batch produces repaired STL files, geometry reports and a component manifest.

## Installation

Requirements:

- Python **3.12–3.14**, excluding 3.14.1 because of a dependency compatibility restriction.
- A C++ compiler: Xcode Command Line Tools on macOS, MSVC Build Tools on Windows, or a C++ toolchain on Linux.
- An internet connection to download the pinned Python dependencies.

The toolkit has been verified on macOS arm64 with Python 3.14.5. The Windows and Linux procedures below have not yet been verified on those platforms.

Extract the toolkit and run the installer from its directory.

**macOS or Linux**

```sh
python3 setup_pipeline.py
.venv/bin/python mesh_pipeline.py --doctor
```

**Windows PowerShell**

```powershell
py -3.14 setup_pipeline.py
.\.venv\Scripts\python.exe mesh_pipeline.py --doctor
```

The installer creates a local `.venv`, installs the dependencies, compiles the cavity-preserving backend and runs the regression tests and demonstration batch. `--doctor` reports the installed versions and backend availability.

To install from another working directory, invoke `setup_pipeline.py` by its full path. Use `--venv PATH` to choose an environment location, or `--skip-tests` to omit the installation tests. The destination must be empty or an existing virtual environment.

On another computer, extract the toolkit and run the installer again to build an environment for that system.

## Run the demonstration

```sh
.venv/bin/python examples/make_demo.py demo
.venv/bin/python mesh_pipeline.py --config demo/mesh_pipeline.yaml --dry-run
.venv/bin/python mesh_pipeline.py --config demo/mesh_pipeline.yaml
```

The demonstration repairs an open box, preserves a cavity inside a hollow box and checks paths through an annulus. Choose a new destination directory for each demonstration.

Run the regression suite and demonstration batch at any time with:

```sh
.venv/bin/python verify_install.py
```

For all commands below, Windows users should substitute `.\.venv\Scripts\python.exe` for `.venv/bin/python`.

## Prepare a batch

1. Export one STL per component, retaining a common coordinate system and scale for parts that must fit together.
2. Place the files in a `raw/` directory beside `mesh_pipeline.yaml`.
3. Edit the YAML to select the input files, cavity mode and tolerances appropriate to the model's units and scale.
4. Validate the configuration, then run the batch:

   ```sh
   .venv/bin/python mesh_pipeline.py --config mesh_pipeline.yaml --dry-run
   .venv/bin/python mesh_pipeline.py --config mesh_pipeline.yaml
   ```

5. Review `SUMMARY.md` and `report.json` in the new output directory. Import the accepted `_repaired.stl` files into your slicer and apply the same scale factor to components whose relative dimensions must be preserved.

Paths in the YAML resolve relative to that file. Use an explicit `name` when a source filename contains spaces or non-ASCII characters:

```yaml
inputs:
  - path: raw/first component.stl
    name: part_1
  - path: raw/second component.stl
    name: part_2
```

A custom name requires exactly one matching file. Otherwise, the source filename stem must contain only letters, numbers, dots, underscores or hyphens. Keep input files outside the output and cache directories. Each input and output name must be unique.

## Cavity modes

| Configuration | Behavior |
| --- | --- |
| `preserve_cavities: true` | Retain internal void boundaries and orient their walls inward. External pieces and nested solid islands require review. |
| `exterior_only: true` | Remove verified enclosed cavity walls and validate changes against the retained exterior. |
| Both `false` | Require one connected input boundary and one closed output boundary. |

Enable at most one cavity mode. Open through-channels form part of the exterior surface; use the channel checks below to protect selected paths through them.

Cavity preservation uses a source variant of PyMeshFix that retains smaller boundaries during cleanup. The standard backend handles ordinary and exterior-only repair, as well as independent intersection checks. Implementation details are documented in [CAVITY_PATCH.md](vendor/pymeshfix-cavity/CAVITY_PATCH.md).

## Units and repair tolerances

All distances use the input STL's coordinate units. `coordinate_units` labels the reports; scaling is performed separately in the slicer. The pipeline retains the input coordinate frame while rebuilding local triangulation defects where necessary.

| Setting | Purpose |
| --- | --- |
| `fill_holes_max_edges` | Maximum boundary edge count for the initial hole-filling pass. |
| `max_residual_boundary_diagonal` | Maximum spatial extent of a remaining boundary before further cleanup. |
| `clean_max_iterations`, `clean_inner_loops` | Cleanup iteration limits. |
| `contact_opening_radius` | Radius used to open a zero-thickness point contact between cavity boundaries. Set `0` to reject contacts requiring this correction. |
| `micro_fragment_max_volume` | Threshold for treating inconsistently wound four-face fragments as defects rather than protected cavities. Default `0`; measured in cubic input units. |
| `bounds_tolerance` | Maximum change to any bounding-box coordinate. |
| `max_nearest_vertex_distance` | Maximum nearest-vertex change in either comparison direction. |
| `max_sampled_surface_distance` | Maximum sampled point-to-surface change on rebuilt patches, checked in both directions. |

The supplied YAML sets the residual-boundary and distance limits to `0.25` input units and disables point-contact opening. The code defaults are `3.5` input units and a contact-opening radius of `0.005`. Set these values explicitly for the scale and detail required by your model.

Later cleanup can rebuild patches beyond the initial hole-filling pass, so acceptance also depends on the geometry-change checks. Cavity repairs can split a defective wall, connect voids or open them to the exterior. Review the cavity-correspondence and contact-resolution measurements in the report when those changes matter to the model.

## Protect channels

Define rays that start outside a component and pass through a channel. The source must have at least the requested number of unobstructed rays. Every ray that is open in the source must remain open after repair.

```yaml
inputs:
  - path: raw/component_with_channel.stl
    name: channel_component
    protected_channels:
      - name: central_axis
        origins: [[0, 0, -10], [0.5, 0, -10]]
        direction: [0, 0, 1]
        minimum_open_rays: 2
```

Replace these example coordinates with origins, directions and offsets appropriate to the component. The checks cover only the specified straight paths; inspect curved channels and other critical features separately.

## Validate imports with Bambu Studio

Configure `validation.bambu_cli` to select native import validation:

| Value | Behavior |
| --- | --- |
| `null` | Run the toolkit's mesh checks without a native import check. |
| `auto` | Locate a Bambu Studio executable; fail configuration if none is available. |
| An executable path | Use the specified installation. |

`BAMBU_STUDIO_CLI` supplies a discovery override. Set `bambu_timeout_seconds` to adjust the import timeout.

The check runs Bambu Studio's `--info` command with temporary settings and a temporary working directory. It verifies manifold status, boundary-part count, facet count and any reported open edges. The toolkit also checks open edges independently.

Bambu Studio may count enclosed cavity walls as separate boundary parts. Keep those walls within their component's STL. Complete orientation, support selection and slicing in Bambu Studio after reviewing the imported model.

## Cache repairs

Set `cache_directory` in the YAML to reuse local repairs. Alternatively, pass `--cache-dir PATH`; this command-line path resolves relative to the working directory.

Cache entries are tied to the source geometry, repair settings, software versions and backend. Invalid or incomplete entries are recomputed. Exported geometry, cavities, channels and enabled Bambu import checks are validated on every run, including cache hits. The cache can be removed whenever those stored repairs are no longer needed.

## Read the results

Each batch creates a new UTC-timestamped directory containing:

- The requested configuration.
- Accepted `_repaired.stl` files.
- `SUMMARY.md` and per-component JSON reports.
- `report.json`, with batch status, checksums, software versions and geometry measurements.
- `parts_manifest.json`, with component labels and optional filament assignments.
- A `diagnostics/` directory for intermediate candidates.

Use the accepted files from a completed successful batch. Diagnostic candidates may have failed validation. A forcibly terminated run can remain marked `running`; check the final batch status before using its results.

| Exit code | Meaning |
| --- | --- |
| `0` | All jobs passed, or the requested dry-run or environment check passed. |
| `1` | Mesh validation or an output operation failed. |
| `2` | Configuration or backend preflight failed. |
| `130` | Processing was interrupted. |

## Validation scope

The pipeline reloads each exported binary STL and checks closed topology, manifold edges and vertices, consistent winding, positive material volume, duplicate and degenerate faces, detected self-intersections, bounding-box changes and sampled surface changes. Cavity mode also verifies the exported boundary count and orientation.

Surface-distance checks sample vertices, edge midpoints and centroids of changed triangles; they do not provide an exact Hausdorff bound. At the final print scale, inspect thin features, component fit, supports and sliced layers before printing.
