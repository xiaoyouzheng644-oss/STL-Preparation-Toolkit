#!/usr/bin/env python3
"""Create only analytic test geometry: an open box, a hollow box and an annulus."""
import argparse
from pathlib import Path
import trimesh
import yaml


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    root = args.directory.expanduser().resolve()
    root.mkdir(parents=True, exist_ok=False)
    (root / "raw").mkdir()
    box = trimesh.creation.box(extents=[4, 4, 4])
    box.update_faces([False] + [True] * (len(box.faces) - 1))
    box.export(root / "raw/open_box.stl")
    outer = trimesh.creation.box(extents=[10, 10, 10])
    inner = trimesh.creation.box(extents=[2, 2, 2])
    inner.invert()
    trimesh.util.concatenate([outer, inner]).export(root / "raw/hollow_box.stl")
    trimesh.creation.annulus(r_min=2, r_max=4, height=3).export(root / "raw/annulus.stl")
    config = {"schema_version": 1, "coordinate_units": "synthetic units",
              "output_directory": "processed", "cache_directory": "cache",
              "inputs": [{"path": "raw/open_box.stl"}, {"path": "raw/hollow_box.stl"},
                         {"path": "raw/annulus.stl", "protected_channels": [
                             {"name": "central_axis", "origins": [[0, 0, -10], [.5, 0, -10]],
                              "direction": [0, 0, 1], "minimum_open_rays": 2}]}],
              "repair": {"preserve_cavities": True, "contact_opening_radius": 0},
              "validation": {"max_nearest_vertex_distance": 1.1,
                             "max_sampled_surface_distance": 1.1, "bambu_cli": None}}
    (root / "mesh_pipeline.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    print(root / "mesh_pipeline.yaml")


if __name__ == "__main__":
    main()
