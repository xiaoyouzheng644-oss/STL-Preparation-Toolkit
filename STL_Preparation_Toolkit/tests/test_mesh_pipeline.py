import contextlib
import hashlib
import io
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import trimesh
import yaml

import mesh_pipeline as pipeline


class MeshPipelineTests(unittest.TestCase):
    def test_cavity_backend_keeps_shells_split_during_intersection_cleanup(self):
        import pymeshfix
        import pymeshfix_cavity

        outer = trimesh.creation.icosphere(subdivisions=2, radius=10)
        outer.vertices[0] *= -1.5  # A local fold intersects the far exterior.
        inner = trimesh.creation.icosphere(subdivisions=1, radius=0.3)
        inner.apply_translation([3, 0, 0])
        source = trimesh.util.concatenate([outer, inner])
        for module, expected_shells in ((pymeshfix, 1), (pymeshfix_cavity, 2)):
            backend = module.PyTMesh()
            backend.set_quiet(True)
            backend.load_array(np.ascontiguousarray(source.vertices),
                               np.ascontiguousarray(source.faces, dtype=np.int32))
            backend.fix_connectivity()
            self.assertGreater(len(backend.select_intersecting_triangles()), 0)
            self.assertTrue(backend.clean(max_iters=5, inner_loops=3))
            vertices, faces = backend.return_arrays()
            result = trimesh.Trimesh(vertices, faces, process=False)
            self.assertEqual(len(result.split()), expected_shells)
            self.assertTrue(result.is_watertight)
            self.assertEqual(len(backend.select_intersecting_triangles()), 0)
            if module is pymeshfix_cavity:
                from scipy.spatial import cKDTree
                self.assertLess(cKDTree(vertices).query(inner.vertices)[0].max(), 1e-5)

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.inputs = self.root / "inputs"
        self.inputs.mkdir()

    def tearDown(self):
        self.temporary.cleanup()

    def write_mesh(self, name="box_raw.stl", missing_face=False, inverted=False, ascii_stl=False):
        mesh = trimesh.creation.box(extents=[2, 3, 4])
        mesh.apply_translation([13, -7, 11])
        if missing_face:
            mesh.update_faces(np.arange(len(mesh.faces)) != 0)
        if inverted:
            mesh.invert()
        target = self.inputs / name
        if ascii_stl:
            target.write_text(trimesh.exchange.stl.export_stl_ascii(mesh))
        else:
            mesh.export(target)
        return target

    def config(self, inputs=None, **overrides):
        config = {
            "schema_version": 1, "output_directory": "outputs",
            "inputs": ["inputs/*_raw.stl"] if inputs is None else inputs,
            "validation": {"bambu_cli": None},
        }
        config.update(overrides)
        path = self.root / "pipeline.yaml"
        path.write_text(yaml.safe_dump(config))
        return path

    def run_quietly(self, config):
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            return pipeline.run_batch(pipeline.load_config(config))

    def test_repairs_open_and_inverted_meshes_without_moving_or_overwriting_sources(self):
        sources = [self.write_mesh("open_raw.stl", missing_face=True), self.write_mesh("inverted_raw.stl", inverted=True)]
        hashes = {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}
        code, folder = self.run_quietly(self.config())
        self.assertEqual(code, 0)
        report = json.loads((folder / "report.json").read_text())
        self.assertEqual(report["summary"]["passed"], 2)
        for job in report["jobs"]:
            original = pipeline.load_stl(Path(job["source"]).read_bytes())
            repaired = pipeline.load_stl(Path(job["output"]).read_bytes())
            np.testing.assert_array_equal(original.bounds, repaired.bounds)
            self.assertTrue(repaired.is_watertight)
            self.assertTrue(repaired.is_winding_consistent)
            self.assertGreater(repaired.volume, 0)
            self.assertEqual(job["after"]["nonmanifold_vertices"], 0)
        for path, digest in hashes.items():
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), digest)

    def test_bad_input_does_not_stop_other_jobs_or_publish_failed_mesh(self):
        self.write_mesh()
        (self.inputs / "bad_raw.stl").write_bytes(b"This is not an STL")
        code, folder = self.run_quietly(self.config())
        self.assertEqual(code, 1)
        report = json.loads((folder / "report.json").read_text())
        self.assertEqual(report["summary"]["passed"], 1)
        self.assertEqual(report["summary"]["failed"], 1)
        self.assertFalse((folder / "bad_repaired.stl").exists())
        self.assertTrue((folder / "box_repaired.stl").exists())
        self.assertFalse(json.loads((folder / "parts_manifest.json").read_text())["complete_batch"])

    def test_surface_change_limit_can_reject_an_otherwise_repaired_mesh(self):
        self.write_mesh(missing_face=True)
        config = self.config(validation={"bambu_cli": None, "max_sampled_surface_distance": 0})
        code, folder = self.run_quietly(config)
        self.assertEqual(code, 1)
        result = json.loads((folder / "report.json").read_text())["jobs"][0]
        self.assertEqual(result["stage"], "compare_surface_changes")
        self.assertTrue(result["after"]["watertight"])
        self.assertFalse(list(folder.glob("*.stl")))

    def test_exterior_only_removes_enclosed_shells_without_relaxing_shape_limits(self):
        outer = trimesh.creation.box(extents=[20, 20, 20])
        inner = trimesh.creation.icosphere(subdivisions=2, radius=1)
        inner.invert()
        source = self.inputs / "cavity_raw.stl"
        trimesh.util.concatenate([outer, inner]).export(source)
        digest = hashlib.sha256(source.read_bytes()).hexdigest()
        code, folder = self.run_quietly(self.config(
            repair={"exterior_only": True},
            validation={"bambu_cli": None, "max_nearest_vertex_distance": 0,
                        "max_sampled_surface_distance": 0},
        ))
        self.assertEqual(code, 0)
        result = json.loads((folder / "report.json").read_text())["jobs"][0]
        # The cavity has many more triangles than the exterior. Selecting the
        # largest component by triangle count would discard the wrong surface.
        self.assertEqual(result["after"]["faces"], len(outer.faces))
        self.assertAlmostEqual(result["after"]["signed_volume"], outer.volume)
        np.testing.assert_array_equal(result["after"]["bounds"], outer.bounds)
        self.assertEqual(result["geometry_reference"], "retained_original_exterior")
        self.assertEqual(result["cavity_removal"]["removed_shells"], 1)
        self.assertEqual(result["cavity_removal"]["removed_faces"], len(inner.faces))
        self.assertTrue(result["cavity_removal"]["verified"])
        self.assertEqual(hashlib.sha256(source.read_bytes()).hexdigest(), digest)

    def test_exterior_only_rejects_external_pieces_and_open_or_touching_inner_shells(self):
        outer = trimesh.creation.box(extents=[20, 20, 20])
        external = trimesh.creation.box(extents=[2, 2, 2])
        external.apply_translation([15, 0, 0])
        touching = trimesh.creation.box(extents=[2, 2, 2])
        touching.apply_translation([9, 0, 0])
        open_inner = trimesh.creation.box(extents=[2, 2, 2])
        open_inner.update_faces(np.arange(len(open_inner.faces)) != 0)
        for name, extra in (("external", external), ("touching", touching), ("open", open_inner)):
            trimesh.util.concatenate([outer, extra]).export(self.inputs / f"{name}_raw.stl")
        code, folder = self.run_quietly(self.config(repair={"exterior_only": True}))
        self.assertEqual(code, 1)
        report = json.loads((folder / "report.json").read_text())
        self.assertEqual(report["summary"]["failed"], 3)
        self.assertTrue(all(job["stage"] == "identify_exterior" for job in report["jobs"]))
        self.assertFalse(list(folder.glob("*.stl")))

    def test_exterior_only_checks_real_enclosure_not_just_bounding_boxes(self):
        ring = trimesh.creation.annulus(r_min=3, r_max=5, height=4)
        separate = trimesh.creation.box(extents=[1, 1, 1])
        # A separate piece in the ring's open central tunnel lies within its
        # bounding box, but is not an enclosed cavity wall.
        trimesh.util.concatenate([ring, separate]).export(self.inputs / "ring_raw.stl")
        code, folder = self.run_quietly(self.config(repair={"exterior_only": True}))
        self.assertEqual(code, 1)
        result = json.loads((folder / "report.json").read_text())["jobs"][0]
        self.assertIn("not enclosed", result["error"])
        self.assertFalse(list(folder.glob("*.stl")))

    def test_exterior_only_rejects_intersecting_cavity_walls(self):
        outer = trimesh.creation.box(extents=[20, 20, 20])
        first = trimesh.creation.box(extents=[4, 4, 4])
        second = first.copy()
        second.apply_translation([1, 0.3, 0.5])
        trimesh.util.concatenate([outer, first, second]).export(self.inputs / "crossing_raw.stl")
        code, folder = self.run_quietly(self.config(repair={"exterior_only": True}))
        self.assertEqual(code, 1)
        result = json.loads((folder / "report.json").read_text())["jobs"][0]
        self.assertEqual(result["stage"], "verify_enclosed_cavities")
        self.assertGreater(result["cavity_removal"]["combined_intersecting_triangles_detected"], 0)
        self.assertFalse(list(folder.glob("*.stl")))

    def test_exterior_only_still_rejects_excessive_outer_surface_changes(self):
        self.write_mesh(missing_face=True)
        code, folder = self.run_quietly(self.config(
            repair={"exterior_only": True},
            validation={"max_sampled_surface_distance": 0},
        ))
        self.assertEqual(code, 1)
        result = json.loads((folder / "report.json").read_text())["jobs"][0]
        self.assertEqual(result["stage"], "compare_surface_changes")
        self.assertGreater(result["sampled_surface_changes"]["repaired_to_original"]["maximum_sampled_distance_stl_units"], 0)
        self.assertFalse(list(folder.glob("*.stl")))

    def test_cavity_removal_is_opt_in(self):
        outer = trimesh.creation.box(extents=[20, 20, 20])
        inner = trimesh.creation.box(extents=[2, 2, 2])
        inner.invert()
        trimesh.util.concatenate([outer, inner]).export(self.inputs / "cavity_raw.stl")
        config = self.config()
        self.assertFalse(pipeline.load_config(config)["repair"]["exterior_only"])
        code, folder = self.run_quietly(config)
        self.assertEqual(code, 1)
        result = json.loads((folder / "report.json").read_text())["jobs"][0]
        self.assertFalse(result["cavity_removal"]["enabled"])
        self.assertIn("multiple repaired shells", result["error"])
        self.assertFalse(list(folder.glob("*.stl")))

    def test_preserves_cavity_geometry_and_inward_material_orientation(self):
        outer = trimesh.creation.box(extents=[20, 20, 20])
        inner = trimesh.creation.box(extents=[2, 2, 2])
        # Deliberately start with outward inner normals: this would fill the void
        # in some slicers unless the nested shell is oriented correctly.
        trimesh.util.concatenate([outer, inner]).export(self.inputs / "cavity_raw.stl")
        code, folder = self.run_quietly(self.config(
            repair={"preserve_cavities": True},
            validation={"max_nearest_vertex_distance": 0, "max_sampled_surface_distance": 0},
        ))
        self.assertEqual(code, 0)
        job = json.loads((folder / "report.json").read_text())["jobs"][0]
        mesh = pipeline.load_stl(Path(job["output"]).read_bytes())
        self.assertEqual(job["after"]["face_components"], 2)
        self.assertAlmostEqual(mesh.volume, 7992)
        self.assertEqual(job["cavity_preservation"]["preserved_inner_shells"], 1)
        self.assertEqual(job["cavity_preservation"]["source_closed_cavities_matched"], 1)
        self.assertEqual(job["cavity_preservation"]["removed_shells"], 0)
        self.assertLess(job["cavity_preservation"]["inner_signed_volumes"][0], 0)
        self.assertEqual(job["geometry_reference"], "entire_original_mesh")

    def test_preserves_open_through_channel(self):
        ring = trimesh.creation.annulus(r_min=3, r_max=5, height=4)
        ring.export(self.inputs / "channel_raw.stl")
        code, folder = self.run_quietly(self.config(repair={"preserve_cavities": True}))
        self.assertEqual(code, 0)
        job = json.loads((folder / "report.json").read_text())["jobs"][0]
        mesh = pipeline.load_stl(Path(job["output"]).read_bytes())
        self.assertEqual(mesh.euler_number, ring.euler_number)
        self.assertFalse(mesh.contains([[0, 0, 0]])[0])
        self.assertEqual(len(mesh.ray.intersects_location([[0,0,-10]], [[0,0,1]])[0]), 0)

    def test_repairs_damaged_outer_and_inner_boundaries_without_discarding_cavity(self):
        outer = trimesh.creation.box(extents=[4,4,4])
        inner = trimesh.creation.box(extents=[1,1,1])
        for mesh in (outer, inner):
            mesh.update_faces(np.arange(len(mesh.faces)) != 0)
        trimesh.util.concatenate([outer,inner]).export(self.inputs / "damaged_cavity_raw.stl")
        code, folder = self.run_quietly(self.config(repair={"preserve_cavities": True}))
        self.assertEqual(code, 0)
        job = json.loads((folder / "report.json").read_text())["jobs"][0]
        self.assertAlmostEqual(job["after"]["signed_volume"], 63)
        self.assertEqual(job["cavity_preservation"]["preserved_inner_shells"], 1)
        self.assertEqual(len(job["protected_boundary_repairs"]), 2)

    def test_preservation_rejects_external_shells_and_solid_islands(self):
        outer = trimesh.creation.box(extents=[20,20,20])
        inner = trimesh.creation.box(extents=[4,4,4])
        external = inner.copy(); external.apply_translation([15,0,0])
        touching = inner.copy(); touching.apply_translation([8,0,0])
        island = trimesh.creation.box(extents=[1,1,1])
        for meshes in ([outer,external], [outer,inner,island]):
            original = trimesh.util.concatenate(meshes)
            with self.assertRaises(RuntimeError):
                pipeline.orient_preserved_cavities(original.copy(), original, 3.5)

    def test_touching_cavity_is_kept_as_empty_space_when_opened_to_exterior(self):
        outer=trimesh.creation.box(extents=[20,20,20])
        inner=trimesh.creation.box(extents=[4,4,4]); inner.apply_translation([8,0,0])
        original=trimesh.util.concatenate([outer,inner])
        result,audit=pipeline.orient_preserved_cavities(original.copy(),original,3.5)
        self.assertAlmostEqual(result.volume,8000-64)
        self.assertFalse(result.contains([[8,0,0]])[0])
        self.assertEqual(pipeline.intersection_count(result),0)
        self.assertEqual(audit['cavity_contact_resolution']['material_volume_in_protected_voids'],0)

    def test_overlapping_voids_merge_without_becoming_filled(self):
        outer=trimesh.creation.box(extents=[20,20,20])
        first=trimesh.creation.box(extents=[4,4,4])
        second=first.copy(); second.apply_translation([2,0,0])
        original=trimesh.util.concatenate([outer,first,second])
        result,audit=pipeline.orient_preserved_cavities(original.copy(),original,3.5)
        self.assertAlmostEqual(result.volume,8000-96)
        self.assertFalse(result.contains([[0,0,0],[2,0,0]]).any())
        self.assertEqual(audit['source_inner_boundaries_matched'],2)
        self.assertEqual(audit['preserved_inner_shells'],1)

    def test_cavity_sharing_an_exterior_vertex_survives_stl_welding_and_cleanup(self):
        outer=trimesh.creation.box(extents=[4,4,4])
        inner=trimesh.creation.box(extents=[1,1,1]); inner.apply_translation([1.5,1.5,1.5])
        trimesh.util.concatenate([outer,inner]).export(self.inputs/'vertex_contact_raw.stl')
        code,folder=self.run_quietly(self.config(repair={'preserve_cavities':True}))
        self.assertEqual(code,0)
        job=json.loads((folder/'report.json').read_text())['jobs'][0]
        mesh=pipeline.load_stl(Path(job['output']).read_bytes())
        self.assertAlmostEqual(mesh.volume,63)
        self.assertFalse(mesh.contains([[1.5,1.5,1.5]])[0])
        self.assertEqual(job['cavity_preservation']['source_inner_boundaries_matched'],1)

    def test_preservation_rejects_lost_or_merged_cavities_even_with_large_distance_limit(self):
        outer = trimesh.creation.box(extents=[20,20,20])
        inner = trimesh.creation.box(extents=[2,2,2])
        original = trimesh.util.concatenate([outer,inner])
        with self.assertRaisesRegex(RuntimeError, "lost"):
            pipeline.orient_preserved_cavities(outer, original, 100)
        second = inner.copy(); second.apply_translation([4,0,0])
        original = trimesh.util.concatenate([outer,inner,second])
        with self.assertRaisesRegex(RuntimeError, "lost, merged"):
            pipeline.orient_preserved_cavities(trimesh.util.concatenate([outer,inner]), original, 100)

    def test_retains_both_inner_walls_when_local_repair_splits_a_cavity(self):
        outer = trimesh.creation.box(extents=[12, 12, 12])
        source_inner = trimesh.creation.box(extents=[6, 2, 2])
        left = trimesh.creation.box(extents=[2.99, 2, 2])
        right = left.copy()
        left.apply_translation([-1.505, 0, 0])
        right.apply_translation([1.505, 0, 0])
        original = trimesh.util.concatenate([outer, source_inner])
        repaired = trimesh.util.concatenate([outer, left, right])
        result, audit = pipeline.orient_preserved_cavities(repaired, original, 1.1)
        self.assertEqual(audit['preserved_inner_shells'], 2)
        self.assertEqual(audit['source_inner_boundaries_split'], 1)
        self.assertEqual(audit['source_inner_boundaries_matched'], 1)
        self.assertEqual(len(audit['source_cavity_correspondence'][0]['output_inner_shells']), 2)
        self.assertAlmostEqual(result.volume, outer.volume - left.volume - right.volume)

    def test_cavity_modes_are_mutually_exclusive_and_boolean(self):
        self.write_mesh()
        for options in ({"preserve_cavities": "true"}, {"preserve_cavities": True, "exterior_only": True}):
            with self.assertRaises(pipeline.ConfigError):
                pipeline.load_config(self.config(repair=options))

    def test_bambu_allows_only_the_verified_number_of_cavity_shells(self):
        text = "manifold = yes\nopen_edges = 0\nnumber_of_parts = 2\nnumber_of_facets = 24\n"
        result = subprocess.CompletedProcess([], 0, stdout=text, stderr="")
        with patch.object(pipeline.subprocess, "run", return_value=result):
            self.assertTrue(pipeline.validate_with_bambu("unused", b"fixture", 24, expected_shells=2)["passed"])
            with self.assertRaises(RuntimeError):
                pipeline.validate_with_bambu("unused", b"fixture", 24)

    def test_distance_failures_include_measurements(self):
        mesh = trimesh.creation.box(extents=[2, 3, 4])
        mesh.apply_translation([0.123456789, 0.234567891, 0.345678912])
        (self.inputs / "precision_raw.stl").write_text(trimesh.exchange.stl.export_stl_ascii(mesh))
        # Zero distance tolerance must report float32 STL export roundoff.
        code, folder = self.run_quietly(self.config(validation={"max_nearest_vertex_distance": 0}))
        self.assertEqual(code, 1)
        result = json.loads((folder / "report.json").read_text())["jobs"][0]
        self.assertEqual(result["stage"], "compare_nearest_vertices")
        self.assertGreater(result["maximum_original_to_new_nearest_vertex_distance"], 0)
        self.assertIn("review threshold 0", result["error"])
        self.assertFalse(list(folder.glob("*.stl")))

    def test_moved_surface_is_measured_in_both_directions(self):
        original = trimesh.creation.box(extents=[2, 3, 4])
        repaired = original.copy()
        repaired.vertices[0] += [0.1, 0.1, 0.1]
        np.testing.assert_array_equal(original.bounds, repaired.bounds)
        changes = pipeline.sampled_surface_changes(original, repaired, 1)
        for direction in ("original_to_repaired", "repaired_to_original"):
            self.assertGreater(changes[direction]["maximum_sampled_distance_stl_units"], 0)

    def test_ascii_stl_and_metadata_are_preserved_in_manifest(self):
        self.write_mesh(ascii_stl=True)
        config = self.config(inputs=[{"path": "inputs/box_raw.stl", "name": "test_part", "chains": ["A", "B"], "color": "#12AB34", "filament": 2}])
        code, folder = self.run_quietly(config)
        self.assertEqual(code, 0)
        part = json.loads((folder / "parts_manifest.json").read_text())["parts"][0]
        self.assertEqual(part["chains"], ["A", "B"])
        self.assertEqual(part["color"], "#12AB34")
        self.assertEqual(part["filament"], 2)
        self.assertEqual(part["file"], "test_part_repaired.stl")

    def test_unknown_duplicate_and_unsafe_yaml_keys_are_rejected(self):
        self.write_mesh()
        with self.assertRaises(pipeline.ConfigError):
            pipeline.load_config(self.config(repair={"fill_hole_max_edges": 20}))
        with self.assertRaises(pipeline.ConfigError):
            pipeline.load_config(self.config(repair={"exterior_only": "true"}))
        path = self.root / "duplicate.yaml"
        path.write_text("schema_version: 1\nschema_version: 1\n")
        with self.assertRaises(pipeline.ConfigError):
            pipeline.load_config(path)
        path.write_text("!!python/object/apply:os.system ['touch should_not_exist']")
        with self.assertRaises(yaml.YAMLError):
            pipeline.load_config(path)

    def test_duplicate_names_and_source_output_overlap_are_rejected(self):
        self.write_mesh()
        with self.assertRaises(pipeline.ConfigError):
            pipeline.load_config(self.config(inputs=["inputs/*_raw.stl", "inputs/box_raw.stl"]))
        with self.assertRaises(pipeline.ConfigError):
            pipeline.load_config(self.config(output_directory="inputs"))

    def test_dry_run_does_not_create_output_directory(self):
        self.write_mesh()
        path = self.config()
        with contextlib.redirect_stdout(io.StringIO()):
            code = pipeline.main(["--config", str(path), "--dry-run"])
        self.assertEqual(code, 0)
        self.assertFalse((self.root / "outputs").exists())

    def test_bambu_manifold_label_alone_does_not_pass_open_edges(self):
        text = "manifold = yes\nopen_edges = 3\nnumber_of_parts = 1\nnumber_of_facets = 12\n"
        result = subprocess.CompletedProcess([], 0, stdout=text, stderr="")
        with patch.object(pipeline.subprocess, "run", return_value=result):
            with self.assertRaisesRegex(RuntimeError, "open edges"):
                pipeline.validate_with_bambu("unused", b"fixture", 12)


if __name__ == "__main__":
    unittest.main()
