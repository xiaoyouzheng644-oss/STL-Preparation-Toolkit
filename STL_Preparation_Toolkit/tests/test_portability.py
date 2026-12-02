import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import trimesh
import yaml
import mesh_pipeline as pipeline


class PortabilityTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="toolkit test ")
        self.root = Path(self.temp.name)
        self.mesh = trimesh.creation.box(extents=[4, 4, 4])
        self.source = self.root / "input.stl"
        self.mesh.export(self.source)

    def tearDown(self):
        self.temp.cleanup()

    def config(self, **kwargs):
        value = {"schema_version": 1, "inputs": ["input.stl"], "output_directory": "output"}
        value.update(kwargs)
        path = self.root / "job.yaml"
        path.write_text(yaml.safe_dump(value), encoding="utf-8")
        return path

    def run_job(self, path):
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            return pipeline.run_batch(pipeline.load_config(path))

    def test_literal_brackets_unicode_and_config_relative_paths(self):
        folder = self.root / "meshes [draft] α"
        folder.mkdir()
        source = folder / "sample [1].stl"
        self.mesh.export(source)
        path = self.config(inputs=[{"path": "meshes [draft] α/sample [1].stl", "name": "part"}])
        path.write_text(path.read_text(encoding="utf-8"), encoding="utf-8-sig")
        config = pipeline.load_config(path)
        self.assertEqual(config['jobs'][0]['source'], source.resolve())
        self.assertEqual(config['output'], (self.root/'output').resolve())

    def test_cache_hits_corruption_recovery_and_option_invalidation(self):
        cache = self.root / "cache"
        opts = dict(pipeline.DEFAULT_REPAIR)
        first, audit = pipeline.repair_boundary_cached(self.mesh, opts, "shape", cache)
        self.assertFalse(audit['cache_hit'])
        with patch.object(pipeline, "repair_local_boundary", side_effect=AssertionError("unexpected repair")):
            second, audit = pipeline.repair_boundary_cached(self.mesh, opts, "shape", cache)
        self.assertTrue(audit['cache_hit'])
        self.assertAlmostEqual(first.volume, second.volume)
        next(cache.glob('*.npz')).write_bytes(b'partial cache entry')
        _, audit = pipeline.repair_boundary_cached(self.mesh, opts, "shape", cache)
        self.assertFalse(audit['cache_hit'])
        opts['clean_inner_loops'] += 1
        _, audit = pipeline.repair_boundary_cached(self.mesh, opts, "shape", cache)
        self.assertFalse(audit['cache_hit'])

    def test_cache_never_skips_full_geometry_validation(self):
        self.mesh.update_faces([False] + [True]*11)
        self.mesh.export(self.source)
        code, _ = self.run_job(self.config(cache_directory="cache"))
        self.assertEqual(code, 0)
        code, run = self.run_job(self.config(cache_directory="cache", validation={"max_sampled_surface_distance": 0}))
        self.assertEqual(code, 1)
        report = json.loads((run/'report.json').read_text())
        self.assertTrue(report['jobs'][0]['protected_boundary_repairs'][0]['cache_hit'])
        self.assertEqual(report['jobs'][0]['stage'], 'compare_surface_changes')
        self.assertFalse(list(run.glob('*.stl')))

    def test_default_mode_does_not_discard_separate_small_solids(self):
        small = trimesh.creation.box(extents=[.2, .2, .2])
        small.apply_translation([2.3, 0, 0])
        trimesh.util.concatenate([self.mesh, small]).export(self.source)
        with patch.object(pipeline, 'repair_local_boundary', side_effect=AssertionError('must reject before cleanup')):
            code, run = self.run_job(self.config(validation={'max_nearest_vertex_distance':100}))
        self.assertEqual(code, 1)
        self.assertIn('Multiple source boundaries', json.loads((run/'report.json').read_text())['jobs'][0]['error'])

    def test_channel_paths_reject_a_filled_through_hole(self):
        ring = trimesh.creation.annulus(r_min=2, r_max=4, height=3)
        solid = trimesh.creation.cylinder(radius=4, height=3)
        checks = [{'name':'axis','origins':[[0,0,-10]],'direction':[0,0,1]}]
        self.assertTrue(pipeline.validate_channels(ring, ring, checks)[0]['passed'])
        with self.assertRaisesRegex(RuntimeError, 'blocked'):
            pipeline.validate_channels(ring, solid, checks)
        with self.assertRaisesRegex(RuntimeError, 'source has too few'):
            pipeline.validate_channels(solid, solid, checks)

    def test_channel_configuration_rejects_invalid_rays(self):
        for values in ([{'name':'axis','origins':[[0,0,0]],'direction':[0,0,0]}],
                       [{'name':'axis','origins':[[0,0,0]],'direction':[0,0,1],'minimum_open_rays':2}],
                       [{'name':'axis','origins':[[0,0,float('nan')]],'direction':[0,0,1]}]):
            with self.assertRaises(pipeline.ConfigError):
                pipeline.load_config(self.config(inputs=[{'path':'input.stl','protected_channels':values}]))

    def test_missing_cavity_backend_fails_before_output_creation(self):
        config = pipeline.load_config(self.config(repair={'preserve_cavities':True}))
        with patch.object(pipeline.importlib, 'import_module', side_effect=ImportError('missing')):
            with self.assertRaisesRegex(pipeline.ConfigError, 'setup_pipeline'):
                pipeline.run_batch(config)
        self.assertFalse(config['output'].exists())

    def test_requested_auto_bambu_never_silently_skips_validation(self):
        with patch.object(pipeline, 'discover_bambu', return_value=None):
            with self.assertRaisesRegex(pipeline.ConfigError, 'explicitly use null'):
                pipeline.load_config(self.config(validation={'bambu_cli':'auto'}))

    def test_bambu_is_sandboxed_to_temporary_working_directory(self):
        def fake_run(command, **kwargs):
            folder = Path(kwargs['cwd'])
            self.assertNotEqual(folder, Path.cwd())
            (folder/'result.json').write_text('temporary side effect')
            self.assertEqual(kwargs['timeout'], 17)
            return subprocess.CompletedProcess(command,0,stdout='manifold = yes\nnumber_of_parts = 1\nnumber_of_facets = 12\n',stderr='')
        with patch.object(pipeline.subprocess, 'run', side_effect=fake_run):
            self.assertTrue(pipeline.validate_with_bambu('unused', b'fixture',12,timeout=17)['passed'])

    def test_interrupt_is_recorded_without_publishing_an_stl(self):
        with patch.object(pipeline, 'repair_mesh', side_effect=KeyboardInterrupt):
            code, run = self.run_job(self.config())
        self.assertEqual(code,130)
        report = json.loads((run/'report.json').read_text())
        self.assertEqual(report['status'],'interrupted')
        self.assertTrue(report['summary']['interrupted'])
        self.assertFalse(json.loads((run/'parts_manifest.json').read_text())['complete_batch'])
        self.assertFalse(list(run.glob('*.stl')))

    def test_same_source_filename_keeps_distinct_diagnostic_candidates(self):
        other=self.root/'other';other.mkdir();self.mesh.export(other/'input.stl')
        code,run=self.run_job(self.config(inputs=[{'path':'input.stl','name':'first'}, {'path':'other/input.stl','name':'second'}]))
        self.assertEqual(code,0)
        jobs=json.loads((run/'report.json').read_text())['jobs']
        paths=[Path(job['diagnostic_candidate']) for job in jobs]
        self.assertNotEqual(*paths)
        self.assertTrue(all(p.is_file() for p in paths))

    def test_cavity_orientation_is_checked_after_actual_stl_export(self):
        outer=trimesh.creation.box(extents=[10,10,10]);inner=trimesh.creation.box(extents=[2,2,2])
        wrong=trimesh.util.concatenate([outer,inner])
        payload=trimesh.exchange.stl.export_stl(wrong)
        self.source.write_bytes(payload)
        with patch.object(pipeline.trimesh.exchange.stl,'export_stl',return_value=payload):
            code,run=self.run_job(self.config(repair={'preserve_cavities':True}))
        self.assertEqual(code,1)
        self.assertIn('orientation',json.loads((run/'report.json').read_text())['jobs'][0]['error'])

    def test_zero_contact_radius_prevents_automatic_point_opening(self):
        outer=trimesh.creation.box(extents=[4,4,4]);inner=trimesh.creation.box(extents=[1,1,1])
        inner.apply_translation([1.5,1.5,1.5])
        source=trimesh.util.concatenate([outer,inner])
        with self.assertRaisesRegex(RuntimeError, 'contact_opening_radius'):
            pipeline.orient_preserved_cavities(source.copy(),source,3.5,contact_opening_radius=0)

    def test_report_records_versions_units_and_source_integrity(self):
        original=hashlib.sha256(self.source.read_bytes()).hexdigest()
        code,run=self.run_job(self.config(coordinate_units='model units'))
        self.assertEqual(code,0)
        report=json.loads((run/'report.json').read_text())
        self.assertEqual(report['coordinate_units'],'model units')
        self.assertIn('pymeshfix-cavity',report['software']['packages'])
        self.assertEqual(report['software']['pipeline_sha256'],hashlib.sha256(Path(pipeline.__file__).read_bytes()).hexdigest())
        self.assertEqual(hashlib.sha256(self.source.read_bytes()).hexdigest(),original)


if __name__ == '__main__':
    unittest.main()
