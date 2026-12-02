#!/usr/bin/env python3
"""YAML-driven STL repair with validation and a new output directory per run."""

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import glob
import io
from pathlib import Path
import hashlib
import json
import math
import os
import platform
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import time
from importlib import metadata
from functools import lru_cache
import importlib

try:
    import numpy as np
    import pymeshfix
    from scipy.spatial import cKDTree
    import trimesh
    import yaml
except ImportError as error:
    raise SystemExit(f"Missing or incompatible dependency: {error}. Run setup_pipeline.py with Python 3.12–3.14, then use its virtual-environment Python.") from error


VERSION = "1.3.0"
DEFAULT_REPAIR = {
    "backend": "meshfix", "fill_holes_max_edges": 20,
    "max_residual_boundary_diagonal": 3.5,
    "clean_max_iterations": 5, "clean_inner_loops": 3,
    "exterior_only": False,
    "preserve_cavities": False,
    "micro_fragment_max_volume": 0.0,
    "contact_opening_radius": 0.005,
}
DEFAULT_VALIDATION = {
    "bounds_tolerance": 1e-5,
    "max_nearest_vertex_distance": 3.5,
    "max_sampled_surface_distance": 3.5,
    "bambu_cli": None,
    "bambu_timeout_seconds": 60,
}
STL_DTYPE = np.dtype([
    ("normal", "<f4", (3,)), ("vertices", "<f4", (3, 3)), ("attribute", "<u2")
])


def load_stl(data):
    count = struct.unpack_from("<I", data, 80)[0] if len(data) >= 84 else -1
    if count >= 0 and len(data) == 84 + count * 50:
        triangles = np.frombuffer(data, dtype=STL_DTYPE, offset=84)["vertices"].astype(float)
    else:
        loaded = trimesh.load_mesh(io.BytesIO(data), file_type="stl", process=False)
        if not isinstance(loaded, trimesh.Trimesh):
            raise ValueError("The STL did not contain a triangle mesh")
        triangles = loaded.triangles.copy()
    if len(triangles) < 4:
        raise ValueError("At least four triangles are required for this solid-mesh workflow")
    if not np.isfinite(triangles).all():
        raise ValueError("Non-finite STL coordinates")
    if np.abs(triangles).max() > np.finfo(np.float32).max:
        raise ValueError("Coordinates exceed the finite range of binary STL")
    vertices, inverse = np.unique(triangles.reshape(-1, 3), axis=0, return_inverse=True)
    if len(vertices) < 4:
        raise ValueError("At least four distinct vertices are required for a solid mesh")
    return trimesh.Trimesh(vertices=vertices, faces=inverse.reshape(-1, 3), process=False)


def nonmanifold_vertex_count(faces):
    """A closed manifold vertex must have one circular link, not several fans."""
    corners = np.concatenate((faces, faces[:, [1, 2, 0]], faces[:, [2, 0, 1]]))
    corners = corners[np.argsort(corners[:, 0], kind="stable")]
    offsets = np.r_[0, np.flatnonzero(np.diff(corners[:, 0])) + 1, len(corners)]
    bad = 0
    for lo, hi in zip(offsets[:-1], offsets[1:]):
        neighbors = defaultdict(list)
        for a, b in corners[lo:hi, 1:].tolist():
            neighbors[a].append(b)
            neighbors[b].append(a)
        if any(len(values) != 2 for values in neighbors.values()):
            bad += 1
            continue
        seen = set()
        pending = [next(iter(neighbors))]
        while pending:
            node = pending.pop()
            if node not in seen:
                seen.add(node)
                pending.extend(neighbors[node])
        if len(seen) != len(neighbors):
            bad += 1
    return bad


def metrics(mesh, check_vertices=False):
    _, edge_counts = np.unique(mesh.edges_sorted, axis=0, return_counts=True)
    _, face_counts = np.unique(np.sort(mesh.faces, axis=1), axis=0, return_counts=True)
    components = trimesh.graph.connected_components(
        mesh.face_adjacency, nodes=np.arange(len(mesh.faces)), engine="scipy"
    )
    result = {
        "vertices": len(mesh.vertices), "faces": len(mesh.faces),
        "bounds": mesh.bounds.tolist(), "extents_stl_units": mesh.extents.tolist(),
        "boundary_edges": int((edge_counts == 1).sum()),
        "nonmanifold_edges": int((edge_counts > 2).sum()),
        "duplicate_faces": int((face_counts - 1).sum()),
        "zero_area_faces": int((mesh.area_faces == 0).sum()),
        "watertight": bool(mesh.is_watertight),
        "winding_consistent": bool(mesh.is_winding_consistent),
        "face_components": len(components),
        "signed_volume": float(mesh.volume),
    }
    if check_vertices:
        result["nonmanifold_vertices"] = nonmanifold_vertex_count(mesh.faces)
    return result


def surface_samples(mesh):
    """Vertices, edge midpoints and centroid of every triangle."""
    barycentric = np.array([
        [1/3, 1/3, 1/3], [.5, .5, 0], [.5, 0, .5], [0, .5, .5],
        [1, 0, 0], [0, 1, 0], [0, 0, 1],
    ])
    return np.einsum("ij,njk->nik", barycentric, mesh.triangles).reshape(-1, 3)


def intersection_count(mesh):
    checker = pymeshfix.PyTMesh()
    checker.set_quiet(True)
    checker.load_array(
        np.ascontiguousarray(mesh.vertices, dtype=np.float64),
        np.ascontiguousarray(mesh.faces, dtype=np.int32),
    )
    if checker.n_faces != len(mesh.faces) or checker.n_points != len(mesh.vertices):
        raise RuntimeError("Intersection checker changed mesh connectivity on loading")
    return len(checker.select_intersecting_triangles())


def prepare_exterior(original):
    """Select a unique enclosing exterior, never just the largest component."""
    groups = trimesh.graph.connected_components(
        original.face_adjacency, nodes=np.arange(len(original.faces)), engine="scipy"
    )
    audit = {"enabled": True, "removed_shells": 0, "removed_faces": 0,
             "verified": False, "shells": []}
    if len(groups) == 1:
        audit["verified"] = True
        return original, [], audit
    components = []
    for ids in groups:
        mesh = trimesh.Trimesh(vertices=original.vertices.copy(), faces=original.faces[ids], process=False)
        mesh.remove_unreferenced_vertices()
        components.append(mesh)
    # A strictly enclosing shell must carry the full input's extrema. Bounds
    # only nominate the candidate; containment and intersections are checked too.
    candidates = [i for i, mesh in enumerate(components) if np.array_equal(mesh.bounds, original.bounds)]
    if len(candidates) != 1:
        raise RuntimeError("Exterior-only mode needs one enclosing exterior; separate or ambiguous shells require review")
    outer_index = candidates[0]
    exterior = components[outer_index]
    cavities = []
    for i, mesh in enumerate(components):
        if i == outer_index:
            continue
        topology = metrics(mesh, check_vertices=True)
        if not topology["watertight"] or any(topology[key] for key in (
            "nonmanifold_vertices", "duplicate_faces", "zero_area_faces",
        )):
            raise RuntimeError("Exterior-only mode refuses to discard an open or non-manifold inner component")
        points = surface_samples(mesh)
        if not exterior.contains(points).all():
            raise RuntimeError("A separate component is not enclosed by the original exterior; it cannot be discarded")
        cavities.append(mesh)
        audit["shells"].append({
            "input_component_index": i, "vertices": len(mesh.vertices),
            "faces": len(mesh.faces), "bounds": mesh.bounds.tolist(),
            "containment_samples": len(points), "inside_original_exterior": True,
        })
    audit["removed_shells"] = len(cavities)
    audit["removed_faces"] = sum(len(mesh.faces) for mesh in cavities)
    return exterior, cavities, audit


def validate_enclosed_cavities(exterior, cavities, audit):
    """Check candidate removals against the validated closed output surface."""
    if not cavities:
        return
    tolerance = max(1e-7, float(exterior.extents.max()) * 1e-8)
    for cavity, entry in zip(cavities, audit["shells"]):
        points = surface_samples(cavity)
        if not exterior.contains(points).all():
            raise RuntimeError("An inner component is not enclosed by the repaired exterior")
        clearance = float(trimesh.proximity.closest_point(exterior, points)[1].min())
        entry.update({"inside_repaired_exterior": True, "minimum_sampled_clearance": clearance})
        if clearance <= tolerance:
            raise RuntimeError("An inner component touches the exterior; cavity removal requires review")
    # Sampling alone could miss a triangle crossing a concave exterior. Check
    # the combined surfaces for intersections, including between cavity walls.
    combined = trimesh.util.concatenate([exterior, *cavities])
    intersections = intersection_count(combined)
    audit["combined_intersecting_triangles_detected"] = intersections
    if intersections:
        raise RuntimeError("Inner and exterior surfaces intersect; cavity removal requires review")
    audit["clearance_tolerance"] = tolerance
    audit["verified"] = True


def split_shells(mesh):
    """Split by shared edges without repairing or discarding any faces."""
    groups = trimesh.graph.connected_components(
        mesh.face_adjacency, nodes=np.arange(len(mesh.faces)), engine="scipy"
    )
    return [mesh.submesh([ids], append=True, repair=False) for ids in groups]


def split_vertex_shells(mesh):
    """Keep non-manifold patches attached to the boundary they share vertices with."""
    groups = trimesh.graph.connected_components(
        mesh.edges_unique, nodes=np.arange(len(mesh.vertices)), engine="scipy"
    )
    labels = np.empty(len(mesh.vertices), dtype=int)
    for i, ids in enumerate(groups):
        labels[ids] = i
    face_labels = labels[mesh.faces[:, 0]]
    return [mesh.submesh([np.flatnonzero(face_labels == i)], append=True, repair=False)
            for i in range(len(groups)) if np.any(face_labels == i)]


def split_protected_boundaries(mesh, micro_fragment_max_volume=0.0, diagnostics=None):
    """Protect genuine closed cavities even when they share a non-manifold vertex.

    Duplicate/zero-area triangles and open patches sharing exterior vertices stay
    with the exterior repair. Closed nonzero-volume inner walls remain separate.
    """
    clean = mesh.copy()
    clean.update_faces(clean.unique_faces())
    clean.update_faces(clean.nondegenerate_faces())
    groups = trimesh.graph.connected_components(clean.face_adjacency,
                    nodes=np.arange(len(clean.faces)),engine='scipy')
    pieces = [clean.submesh([ids],append=True,repair=False) for ids in groups]
    candidates = [i for i,shell in enumerate(pieces) if np.array_equal(shell.bounds,clean.bounds)]
    if len(candidates)!=1:
        raise RuntimeError('Cannot identify one exterior for protected boundary repairs')
    outer_index=candidates[0]
    outer_vertices=np.unique(clean.faces[groups[outer_index]])
    outer_faces=[groups[outer_index]]
    protected=[]
    for i,shell in enumerate(pieces):
        if i==outer_index: continue
        if shell.is_watertight:
            reference=shell.copy()
            trimesh.repair.fix_winding(reference)
            if (len(shell.faces)==4 and not shell.is_winding_consistent and
                    abs(reference.volume)<=micro_fragment_max_volume):
                outer_faces.append(groups[i])
                if diagnostics is not None:
                    diagnostics.append({'faces':4,'volume':abs(float(reference.volume)),
                                        'bounds':shell.bounds.tolist(),'reason':'inspected microscopic four-face winding defect'})
                continue
            if reference.is_winding_consistent and abs(reference.volume)>1e-12:
                protected.append(shell)
                continue
        shared=np.intersect1d(outer_vertices,np.unique(clean.faces[groups[i]]))
        if len(shared):
            outer_faces.append(groups[i])
        else:
            protected.append(shell)
    outer=clean.submesh([np.concatenate(outer_faces)],append=True,repair=False)
    return [outer,*protected]


def orient_preserved_cavities(repaired, original, maximum_distance, micro_fragment_max_volume=0.0,
                             contact_opening_radius=0.005):
    """Keep one exterior and all enclosed void walls, with material-facing normals.

    External solids and nested solid islands fail validation. Cavity contacts
    are resolved by subtracting complete void volumes. A connected closed shell which does
    not intersect the exterior is entirely on one side of it, so a witness point
    plus the complete triangle-intersection check establishes enclosure.
    """
    shells = split_shells(repaired)
    candidates = [i for i, shell in enumerate(shells)
                  if np.array_equal(shell.bounds, repaired.bounds)]
    if len(candidates) != 1:
        raise RuntimeError("Cavity preservation requires one enclosing exterior; separate solids need review")
    outer_index = candidates[0]
    outer = shells[outer_index]
    inner = [shell for i, shell in enumerate(shells) if i != outer_index]
    for shell in shells:
        if not shell.is_watertight or not shell.is_winding_consistent or abs(shell.volume) <= 1e-12:
            raise RuntimeError("A repaired cavity boundary is not a valid closed oriented shell")
    if outer.volume < 0:
        outer.invert()
    # One witness suffices for a connected boundary when combined with the full
    # intersection check below. Choose it away from contact sites, and query all
    # witnesses together rather than repeatedly casting rays through the mesh.
    outer_tree=cKDTree(outer.vertices)
    witnesses=[]
    for shell in inner:
        distances=outer_tree.query(shell.vertices)[0]
        witnesses.append(shell.vertices[int(distances.argmax())])
    if witnesses and not outer.contains(np.asarray(witnesses)).all():
        raise RuntimeError('A separate repaired shell is not enclosed by the exterior')
    # Disjoint nested void boundaries would imply a disconnected solid island.
    for i, shell in enumerate(inner):
        for j, other in enumerate(inner):
            if i != j and np.all(shell.bounds[0] >= other.bounds[0]) and np.all(shell.bounds[1] <= other.bounds[1]):
                if other.contains(shell.vertices[:1])[0]:
                    raise RuntimeError("Nested inner shells imply a separate solid island; manual review required")
        if shell.volume > 0:
            shell.invert()
    combined = trimesh.util.concatenate([outer, *inner])
    unique_positions,position_counts=np.unique(combined.vertices,axis=0,return_counts=True)
    contacts=unique_positions[position_counts>1]
    # Exact shared vertices between separately repaired closed boundaries are
    # already known contacts; avoid the intersection check's pathological case.
    count = -1 if len(contacts) else intersection_count(combined)
    if combined.volume <= 0:
        raise RuntimeError("Preserved cavity walls leave a nonpositive material volume")

    # Every input cavity must still map to its own inner boundary or boundaries.
    # Repair of a folded neck may split one defective wall; retain both results.
    # Separate source cavities may not collapse onto a shared output boundary.
    source_shells = split_protected_boundaries(original,micro_fragment_max_volume)
    source_outer = [i for i, shell in enumerate(source_shells)
                    if np.array_equal(shell.bounds, original.bounds)]
    if len(source_outer) != 1:
        raise RuntimeError("Cannot identify the original exterior for cavity retention checks")
    retained = []
    labels = np.concatenate([np.full(len(shell.vertices), i, dtype=int) for i, shell in enumerate(inner)]) if inner else np.empty(0, dtype=int)
    tree = cKDTree(np.vstack([shell.vertices for shell in inner])) if inner else None
    matched = set()
    for i, shell in enumerate(source_shells):
        if i == source_outer[0]:
            continue
        reference_shell = shell.copy()
        if tree is None:
            raise RuntimeError("An original closed cavity was lost during repair")
        distances, indices = tree.query(reference_shell.vertices)
        votes = np.bincount(labels[indices], minlength=len(inner))
        matches = np.flatnonzero(votes)
        if distances.max() > maximum_distance or any(int(match) in matched for match in matches):
            raise RuntimeError("An original closed cavity was lost, merged, or changed beyond its retention limit")
        matched.update(int(match) for match in matches)
        retained.append({"source_component": i, "output_inner_shells": matches.tolist(),
                         "maximum_nearest_vertex_distance": float(distances.max()),
                         "source_watertight": bool(reference_shell.is_watertight),
                         "source_signed_volume": float(reference_shell.volume)})
    contact_audit = {"needed": False, "intersecting_triangles_before": count}
    if count:
        import manifold3d as manifold
        for shell in [outer, *inner]:
            if intersection_count(shell):
                raise RuntimeError("A protected cavity boundary still self-intersects")
        def solid(shell):
            mesh = shell.copy()
            if mesh.volume < 0:
                mesh.invert()
            value = manifold.Manifold(manifold.Mesh64(
                np.asarray(mesh.vertices,dtype=np.float64),
                np.asarray(mesh.faces,dtype=np.uint64)))
            if value.status() != manifold.Error.NoError:
                raise RuntimeError(f"Cavity Boolean input is not manifold: {value.status()}")
            return value
        exterior_solid = solid(outer)
        void_solids=[solid(shell) for shell in inner]
        contact_radius=contact_opening_radius
        if len(contacts) and contact_radius == 0:
            raise RuntimeError("Point contacts need a positive repair.contact_opening_radius in input units")
        # A zero-thickness point junction cannot be represented by a manifold
        # STL. Open only that junction into the existing void by 0.005 source
        # units; all original empty volume is retained by Boolean union.
        void_solids += [manifold.Manifold.sphere(contact_radius,16).translate(point.tolist()) for point in contacts]
        voids = manifold.Manifold.batch_boolean(void_solids,manifold.OpType.Add)
        material = exterior_solid - voids
        if material.status() != manifold.Error.NoError or material.is_empty():
            raise RuntimeError("Cavity-preserving subtraction failed")
        intrusion = abs(float((material ^ voids).volume()))
        # Bound volume roundoff by a two-ULP shell at STL float32 precision.
        coordinate_ulp = abs(float(np.spacing(np.float32(np.abs(combined.vertices).max()))))
        intrusion_tolerance = 2*coordinate_ulp*sum(shell.area for shell in inner)
        if intrusion > intrusion_tolerance:
            raise RuntimeError(f"Cavity-preserving subtraction left material in a protected void: {intrusion}; void volume {voids.volume()}")
        raw = material.to_mesh64()
        combined = trimesh.Trimesh(np.asarray(raw.vert_properties[:,:3]),np.asarray(raw.tri_verts),process=False)
        final_shells = split_shells(combined)
        positive = [shell for shell in final_shells if shell.volume>0]
        negative = [shell for shell in final_shells if shell.volume<0]
        if len(positive)!=1 or not np.array_equal(positive[0].bounds,combined.bounds):
            raise RuntimeError("Cavity subtraction disconnected the printable solid")
        # Validate intersections on the actual float32 STL below, as for every
        # other pipeline output; Boolean intermediate precision can differ.
        contact_audit = {"needed": True, "intersecting_triangles_before": count,
                         "method": "exterior minus union of all protected void volumes",
                         "material_volume_in_protected_voids": intrusion,
                         "void_volume_roundoff_tolerance": float(intrusion_tolerance),
                         "point_contacts_opened": len(contacts),
                         "local_contact_opening_radius": contact_radius if len(contacts) else 0,
                         "enclosed_inner_shells_before": len(inner),
                         "enclosed_inner_shells_after": len(negative)}
        outer,inner = positive[0],negative
    return combined, {
        "enabled": True, "verified": True, "preserved_inner_shells": len(inner),
        "removed_shells": 0, "source_inner_boundaries_matched": len(retained),
        "source_inner_boundaries_split": sum(len(item['output_inner_shells']) > 1 for item in retained),
        "source_closed_cavities_matched": sum(item['source_watertight'] for item in retained),
        "source_cavity_correspondence": retained,
        "inner_signed_volumes": [float(shell.volume) for shell in inner],
        "outer_signed_volume": float(outer.volume),
        "combined_intersecting_triangles_detected": 0,
        "cavity_contact_resolution": contact_audit,
    }


def repair_local_boundary(reference, options, part):
    """Existing bounded MeshFix cleanup, applied to one protected boundary at a time."""
    if options.get("preserve_cavities", False):
        # Upstream cleanup unconditionally discards all but the largest shell
        # whenever removal of a bad patch separates a component. That may be
        # an authentic cavity boundary, even in a previously connected mesh.
        import pymeshfix_cavity
        repair = pymeshfix_cavity.PyTMesh()
        backend = "pymeshfix-cavity " + pymeshfix_cavity.__version__
    else:
        repair = pymeshfix.PyTMesh()
        backend = "pymeshfix"
    repair.set_quiet(True)
    repair.load_array(np.ascontiguousarray(reference.vertices, dtype=np.float64),
                      np.ascontiguousarray(reference.faces, dtype=np.int32))
    repair.fix_connectivity()
    initial_boundaries = repair.n_boundaries
    holes_filled = repair.fill_small_boundaries(options["fill_holes_max_edges"], True)
    residual_boundary_details = []
    if repair.n_boundaries:
        rv, rf = repair.return_arrays()
        interim = trimesh.Trimesh(vertices=rv, faces=rf, process=False)
        edges, counts = np.unique(interim.edges_sorted, axis=0, return_counts=True)
        border = edges[counts == 1]
        groups = trimesh.graph.connected_components(border, nodes=np.unique(border), engine="scipy")
        for group in groups:
            local_edges = border[np.isin(border[:, 0], group)]
            detail = {"edges": len(local_edges),
                      "bounding_box_diagonal": float(np.linalg.norm(np.ptp(rv[group], axis=0)))}
            residual_boundary_details.append(detail)
            if (detail["edges"] > options["fill_holes_max_edges"] or
                    detail["bounding_box_diagonal"] > options["max_residual_boundary_diagonal"]):
                raise RuntimeError(f"{part}: boundary needs manual inspection: {detail}")
    if not repair.clean(max_iters=options["clean_max_iterations"], inner_loops=options["clean_inner_loops"]):
        raise RuntimeError(f"{part}: local repair did not converge")
    vertices, faces = repair.return_arrays()
    if not len(faces):
        raise RuntimeError(f"{part}: cleanup lost an entire protected boundary")
    return trimesh.Trimesh(vertices=vertices, faces=faces, process=False), {
        "backend": backend,
        "initial_boundaries": initial_boundaries, "holes_filled": holes_filled,
        "residual_boundary_details": residual_boundary_details,
        "source_faces": len(reference.faces), "repaired_faces": len(faces),
    }


@lru_cache(maxsize=1)
def software_report():
    packages = {}
    for name in ("numpy", "scipy", "trimesh", "pymeshfix", "pymeshfix-cavity",
                 "manifold3d", "rtree", "networkx", "PyYAML"):
        try:
            packages[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            packages[name] = None
    return {"python": platform.python_version(), "system": platform.system(),
            "machine": platform.machine(), "packages": packages,
            "pipeline_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}


@lru_cache(maxsize=2)
def backend_fingerprint(preserve_cavities):
    name = "pymeshfix_cavity" if preserve_cavities else "pymeshfix"
    module = importlib.import_module(name + "._meshfix")
    return hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest()


def repair_boundary_cached(reference, options, part, cache_directory=None):
    """Cache local repairs only; all exported-mesh validation still runs."""
    if cache_directory is None:
        return repair_local_boundary(reference, options, part)
    cache_directory = Path(cache_directory)
    signature = {"schema": 1, "pipeline": VERSION, "software": software_report(),
                 "backend_sha256": backend_fingerprint(options.get("preserve_cavities", False)),
                 "options": options, "vertex_shape": reference.vertices.shape,
                 "face_shape": reference.faces.shape}
    vertices = np.asarray(reference.vertices, dtype="<f8")
    faces = np.asarray(reference.faces, dtype="<i8")
    key = hashlib.sha256(json.dumps(signature, sort_keys=True).encode() +
                         vertices.tobytes() + faces.tobytes()).hexdigest()
    arrays = cache_directory / (key + ".npz")
    audit_path = cache_directory / (key + ".json")
    try:
        payload = arrays.read_bytes()
        record = json.loads(audit_path.read_text(encoding="utf-8"))
        if record["sha256"] != hashlib.sha256(payload).hexdigest():
            raise ValueError("Cache checksum mismatch")
        with np.load(io.BytesIO(payload), allow_pickle=False) as stored:
            rv, rf = stored["vertices"], stored["faces"]
        if (rv.ndim != 2 or rv.shape[1] != 3 or rf.ndim != 2 or rf.shape[1] != 3 or
                not len(rf) or not np.isfinite(rv).all() or rf.dtype.kind not in "iu" or
                rf.min() < 0 or rf.max() >= len(rv)):
            raise ValueError("Invalid cached arrays")
        audit = record["audit"]
        if not isinstance(audit, dict) or any(k not in audit for k in
                ("backend", "initial_boundaries", "holes_filled", "residual_boundary_details")):
            raise ValueError("Invalid cached audit")
        return trimesh.Trimesh(rv, rf, process=False), {**audit, "cache_hit": True}
    except (OSError, ValueError, KeyError, TypeError, EOFError):
        # Interrupted, stale or corrupt cache entries are recomputed.
        pass
    mesh, audit = repair_local_boundary(reference, options, part)
    buffer = io.BytesIO()
    np.savez_compressed(buffer, vertices=mesh.vertices, faces=mesh.faces)
    payload = buffer.getvalue()
    cache_directory.mkdir(parents=True, exist_ok=True)
    atomic_bytes(arrays, payload)
    write_json(audit_path, {"sha256": hashlib.sha256(payload).hexdigest(), "audit": audit})
    return mesh, {**audit, "cache_hit": False}


def validate_channels(original, repaired, checks):
    """Protect user-specified straight paths; this is not exhaustive channel detection."""
    results = []
    for check in checks:
        origins = np.asarray(check["origins"], dtype=float)
        direction = np.asarray(check["direction"], dtype=float)
        direction /= np.linalg.norm(direction)
        directions = np.tile(direction, (len(origins), 1))
        counts = []
        for mesh in (original, repaired):
            _, rays, _ = mesh.ray.intersects_location(origins, directions, multiple_hits=True)
            counts.append(np.bincount(rays, minlength=len(origins)))
        before, after = counts
        if (before == 0).sum() < check.get("minimum_open_rays", 1):
            raise RuntimeError(f"Protected channel {check['name']}: source has too few open test rays")
        if np.any(after[before == 0] != 0):
            raise RuntimeError(f"Protected channel {check['name']}: repair blocked a previously open test ray")
        results.append({"name": check["name"], "source_intersections": before.tolist(),
                        "output_intersections": after.tolist(), "passed": True,
                        "open_rays": int((after == 0).sum())})
    return results


def sampled_surface_changes(original, repaired, maximum_distance, diagnostics=None):
    """Compare rebuilt patches at vertices, edge midpoints and centroids.

    This is a finite sampling check, not an exact Hausdorff bound.
    """
    distances, original_indices = cKDTree(original.vertices).query(repaired.vertices)

    def keys(faces):
        rows = np.ascontiguousarray(np.sort(faces, axis=1), dtype=np.int64)
        return rows.view(np.dtype((np.void, 24))).ravel()

    old_keys = keys(original.faces)
    new_keys = keys(original_indices[repaired.faces])
    moved_faces = (distances[repaired.faces] > 0).any(axis=1)
    # A triangle with moved vertices is changed in BOTH comparison directions,
    # even when its vertices still map to the same nearest original indices.
    old_changed = ~np.isin(old_keys, new_keys[~moved_faces])
    new_changed = ~np.isin(new_keys, old_keys)
    new_changed |= moved_faces
    barycentric = np.array([
        [1/3, 1/3, 1/3], [.5, .5, 0], [.5, 0, .5], [0, .5, .5],
        [1, 0, 0], [0, 1, 0], [0, 0, 1],
    ])
    result = {} if diagnostics is None else diagnostics
    for name, source, mask, target in (
        ("original_to_repaired", original, old_changed, repaired),
        ("repaired_to_original", repaired, new_changed, original),
    ):
        points = np.einsum("ij,njk->nik", barycentric, source.triangles[mask]).reshape(-1, 3)
        delta = trimesh.proximity.closest_point(target, points)[1] if len(points) else np.array([0.])
        result[name] = {
            "changed_faces_ignoring_winding": int(mask.sum()),
            "samples": len(points),
            "maximum_sampled_distance_stl_units": float(delta.max()),
            "distance_percentiles_50_95_99_100": np.percentile(delta, [50, 95, 99, 100]).tolist(),
        }
        if delta.max() > maximum_distance:
            raise RuntimeError(f"{name}: a repaired patch requires visual review ({delta.max()})")
    return result


def validate_with_bambu(executable, payload, expected_faces, expected_shells=1, timeout=60):
    """Read-only native import check; never slice, send, or start a print."""
    with tempfile.TemporaryDirectory(prefix="bambu-mesh-validate-") as folder:
        folder = Path(folder)
        candidate = folder / "candidate.stl"
        candidate.write_bytes(payload)
        command = [str(executable), "--datadir", str(folder / "settings"), "--info", str(candidate)]
        # Some versions write result.json into the working directory.
        result = subprocess.run(command, capture_output=True, text=True, timeout=timeout, cwd=folder)
    if result.returncode:
        raise RuntimeError(f"Bambu import check failed: {result.stderr.strip() or result.stdout.strip()}")
    values = dict(re.findall(r"^([a-z_]+)\s*=\s*(.+)$", result.stdout, re.MULTILINE))
    if values.get("manifold", "").strip() != "yes":
        raise RuntimeError("Bambu did not confirm that the mesh is manifold")
    if int(values.get("open_edges", 0)) != 0 or int(values.get("number_of_parts", 0)) != expected_shells:
        raise RuntimeError("Bambu detected open edges or multiple parts")
    if int(values.get("number_of_facets", -1)) != expected_faces:
        raise RuntimeError("Bambu changed the triangle count during import")
    return {"passed": True, "values": values, "log": result.stdout}


def repair_mesh(source, repair_options, validation, diagnostics=None, candidate_directory=None,
                cache_directory=None, protected_channels=None):
    started = time.monotonic()
    diagnostics = {} if diagnostics is None else diagnostics
    diagnostics["stage"] = "load"
    part = source.name
    data = source.read_bytes()
    original = load_stl(data)
    before = metrics(original)
    diagnostics.update({"before": before, "source_sha256": hashlib.sha256(data).hexdigest(), "stage": "repair"})
    reference = original
    cavities = []
    cavity_audit = {"enabled": False, "removed_shells": 0, "removed_faces": 0, "shells": []}
    diagnostics["cavity_removal"] = cavity_audit
    if repair_options.get("exterior_only", False):
        diagnostics["stage"] = "identify_exterior"
        reference, cavities, cavity_audit = prepare_exterior(original)
    elif not repair_options.get("preserve_cavities", False) and before["face_components"] > 1:
        # Cleanup must not silently drop a smaller solid or cavity. A mode must
        # explicitly establish which boundaries belong to the intended solid.
        raise RuntimeError("Multiple source boundaries require preserve_cavities or exterior_only; multiple repaired shells need orientation review")
    reference_label = "retained_original_exterior" if cavity_audit["enabled"] else "entire_original_mesh"
    diagnostics.update({"cavity_removal": cavity_audit, "geometry_reference": reference_label,
                        "comparison_reference": before if reference is original else metrics(reference), "stage": "repair"})
    micro_defects=[]
    protected = split_protected_boundaries(reference,repair_options.get('micro_fragment_max_volume',0.0),micro_defects) if repair_options.get("preserve_cavities", False) else [reference]
    diagnostics['micro_fragment_repairs']=micro_defects
    repaired_boundaries, boundary_audits = [], []
    for i, boundary in enumerate(protected):
        result, audit = repair_boundary_cached(boundary, repair_options, f"{part} boundary {i}", cache_directory)
        repaired_boundaries.append(result)
        boundary_audits.append(audit)
    repaired = trimesh.util.concatenate(repaired_boundaries)
    diagnostics["protected_boundary_repairs"] = boundary_audits
    initial_boundaries = sum(item["initial_boundaries"] for item in boundary_audits)
    holes_filled = sum(item["holes_filled"] for item in boundary_audits)
    residual_boundary_details = [detail for item in boundary_audits for detail in item["residual_boundary_details"]]
    preliminary = metrics(repaired)
    preservation_audit = {"enabled": False}
    # Require one closed output shell. Exterior-only mode may exclude verified
    # enclosed walls, but never silently drops separate exterior components.
    if repair_options.get("preserve_cavities", False):
        diagnostics["stage"] = "preserve_cavities"
        repaired, preservation_audit = orient_preserved_cavities(
            repaired, original, validation["max_nearest_vertex_distance"],repair_options.get('micro_fragment_max_volume',0.0),
            repair_options.get('contact_opening_radius', 0.005)
        )
        diagnostics["cavity_preservation"] = preservation_audit
    elif preliminary["face_components"] != 1:
        raise RuntimeError(f"{part}: multiple repaired shells need orientation review")
    if repaired.volume < 0:
        repaired.invert()

    # Validate the actual STL representation after float32 export and welding
    # identical coordinates, rather than trusting only the in-memory mesh.
    payload = trimesh.exchange.stl.export_stl(repaired)
    if candidate_directory is not None:
        candidate_directory.mkdir(parents=True,exist_ok=True)
        candidate_path=candidate_directory/(source.stem+'_candidate.stl')
        candidate_path.write_bytes(payload)
        diagnostics['diagnostic_candidate']=str(candidate_path)
    diagnostics["stage"] = "validate_exported_stl"
    exported = load_stl(payload)
    after = metrics(exported, check_vertices=True)
    after["intersecting_triangles_detected"] = intersection_count(exported)
    diagnostics["after"] = after
    required_zero = (
        "boundary_edges", "nonmanifold_edges", "nonmanifold_vertices",
        "duplicate_faces", "zero_area_faces", "intersecting_triangles_detected",
    )
    if any(after[key] for key in required_zero) or not all((
        after["watertight"], after["winding_consistent"], after["signed_volume"] > 0,
    )):
        raise RuntimeError(f"{part}: exported STL failed validation: {after}")
    if preservation_audit["enabled"]:
        exported_shells = split_shells(exported)
        positive = [shell for shell in exported_shells if shell.volume > 0]
        negative = [shell for shell in exported_shells if shell.volume < 0]
        if (len(positive) != 1 or len(negative) != preservation_audit["preserved_inner_shells"] or
                len(positive) + len(negative) != len(exported_shells) or
                not np.array_equal(positive[0].bounds, exported.bounds)):
            raise RuntimeError("STL export changed the validated cavity boundary topology or orientation")
    diagnostics["stage"] = "verify_enclosed_cavities"
    validate_enclosed_cavities(exported, cavities, cavity_audit)
    bounds_delta = float(np.abs(exported.bounds - original.bounds).max())
    diagnostics["maximum_bounding_box_coordinate_change"] = bounds_delta
    if bounds_delta > validation["bounds_tolerance"]:
        raise RuntimeError(f"{part}: unexpected bounding-box change: {bounds_delta}")

    # Distances to nearest vertices are not a surface Hausdorff measurement.
    diagnostics["stage"] = "compare_nearest_vertices"
    new_to_old = cKDTree(reference.vertices).query(exported.vertices)[0]
    old_to_new = cKDTree(exported.vertices).query(reference.vertices)[0]
    diagnostics.update({
        "maximum_new_to_original_nearest_vertex_distance": float(new_to_old.max()),
        "maximum_original_to_new_nearest_vertex_distance": float(old_to_new.max()),
        "nearest_vertex_distance_limit": validation["max_nearest_vertex_distance"],
    })
    if max(new_to_old.max(), old_to_new.max()) > validation["max_nearest_vertex_distance"]:
        raise RuntimeError(f"{part}: local-edit distance {max(new_to_old.max(), old_to_new.max()):.6g} exceeded the review threshold {validation['max_nearest_vertex_distance']} ({reference_label})")
    maximum_edge_length = float(exported.edges_unique_length.max())
    diagnostics["stage"] = "compare_surface_changes"
    diagnostics["sampled_surface_changes"] = {}
    surface_changes = sampled_surface_changes(
        reference, exported, validation["max_sampled_surface_distance"], diagnostics["sampled_surface_changes"]
    )
    diagnostics["stage"] = "protected_channels"
    diagnostics["channel_checks"] = validate_channels(original, exported, protected_channels or [])
    diagnostics["stage"] = "bambu_import_check" if validation["bambu_cli"] else "complete"
    native = validate_with_bambu(validation["bambu_cli"], payload, len(exported.faces),
                                after["face_components"] if preservation_audit["enabled"] else 1,
                                validation.get("bambu_timeout_seconds", 60)) if validation["bambu_cli"] else None
    result = {**diagnostics,
        "source": str(source),
        "source_sha256": hashlib.sha256(data).hexdigest(),
        "output_sha256": hashlib.sha256(payload).hexdigest(),
        "before": before, "after": after,
        "geometry_reference": reference_label, "comparison_reference": diagnostics["comparison_reference"],
        "cavity_removal": cavity_audit,
        "cavity_preservation": preservation_audit,
        "initial_boundary_loops_in_repair_engine": initial_boundaries,
        "small_boundary_loops_filled": holes_filled,
        "residual_boundaries_checked_before_cleaning": residual_boundary_details,
        "maximum_output_edge_length": maximum_edge_length,
        "sampled_surface_changes": surface_changes,
        "bambu_import_validation": native,
        "maximum_bounding_box_coordinate_change": bounds_delta,
        "maximum_new_to_original_nearest_vertex_distance": float(new_to_old.max()),
        "maximum_original_to_new_nearest_vertex_distance": float(old_to_new.max()),
        "seconds": round(time.monotonic() - started, 2),
    }
    return payload, result


class ConfigError(ValueError):
    pass


class UniqueKeyLoader(yaml.SafeLoader):
    pass


def unique_mapping(loader, node, deep=False):
    loader.flatten_mapping(node)
    mapping = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node, deep=deep)
        if not isinstance(key, str):
            raise ConfigError("YAML mapping keys must be strings")
        if key in mapping:
            raise ConfigError(f"Duplicate YAML key: {key}")
        mapping[key] = loader.construct_object(value_node, deep=deep)
    return mapping


UniqueKeyLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, unique_mapping)


def check_keys(value, allowed, location):
    if not isinstance(value, dict):
        raise ConfigError(f"{location} must be a mapping")
    unknown = set(value) - set(allowed)
    if unknown:
        raise ConfigError(f"Unknown keys in {location}: {', '.join(sorted(unknown))}")


def number(value, label, integer=False, positive=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ConfigError(f"{label} must be a finite number")
    if integer and not isinstance(value, int):
        raise ConfigError(f"{label} must be an integer")
    if value < 0 or (positive and value == 0):
        raise ConfigError(f"{label} must be {'positive' if positive else 'nonnegative'}")


def resolve_path(base, value, label):
    if not isinstance(value, str) or not value.strip():
        raise ConfigError(f"{label} must be a nonempty path string")
    path = Path(value).expanduser()
    return (path if path.is_absolute() else base / path).resolve()


def discover_bambu():
    override = os.environ.get("BAMBU_STUDIO_CLI")
    candidates = [Path(override).expanduser()] if override else []
    candidates += [Path("/Applications/BambuStudio.app/Contents/MacOS/BambuStudio"),
                   Path.home() / "Applications/BambuStudio.app/Contents/MacOS/BambuStudio"]
    for base in (os.environ.get("ProgramFiles"), os.environ.get("LOCALAPPDATA")):
        if base:
            candidates.append(Path(base) / "Bambu Studio/bambu-studio.exe")
    for name in ("bambu-studio", "BambuStudio", "bambu-studio.exe"):
        found = shutil.which(name)
        if found:
            candidates.append(Path(found))
    return next((p.resolve() for p in candidates if p.is_file() and os.access(p, os.X_OK)), None)


def validate_channel_config(checks):
    if not isinstance(checks, list):
        raise ConfigError("protected_channels must be a list")
    names = set()
    def vector(value, label):
        if (not isinstance(value, list) or len(value) != 3 or
                any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in value)):
            raise ConfigError(f"{label} must contain three finite coordinates")
    for check in checks:
        check_keys(check, {"name", "origins", "direction", "minimum_open_rays"}, "protected_channels entry")
        name = check.get("name")
        if not isinstance(name, str) or not name.strip() or name in names:
            raise ConfigError("Each protected channel needs a unique nonempty name")
        names.add(name)
        origins = check.get("origins")
        if not isinstance(origins, list) or not origins:
            raise ConfigError("protected channel origins must be a nonempty list of coordinates")
        for origin in origins:
            vector(origin, "origin")
        vector(check.get("direction"), "direction")
        length = float(np.linalg.norm(check["direction"]))
        if not math.isfinite(length) or length == 0:
            raise ConfigError("protected channel direction must have a finite nonzero length")
        minimum = check.get("minimum_open_rays", 1)
        number(minimum, "minimum_open_rays", integer=True, positive=True)
        if minimum > len(origins):
            raise ConfigError("minimum_open_rays exceeds the supplied ray count")
    return checks


def preflight(config):
    """Fail before creating a run when a selected backend is unavailable."""
    if config["repair"]["preserve_cavities"]:
        for name in ("pymeshfix_cavity", "manifold3d", "networkx"):
            try:
                importlib.import_module(name)
            except ImportError as error:
                raise ConfigError(f"Cavity mode needs {name}. Run setup_pipeline.py to install the bundled backend.") from error


def load_config(path):
    path = Path(path).resolve()
    text = path.read_text(encoding="utf-8-sig")
    config = yaml.load(text, Loader=UniqueKeyLoader)
    check_keys(config, {"schema_version", "inputs", "output_directory", "repair", "validation", "cache_directory", "coordinate_units"}, "config")
    if type(config.get("schema_version")) is not int or config["schema_version"] != 1:
        raise ConfigError("schema_version must be 1")
    output = resolve_path(path.parent, config.get("output_directory"), "output_directory")
    cache = config.get("cache_directory")
    cache = resolve_path(path.parent, cache, "cache_directory") if cache is not None else None
    units = config.get("coordinate_units", "unspecified")
    if not isinstance(units, str) or not units.strip():
        raise ConfigError("coordinate_units must be a nonempty label; it never changes scale")
    repair = config.get("repair", {})
    validation = config.get("validation", {})
    check_keys(repair, DEFAULT_REPAIR, "repair")
    check_keys(validation, DEFAULT_VALIDATION, "validation")
    repair = DEFAULT_REPAIR | repair
    validation = DEFAULT_VALIDATION | validation
    if repair["backend"] != "meshfix":
        raise ConfigError("Supported repair backend: meshfix")
    if type(repair["exterior_only"]) is not bool:
        raise ConfigError("repair.exterior_only must be true or false")
    if type(repair["preserve_cavities"]) is not bool:
        raise ConfigError("repair.preserve_cavities must be true or false")
    if repair["exterior_only"] and repair["preserve_cavities"]:
        raise ConfigError("exterior_only and preserve_cavities are mutually exclusive")
    for key in ("fill_holes_max_edges", "clean_max_iterations", "clean_inner_loops"):
        number(repair[key], f"repair.{key}", integer=True, positive=True)
    number(repair["max_residual_boundary_diagonal"], "repair.max_residual_boundary_diagonal", positive=True)
    number(repair['micro_fragment_max_volume'],'repair.micro_fragment_max_volume')
    number(repair['contact_opening_radius'],'repair.contact_opening_radius')
    for key in ("bounds_tolerance", "max_nearest_vertex_distance", "max_sampled_surface_distance"):
        number(validation[key], f"validation.{key}")
    number(validation['bambu_timeout_seconds'], 'validation.bambu_timeout_seconds', positive=True)
    if validation["bambu_cli"] is not None:
        native = discover_bambu() if validation["bambu_cli"] == "auto" else resolve_path(path.parent, validation["bambu_cli"], "validation.bambu_cli")
        if native is None or not native.is_file() or not os.access(native, os.X_OK):
            raise ConfigError("Bambu executable not found or not executable. Set bambu_cli to its path, set BAMBU_STUDIO_CLI, or explicitly use null to skip native import.")
        validation["bambu_cli"] = str(native)

    entries = config.get("inputs")
    if not isinstance(entries, list) or not entries:
        raise ConfigError("inputs must be a nonempty list")
    jobs, names, sources = [], set(), set()
    for entry in entries:
        if isinstance(entry, str):
            entry = {"path": entry}
        check_keys(entry, {"path", "name", "chains", "color", "filament", "protected_channels"}, "inputs entry")
        channels = validate_channel_config(entry.get("protected_channels", []))
        pattern = resolve_path(path.parent, entry.get("path"), "inputs.path")
        matches = [pattern] if pattern.is_file() else sorted(Path(item).resolve() for item in glob.glob(str(pattern), recursive=True))
        if not matches:
            raise ConfigError(f"No input matches: {pattern}")
        if "name" in entry and len(matches) != 1:
            raise ConfigError("A custom name requires exactly one matching file")
        color = entry.get("color")
        if color is not None and (not isinstance(color, str) or not re.fullmatch(r"#[0-9a-fA-F]{6}", color)):
            raise ConfigError("color must be a quoted #RRGGBB string")
        filament = entry.get("filament")
        if filament is not None:
            number(filament, "filament", integer=True, positive=True)
        chains = entry.get("chains", [])
        if not isinstance(chains, list) or any(not isinstance(item, str) or not item for item in chains):
            raise ConfigError("chains must be a list of nonempty strings")
        for source in matches:
            if not source.is_file() or source.suffix.lower() != ".stl":
                raise ConfigError(f"Input is not an STL file: {source}")
            if source.is_relative_to(output):
                raise ConfigError("Inputs must be outside output_directory to avoid reprocessing outputs")
            if cache is not None and source.is_relative_to(cache):
                raise ConfigError("Inputs must be outside cache_directory")
            name = entry.get("name", source.stem.removesuffix("_raw"))
            if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", name):
                raise ConfigError(f"Invalid output name: {name!r}")
            if name.casefold() in names or source in sources:
                raise ConfigError(f"Duplicate input or output name: {source}")
            names.add(name.casefold()); sources.add(source)
            jobs.append({"source": source, "name": name, "chains": chains, "color": color, "filament": filament,
                         "protected_channels": channels})
    return {"path": path, "text": text, "output": output, "cache": cache, "coordinate_units": units,
            "repair": repair, "validation": validation, "jobs": jobs}


def atomic_bytes(path, data):
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=path.name + ".", suffix=".tmp", delete=False) as handle:
            temporary = Path(handle.name)
            handle.write(data)
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def write_json(path, value):
    atomic_bytes(path, (json.dumps(value, indent=2, allow_nan=False) + "\n").encode("utf-8"))


def run_batch(config):
    preflight(config)
    now = datetime.now(timezone.utc)
    run_directory = config["output"] / now.strftime("run-%Y%m%d-%H%M%S-%f")
    run_directory.mkdir(parents=True, exist_ok=False)
    (run_directory / "config.yaml").write_text(config["text"], encoding="utf-8")
    report = {
        "pipeline_version": VERSION, "started_at": now.isoformat(),
        "config_file": str(config["path"]), "run_directory": str(run_directory),
        "repair": config["repair"], "validation": config["validation"],
        "software": software_report(), "coordinate_units": config.get("coordinate_units", "unspecified"),
        "status": "running", "cache_directory": str(config["cache"]) if config.get("cache") else None,
        "limits": "All distance limits use input STL coordinate units. Surface deviation is sampled, not a Hausdorff bound. One connected closed shell is required by default. preserve_cavities permits verified enclosed, inward-facing cavity walls; all source geometry remains the comparison reference. exterior_only instead removes verified enclosed walls. Inter-part overlaps, slicing, filament compatibility and physical printing require review. STL files do not contain color assignments.",
        "jobs": [],
    }
    write_json(run_directory / "report.json", report)
    interrupted = False
    for job in config["jobs"]:
        metadata = {key: job[key] for key in ("name", "chains", "color", "filament")}
        print(f"Processing {job['source'].name} ...", flush=True)
        target = run_directory / f"{job['name']}_repaired.stl"
        result = {"source": str(job["source"]), "metadata": metadata,
                  "requested_channel_checks": job.get("protected_channels", [])}
        try:
            payload, details = repair_mesh(job["source"], config["repair"], config["validation"], result,
                                          run_directory/'diagnostics'/job['name'], config.get('cache'), job.get('protected_channels'))
            temporary = target.with_suffix(".stl.tmp")
            temporary.write_bytes(payload)
            if hashlib.sha256(temporary.read_bytes()).hexdigest() != details["output_sha256"]:
                raise RuntimeError("Written STL differs from validated bytes")
            temporary.replace(target)
            result |= details | {"status": "passed", "stage": "complete", "output": str(target)}
            print(f"  PASS: {details['after']['faces']:,} triangles; closed, consistently oriented; {details['seconds']} s", flush=True)
        except KeyboardInterrupt:
            result |= {"status": "interrupted", "error": "Interrupted by user"}
            interrupted = True
        except Exception as error:
            result |= {"status": "failed", "error": f"{type(error).__name__}: {error}"}
            print(f"  FAIL: {result['error']}", file=sys.stderr, flush=True)
        finally:
            target.with_suffix(".stl.tmp").unlink(missing_ok=True)
        report["jobs"].append(result)
        write_json(run_directory / f"{job['name']}_report.json", result)
        write_json(run_directory / "report.json", report)
        if interrupted:
            break
    passed = [job for job in report["jobs"] if job["status"] == "passed"]
    report["finished_at"] = datetime.now(timezone.utc).isoformat()
    report["status"] = "interrupted" if interrupted else ("complete" if len(passed) == len(config["jobs"]) else "failed")
    report["summary"] = {
        "configured": len(config["jobs"]), "processed": len(report["jobs"]),
        "passed": len(passed), "failed": sum(job["status"] == "failed" for job in report["jobs"]),
        "interrupted": interrupted,
    }
    write_json(run_directory / "report.json", report)
    write_json(run_directory / "parts_manifest.json", {
        "note": "Use a common scale factor to preserve relative dimensions. Print as separate components or import together as a multipart object as appropriate. This manifest records labels; it is not an automatic slicer import format.",
        "complete_batch": len(passed) == len(config["jobs"]),
        "parts": [{"file": Path(job["output"]).name, **job["metadata"]} for job in passed],
    })
    lines = ["# Mesh repair run", "", f"Passed: {len(passed)}/{len(config['jobs'])}.", "", "| Mesh | Result | Open edges after | Notes |", "| --- | --- | --- | --- |"]
    for job in report["jobs"]:
        notes = "Checks passed; review interfaces and sliced layers." if job["status"] == "passed" else job.get("error", "")
        if job["status"] == "passed" and job.get("cavity_removal", {}).get("removed_shells", 0):
            notes = f"Removed {job['cavity_removal']['removed_shells']} enclosed cavity shells. " + notes
        if job["status"] == "passed" and job.get("cavity_preservation", {}).get("enabled"):
            notes = f"Preserved {job['cavity_preservation']['preserved_inner_shells']} enclosed cavity shells. " + notes
        notes = notes.replace("|", "/").replace("\n", " ")
        lines.append(f"| {job['metadata']['name']} | {job['status']} | {job.get('after', {}).get('boundary_edges', '—')} | {notes} |")
    lines += ["", "Source meshes were retained. See report.json for measurements and parts_manifest.json for color/chain assignments.", "", report["limits"], ""]
    (run_directory / "SUMMARY.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"\nReport: {run_directory / 'SUMMARY.md'}", flush=True)
    return (130 if interrupted else (0 if len(passed) == len(config["jobs"]) else 1)), run_directory


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", action="version", version=VERSION)
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("mesh_pipeline.yaml"))
    parser.add_argument("--dry-run", action="store_true", help="Validate YAML and list inputs without repairing or writing outputs")
    parser.add_argument("--doctor", action="store_true", help="Check installed backends and show environment information; no mesh changes")
    parser.add_argument("--cache-dir", type=Path, help="Optional local repair cache; CLI path is relative to the working directory")
    args = parser.parse_args(argv)
    if args.doctor:
        data = dict(software_report())
        try:
            preflight({"repair": {"preserve_cavities": True}})
            data["cavity_backend_available"] = True
        except ConfigError as error:
            data["cavity_backend_available"] = False
            data["error"] = str(error)
        data["bambu_auto_available"] = discover_bambu() is not None
        print(json.dumps(data, indent=2))
        return 0 if data["cavity_backend_available"] else 2
    try:
        config = load_config(args.config)
        if args.cache_dir:
            config['cache'] = args.cache_dir.expanduser().resolve()
            if any(job['source'].is_relative_to(config['cache']) for job in config['jobs']):
                raise ConfigError("Inputs must be outside cache_directory")
        preflight(config)
    except (ConfigError, yaml.YAMLError, OSError, ValueError) as error:
        print(f"Configuration error: {error}", file=sys.stderr)
        return 2
    if args.dry_run:
        print(f"Configuration valid. {len(config['jobs'])} inputs; output root: {config['output']}")
        for job in config["jobs"]:
            print(f"  {job['source']} -> {job['name']}_repaired.stl")
        return 0
    try:
        return run_batch(config)[0]
    except OSError as error:
        print(f"Output error: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
