from types import SimpleNamespace

import numpy as np
import pytest

from lbmca.synth.blender_two_face_doorways import _check_render_calibration, _load_render_calibration
from lbmca.synth.doorway_mask_validation import (
    compare_masks, compare_rgb_aperture, reference_exit_depth, reference_opening_depth, summarize_frames,
)
from lbmca.synth.house_tour_doorways import (
    DoorwayFaces, doorway_exit_distances, doorway_opening_distances, doorway_pixel_bounds,
)


PORTAL = DoorwayFaces("0-1", (0, 1), (3., 0.), (1., 0.),
                      ((-.1, -.5, .5, 0., 2.), (.2, -.5, .5, 0., 2.)))


def _depths(eye, rays, portal=PORTAL, near=.03, far=30):
    eye = np.asarray(eye)
    rays = np.asarray(rays, dtype=float)
    rays /= np.linalg.norm(rays, axis=1, keepdims=True)
    start, end = (np.full(len(rays), d) for d in (near, far))
    return (
        doorway_exit_distances(portal, eye, rays, start, end),
        reference_exit_depth(eye, rays, start, end, portal.corners()),
    )


@pytest.mark.parametrize(("eye", "rays", "expected"), [
    ((0, 0, 1), [(1, 0, 0), (1, .17, 0), (1, 0, -.5), (0, 1, 0)], [1, 0, 0, 0]),
    ((6, 0, 1), [(-1, 0, 0), (-1, -.17, 0), (1, 0, 0)], [1, 0, 0]),
    ((3, 0, 1), [(1, 0, 0), (-1, 0, 0), (0, 1, 0)], [1, 1, 0]),
    ((3, .71, 1), [(1, -3, 0), (-1, 3, 0)], [0, 0]),
    ((3.3, 0, 1), [(1, 0, 0), (-1, 0, 0)], [0, 1]),
])
def test_ray_traversal(eye, rays, expected):
    for depths in _depths(eye, rays):
        np.testing.assert_array_equal(np.isfinite(depths), expected)


@pytest.mark.parametrize(("eye", "rays", "near", "far", "expected"), [
    ((0, 0, 1), [(1, .17, 0), (1, .174, 0), (1, 0, -.34), (0, 1, 0)], .03, 30, [1, 0, 1, 0]),
    ((6, 0, 1), [(-1, .174, 0), (-1, .18, 0), (1, 0, 0)], .03, 30, [1, 0, 0]),
    ((3, 0, 1), [(1, 0, 0), (-1, 0, 0), (0, 1, 0)], .03, 30, [1, 1, 0]),
    ((2.88, 0, 1), [(1, 0, 0), (-1, 0, 0)], .03, 30, [1, 0]),
    ((2.88, .53, 1), [(1, -.4, 0)], .03, 30, [0]),
    ((2.88, 0, 1), [(1, 0, 0)], .33, 30, [0]),
    ((0, 0, 1), [(1, 0, 0)], .03, 2.85, [0]),
])
def test_flush_uses_camera_side_or_visible_throat_exit(eye, rays, near, far, expected):
    eye = np.asarray(eye)
    rays = np.asarray(rays, dtype=float)
    rays /= np.linalg.norm(rays, axis=1, keepdims=True)
    start, end = (np.full(len(rays), d) for d in (near, far))
    actual = doorway_opening_distances(PORTAL, eye, rays, start, end)
    oracle = reference_opening_depth(eye, rays, start, end, PORTAL.corners())
    np.testing.assert_array_equal(np.isfinite(actual), expected)
    np.testing.assert_allclose(actual, oracle)


def test_flush_never_demands_clearance_past_first_wall_face():
    rays = np.array([[1., .17, 0.]])
    rays /= np.linalg.norm(rays, axis=1, keepdims=True)
    eye, start, end = np.array([0., 0., 1.]), np.array([.03]), np.array([3.])
    np.testing.assert_allclose(doorway_opening_distances(PORTAL, eye, rays, start, end), [2.9 / rays[0, 0]])
    assert np.isnan(doorway_exit_distances(PORTAL, eye, rays, start, np.array([30.]))).all()


def test_rgb_core_detects_far_jamb_gap_and_wall_spill():
    polygon = [[20, 10], [50, 10], [50, 45], [20, 45]]
    mouth = np.zeros((60, 80), dtype=bool)
    mouth[10:45, 20:50] = True
    result = compare_rgb_aperture(mouth, polygon, 2)
    assert result == {"traced_coverage": 1., "core_coverage": 1., "local_spill_rate": 0.}
    mouth[10:45, 44:50] = False
    mouth[10:45, 16:20] = True
    result = compare_rgb_aperture(mouth, polygon, 2)
    assert result["core_coverage"] < .99
    assert result["local_spill_rate"] > .01


def test_rgb_camera_calibration_validates_coverage_and_original_field_of_view(tmp_path):
    size = 640, 360
    k = np.array([[160., 0, 320.], [0, 160., 180.], [0, 0, 1.]])
    path = tmp_path / "f0001_0002" / "Camera" / "camera.npz"
    path.parent.mkdir(parents=True)
    np.savez(path, K=np.stack([k, k]), T=np.stack([np.eye(4)] * 2), HW=np.stack([size[::-1]] * 2))
    calibration = _load_render_calibration(tmp_path, 2, size)

    def rays(x, y, focal=160.):
        cv = np.column_stack(((x + .5 - 320) / focal, (y + .5 - 180) / focal, np.ones_like(x)))
        return cv / np.linalg.norm(cv, axis=1, keepdims=True), None, None

    camera = SimpleNamespace(width=size[0], height=size[1], origin=np.zeros(3), rays=rays)
    _check_render_calibration(camera, calibration, 1)
    camera.rays = lambda x, y: rays(x, y, focal=160. * 32 / 36)
    with pytest.raises(ValueError, match="disagrees with exported RGB calibration"):
        _check_render_calibration(camera, calibration, 1)
    with pytest.raises(ValueError, match="Incomplete"):
        _load_render_calibration(tmp_path, 3, size)
    with pytest.raises(ValueError, match="Invalid RGB calibration shard"):
        _load_render_calibration(tmp_path, 2, (320, 180))


def test_graze_and_offset_mouths():
    portal = DoorwayFaces("0-1", (0, 1), (3., 0.), (1., 0.),
                          ((-.1, -.5, .5, 0., 2.), (.2, .15, .55, .1, 1.8)))
    for depths in _depths((0, 0, 1), [(1, 0, 0), (1, .1, 0), (1, .3, 0)], portal):
        np.testing.assert_array_equal(np.isfinite(depths), [0, 1, 0])
    assert not np.isfinite(_depths((0, .5, 1), [(1, 0, 0)])[0][0])
    for depths in _depths((0, 0, 1), [(1, 0, 0)], far=3.19):
        assert not np.isfinite(depths).any()


def test_known_pixel_rectangle_not_box_silhouette():
    yy, xx = np.indices((81, 81))
    u, v = (xx - 40).ravel() / 64., (yy - 40).ravel() / 64.
    # At X=3.2, a 1m wide × 2m tall opening subtends 20 × 40 pixels.
    # The exact boundary is not painted by the production implementation.
    expected = (np.abs(u) < .5 / 3.2 - 1e-8) & (np.abs(v) < 1 / 3.2 - 1e-8)
    depth, reference = _depths((0, 0, 1), np.stack((np.ones_like(u), u, v), axis=1))
    np.testing.assert_array_equal(np.isfinite(depth), expected)
    non_edge = (np.abs(np.abs(u) - .5 / 3.2) > 1e-8) & (np.abs(np.abs(v) - 1 / 3.2) > 1e-8)
    np.testing.assert_array_equal(np.isfinite(reference)[non_edge], expected[non_edge])


def test_image_clip_preserves_partial_aperture():
    # Orthogonal homogeneous test: one face outside the image, the other cropped.
    corners = np.array([[[.5, -.5, 0], [1.5, -.5, 0], [1.5, .5, 0], [.5, .5, 0]],
                        [[1.1, -.5, .1], [1.5, -.5, .1], [1.5, .5, .1], [1.1, .5, .1]]])
    assert doorway_pixel_bounds(corners, np.eye(4), 80, 80) == (60, 20, 80, 60)
    corners[:, :, 0] += 2
    assert doorway_pixel_bounds(corners, np.eye(4), 80, 80) is None


def test_dense_scores_reject_lattice_shift_and_transient_blob():
    truth = np.zeros((80, 80), dtype=bool)
    truth[20:60, 25:55] = True
    lattice = np.zeros_like(truth)
    lattice[::8, ::8] = truth[::8, ::8]
    spill = truth.copy()
    spill[4:14, 5:18] = True
    perfect = dict(frame=1, **compare_masks(truth, truth))
    assert summarize_frames([perfect])["passed"]
    for bad in (lattice, np.roll(truth, 2, axis=1), spill):
        assert not summarize_frames([perfect, dict(frame=2, **compare_masks(bad, truth))])["passed"]
    empty = compare_masks(~truth & truth, ~truth & truth)
    assert empty["iou"] is None and empty["fn_rate"] is None


def test_unverified_geometry_cannot_be_constructed():
    with pytest.raises(ValueError):
        DoorwayFaces("same", (1, 1), PORTAL.xy, PORTAL.normal_xy, PORTAL.faces)
