"""FBX motion qualification, bounded two-bone IK and Blender keyframe baking."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Vector

from lbmca.synth.actor_transitions import (
    FootFrame,
    MotionRejected,
    phase_ranges,
    plan_feet,
    smooth,
)
from lbmca.synth.mixamo_actor import import_fbx_on_scene_clock, mesh_world_pts, mute_non_rotation


@dataclass
class Clip:
    id: str
    root: np.ndarray
    contact: np.ndarray
    pose: list
    frame_range: tuple[float, float]
    walk_strike: tuple[int, int] | None = None
    heading: np.ndarray | None = None
    root_scale: float = 1.0

    def metadata(self):
        steps = np.linalg.norm(np.diff(self.root[:, :2], axis=0), axis=1)
        return {
            "id": self.id,
            "source_frames": list(self.frame_range),
            "root_path_m": float(steps.sum()),
            "root_net_m": float(np.linalg.norm(self.root[-1, :2] - self.root[0, :2])),
            "contact_frames": (self.contact >= 0).sum(axis=0).tolist(),
            "walk_strike_frames": self.walk_strike,
            "native_turn_deg": math.degrees(float(self.heading[-1])) if self.heading is not None else None,
            "root_scale": self.root_scale,
        }


def _named(arm, suffix):
    hint = suffix.lower()
    bone = next((b for b in arm.pose.bones if b.name.lower().endswith(hint)), None)
    if bone is None:
        raise MotionRejected(f"rig_missing_{suffix}")
    return bone


def _bones(arm):
    hips = _named(arm, "Hips")
    legs = []
    for side in ("Left", "Right"):
        upper, lower, foot, toe = (
            _named(arm, side + name) for name in ("UpLeg", "Leg", "Foot", "ToeBase")
        )
        if lower.parent != upper or foot.parent != lower or toe.parent != foot:
            raise MotionRejected("rig_unsupported_leg_hierarchy")
        legs.append((upper, lower, foot, toe))
    return hips, legs


def _contact_markers(arm, legs, ground):
    """Local heel/toe sole proxies from the skin's neutral foot geometry."""
    local = []
    for _upper, _lower, foot, toe in legs:
        matrix = arm.matrix_world @ foot.matrix
        ankle, front = matrix.translation, arm.matrix_world @ toe.head
        heel = ankle + (ankle - front) * 0.22
        heel.z = front.z = ground + 0.008
        inv = matrix.inverted()
        local.append((inv @ heel, inv @ front))
    return local


def _rest_leg_length(arm, legs):
    return float(np.mean([
        sum((arm.matrix_world.to_3x3() @ (b.bone.head_local - a.bone.head_local)).length
            for a, b in zip(leg[:2], leg[1:3]))
        for leg in legs
    ]))


def _runs(mask, minimum=3):
    start = None
    for i, on in enumerate([*mask, False]):
        if on and start is None:
            start = i
        elif not on and start is not None:
            if i - start >= minimum:
                yield start, i
            start = None


def _measure_contacts(markers, fps, *, in_place_speed=None):
    """Stationary, near-floor marker windows; switch marker to allow toe pivots."""
    marker = np.array(markers)
    on_ground = marker[..., 2] <= np.quantile(marker[..., 2], 0.12, axis=0) + 0.044
    vel = np.gradient(marker, axis=0) * fps
    if in_place_speed is not None:
        vel[..., :2] += np.asarray(in_place_speed)
    rate = np.linalg.norm(vel, axis=-1)
    measured = np.full(marker.shape[:2], -1, dtype=int)
    for side in range(2):
        mask = on_ground[:, side] & (rate[:, side] <= (0.50 if in_place_speed is not None else 0.38))
        # Select the longest supported marker first, retaining a pivot for its run.
        windows = []
        for pivot in range(2):
            for lo, hi in _runs(mask[:, pivot]):
                if in_place_speed is not None:
                    windows.append((lo, hi, pivot))
                    continue
                # Exclude gradual slips, but let a later stationary stretch
                # within the same low-velocity interval become a contact.
                for start in range(lo, hi - 2):
                    drift = np.linalg.norm(marker[start:hi, side, pivot] -
                                           marker[start, side, pivot], axis=1)
                    moved = np.flatnonzero(drift > 0.038)
                    stop = hi if len(moved) == 0 else start + int(moved[0])
                    if stop - start >= 3:
                        windows.append((start, stop, pivot))
        windows.sort(key=lambda row: (-(row[1] - row[0]), row[0], row[2]))
        for lo, hi, pivot in windows:
            # A run cannot be silently re-anchored while still marked stance.
            sl = measured[max(0, lo - 1):hi + 1, side]
            if not np.any(sl == pivot) and np.all(measured[lo:hi, side] < 0):
                measured[lo:hi, side] = pivot
    return measured


def _pose(arm):
    return [b.matrix_basis.to_quaternion() for b in arm.pose.bones]


def _pose_delta(a, b):
    return max(2.0 * math.acos(min(1.0, abs(x.dot(y)))) for x, y in zip(a, b))


def sample_clip(target, path, scale, fps, *, role, clip_id=None, facing_offset=0.0):
    """Measure raw source root/contacts before muting offsets on the retarget.

    Do not guess root travel from a clip name or reintroduce incompatible FBX
    local translation on the target. Sampling is at the import/render FPS.
    """
    scene = bpy.context.scene
    frame = scene.frame_current
    anim = target.animation_data_create()
    original, use_nla = anim.action, anim.use_nla
    before_objects, before_actions = set(bpy.data.objects), set(bpy.data.actions)
    try:
        import_fbx_on_scene_clock(
            filepath=str(path), use_anim=True, ignore_leaf_bones=True,
            automatic_bone_orientation=False, global_scale=float(scale),
        )
        source = next((o for o in bpy.data.objects if o not in before_objects and o.type == "ARMATURE"), None)
        if source is None or not source.animation_data or not source.animation_data.action:
            raise MotionRejected("clip_missing_animated_rig")
        source_action = source.animation_data.action
        hips, legs = _bones(source)
        _hips, target_legs = _bones(target)
        ratio = _rest_leg_length(target, target_legs) / max(1e-6, _rest_leg_length(source, legs))
        if not 0.45 <= ratio <= 3.2:
            raise MotionRejected(f"clip_retarget_leg_scale_{ratio:.3f}_unsupported")
        f0, f1 = (float(f) for f in source_action.frame_range)
        count = int(round(f1 - f0)) + 1
        if count < max(10, round(fps * 0.40)) or count > round(14 * fps):
            raise MotionRejected("clip_duration_outside_budget")
        # Action channels must address this target skeleton. Don't silently bake
        # a standing bind pose if the paths/rig differ.
        source_names = {b.name for b in source.pose.bones}
        target_names = {b.name for b in target.pose.bones}
        required = {hips.name, *(b.name for leg in legs for b in leg[:3])}
        if not required <= source_names & target_names:
            raise MotionRejected("clip_rig_incompatible")

        source_pose_position = source.data.pose_position
        source.data.pose_position = "REST"
        bpy.context.view_layer.update()
        toe_z = min((source.matrix_world @ leg[-1].head).z for leg in legs)
        # Unskinned FBXs have no soles; a toe-relative proxy is adequate for
        # detection. The target solve uses the target skin's measured floor.
        markers = _contact_markers(source, legs, toe_z - 0.027)
        source.data.pose_position = source_pose_position

        roots, feet, headings = [], [], []
        for i in range(count):
            t = f0 + i * (f1 - f0) / (count - 1)
            scene.frame_set(math.floor(t), subframe=t % 1)
            bpy.context.view_layer.update()
            roots.append(tuple(source.matrix_world @ hips.head))
            lateral = source.matrix_world.to_3x3() @ (legs[0][0].head - legs[1][0].head)
            headings.append(math.atan2(lateral.y, lateral.x))
            feet.append([[tuple(source.matrix_world @ leg[2].matrix @ p) for p in markers[j]]
                         for j, leg in enumerate(legs)])
        roots = np.asarray(roots)
        roots -= roots[0].copy()
        headings = np.unwrap(headings)
        if role == "translating_emote":
            raw_turn_rate = math.degrees(float(max(abs(np.diff(headings)))) * fps)
            if raw_turn_rate > 410:
                raise MotionRejected(f"emote_body_turn_rate_{raw_turn_rate:.1f}deg_s_unsupported")
            # Hips contain fast pose accents, not just ground heading. Put
            # only the low-frequency orientation on the root; the residual
            # stays on the hips so the animated gesture is preserved.
            heading_kernel = np.array([1.0, 4.0, 6.0, 4.0, 1.0]) / 16.0
            for _ in range(3):
                headings = np.convolve(np.pad(headings, (2, 2), mode="edge"),
                                       heading_kernel, mode="valid")
            max_heading_step = math.radians(155) / fps
            for i in range(1, count):
                headings[i] = np.clip(headings[i], headings[i - 1] - max_heading_step,
                                      headings[i - 1] + max_heading_step)
        headings -= headings[0]
        walking = role == "walker"
        net = float(np.linalg.norm(roots[-1, :2]))
        estimate = None
        if walking and net < 0.3:
            # Estimate the in-place clip's gait rate from backward travel of
            # its near-floor markers, instead of treating all low feet as stance.
            f = np.asarray(feet)
            low = f[..., 2] < np.quantile(f[..., 2], 0.30, axis=0)
            travel = np.array((-math.sin(facing_offset), -math.cos(facing_offset)))
            projection = np.gradient(f[..., :2], axis=0) @ travel * fps
            candidates = -projection[low & (projection < -0.22)]
            if len(candidates):
                estimate = travel * float(np.median(candidates))
        contacts = _measure_contacts(feet, fps, in_place_speed=estimate)
        if min((contacts >= 0).sum(axis=0)) < max(3, round(fps * 0.12)):
            raise MotionRejected("clip_insufficient_measured_contacts")
        if role == "translating_emote":
            roots *= ratio
            if net * ratio < 0.38:
                raise MotionRejected("clip_root_not_translating")
            step = np.linalg.norm(np.diff(roots, axis=0), axis=1)
            if max(step) * fps > 2.8:
                raise MotionRejected("emote_root_speed_unsupported")
            if np.ptp(roots[:, 2]) > 0.31:
                raise MotionRejected("emote_vertical_travel_unsupported")
            # The pose may finish on the toe, but it must have a planted side
            # and have braked before appending a planned turn.
            exit_i = next((i for i in range(count - 1, max(4, count - round(0.58 * fps)), -1)
                           if np.any(contacts[i] >= 0) and np.mean(step[i - 3:i]) * fps <= 0.80), None)
            if exit_i is None:
                raise MotionRejected("emote_no_braked_contact_exit")
            native_last = exit_i + 1
        else:
            native_last = count
        if role == "transition":
            turn = abs(math.degrees(float(headings[-1])))
            if not 50 <= turn <= 200 or np.max(np.linalg.norm(roots[:, :2], axis=1)) > 1.2:
                raise MotionRejected("transition_angle_or_travel_unsupported")

        owned = source_action.copy()
        mute_non_rotation(owned)
        anim.use_nla = False
        anim.action = owned
        poses = []
        for i in range(count):
            t = f0 + i * (f1 - f0) / (count - 1)
            scene.frame_set(math.floor(t), subframe=t % 1)
            bpy.context.view_layer.update()
            poses.append(_pose(target))
        strikes = None
        if walking:
            # Find a complete contact-to-same-contact cycle with a matching
            # skeletal seam. Some rolling exports start/end mid-cycle.
            starts = [[lo for lo, _ in _runs(contacts[:, side] >= 0)] for side in range(2)]
            choices = []
            for a in starts[0]:
                for b in starts[0]:
                    middle = [v for v in starts[1] if a < v < b]
                    if not middle or not round(fps * 0.42) <= b - a <= round(fps * 1.65):
                        continue
                    gap = _pose_delta(poses[a], poses[b])
                    # Heel/toe transitions sometimes move "strike" by a few
                    # frames. Prefer the least pose-discontinuous pair.
                    choices.append((gap, a, middle[0], b))
            # Single native cycle with one contact run per side: use endpoints
            # only if the exported action itself is demonstrably cyclic.
            if starts[0] and starts[1] and _pose_delta(poses[0], poses[-1]) < 0.60:
                choices.append((_pose_delta(poses[0], poses[-1]), 0,
                                next((v for v in starts[1] if v > 0), count // 2), count - 1))
            if not choices or min(choices)[0] > 0.95:
                raise MotionRejected("walker_no_supported_gait_cycle")
            _, a, middle, b = min(choices)
            poses = poses[a:b + 1]
            roots = roots[a:b + 1]
            contacts = contacts[a:b + 1]
            headings = headings[a:b + 1] - headings[a]
            strikes = 0, middle - a
            f0, f1 = f0 + a, f0 + b
        elif native_last != count:
            f1 = f0 + (native_last - 1) * (f1 - f0) / (count - 1)
            roots, contacts, poses, headings = (a[:native_last] for a in (roots, contacts, poses, headings))
        return Clip(clip_id or Path(path).stem, roots, contacts, poses, (f0, f1), strikes, headings,
                    ratio if role == "translating_emote" else 1.0)
    finally:
        anim.action, anim.use_nla = original, use_nla
        for ob in set(bpy.data.objects) - before_objects:
            bpy.data.objects.remove(ob, do_unlink=True)
        for action in set(bpy.data.actions) - before_actions:
            if not action.users:
                bpy.data.actions.remove(action)
        scene.frame_set(frame)
        bpy.context.view_layer.update()


def _aim(matrix, before, after, head):
    q = before.normalized().rotation_difference(after.normalized())
    target = q.to_matrix().to_4x4() @ matrix
    target.translation = head
    return target


def _solve_leg(arm, leg, target_world, foot_rotation, knee_forward, *, native):
    """Analytic 2-bone IK; keep segment lengths, no stretch or bone scaling."""
    upper, lower, foot, _toe = leg
    inv = arm.matrix_world.inverted()
    target = inv @ target_world
    hip, knee, ankle = upper.head.copy(), lower.head.copy(), foot.head.copy()
    a, b = (knee - hip).length, (ankle - knee).length
    ray = target - hip
    if min(a, b, ray.length) < 1e-5:
        raise MotionRejected("degenerate_leg_geometry")
    direction = ray.normalized()
    distance = min(a + b - 0.0007, max(abs(a - b) + 0.0007, ray.length))
    projection = (a * a + distance * distance - b * b) / (2 * distance)
    plane = knee - hip
    plane -= direction * plane.dot(direction)
    preferred = inv.to_3x3() @ knee_forward
    preferred -= direction * preferred.dot(direction)
    if not native:
        # A gait template is not the IK bend plane: as its native knee swings
        # through straight, its projected normal can flip discontinuously.
        plane = preferred
    elif preferred.length > 1e-5:
        agreement = plane.normalized().dot(preferred.normalized()) if plane.length else 0.0
        if agreement <= 0.2 or plane.length < 0.040:
            plane = preferred
    bend = math.sqrt(max(0, a * a - projection * projection))
    new_knee = hip + projection * direction + bend * plane.normalized()
    new_ankle = hip + distance * direction
    upper_matrix = _aim(upper.matrix.copy(), knee - hip, new_knee - hip, hip)
    lower_matrix = _aim(lower.matrix.copy(), ankle - knee, new_ankle - new_knee, new_knee)
    upper.matrix = upper_matrix
    bpy.context.view_layer.update()
    lower.matrix = lower_matrix
    bpy.context.view_layer.update()
    m = foot_rotation.to_matrix().to_4x4()
    m.translation = new_ankle
    foot.matrix = m
    bpy.context.view_layer.update()
    return (arm.matrix_world @ new_ankle - target_world).length


def _position_rig(arm, meshes, name, xy, floor):
    """Detach the FBX parent (if any), preserve axes/scale, center at rest hips."""
    scene = bpy.context.scene
    old_anim = arm.animation_data
    if old_anim:
        arm.animation_data_clear()
    for b in arm.pose.bones:
        b.matrix_basis = Matrix.Identity(4)
        b.rotation_mode = "QUATERNION"
    bpy.context.view_layer.update()
    world = arm.matrix_world.copy()
    rotation = world.to_euler("XYZ")
    rotation.z = 0.0
    base = Matrix.LocRotScale(Vector((0, 0, 0)), rotation, world.to_scale())
    arm.parent = None
    arm.matrix_parent_inverse = Matrix.Identity(4)
    arm.matrix_world = base
    bpy.context.view_layer.update()
    hips, legs = _bones(arm)
    pts = mesh_world_pts(meshes)
    if pts is None or np.ptp(pts[:, 2]) < 0.45:
        raise MotionRejected("rig_no_evaluated_standing_mesh")
    rest_ground = float(pts[:, 2].min())
    center = arm.matrix_world @ hips.head
    base.translation = Vector((-center.x, -center.y, -rest_ground))
    root = bpy.data.objects.new(name, None)
    scene.collection.objects.link(root)
    root.location = (*xy, floor)
    root.rotation_mode = "XYZ"
    arm.parent = root
    arm.matrix_parent_inverse = Matrix.Identity(4)
    arm.matrix_basis = base
    bpy.context.view_layer.update()
    pts[:, :2] += np.asarray((xy[0] - center.x, xy[1] - center.y))
    pts[:, 2] += floor - rest_ground
    return root, hips, legs, pts


def _shoe_proxies(arm, legs, vertices, floor):
    matrices = [arm.matrix_world @ leg[2].matrix for leg in legs]
    ankles = np.asarray([tuple(m.translation) for m in matrices])
    near = np.argmin(np.linalg.norm(vertices[:, None, :2] - ankles[None, :, :2], axis=-1), axis=1)
    soles, pivots = [], []
    for side, matrix in enumerate(matrices):
        foot = vertices[(near == side) & (vertices[:, 2] <= floor + 0.065)]
        if len(foot) < 3:
            raise MotionRejected("rig_missing_shoe_geometry")
        ankle = ankles[side]
        toe = arm.matrix_world @ legs[side][-1].head
        axis = np.asarray((toe.x - ankle[0], toe.y - ankle[1]))
        axis /= max(1e-8, np.linalg.norm(axis))
        along = (foot[:, :2] - ankle[:2]) @ axis
        inv = matrix.inverted()
        # Hull supports in Z, heel/toe, and lateral directions. Sample feature
        # extremes so a rotated shoe cannot sink just because its ankle clears.
        hull = set()
        for theta in np.linspace(0, math.tau, 12, endpoint=False):
            for tilt in (0.25, 1.0, 3.0):
                feature = foot[:, 0] * math.cos(theta) + foot[:, 1] * math.sin(theta) - tilt * foot[:, 2]
                hull.add(int(np.argmax(feature)))
        hull.add(int(np.argmin(foot[:, 2])))
        soles.append([inv @ Vector(foot[i]) for i in sorted(hull)])
        pair = []
        for edge in (along <= np.quantile(along, 0.27), along >= np.quantile(along, 0.73)):
            edge_pts = foot[edge]
            contact = edge_pts[edge_pts[:, 2] <= edge_pts[:, 2].min() + 0.012].mean(axis=0)
            contact[2] = edge_pts[:, 2].min()
            pair.append(inv @ Vector(contact))
        pivots.append(pair)
    return soles, pivots


def _pitch_guard(q, flat, markers, pivot, scale, height):
    """Keep the original heel/toe roll unless its shoe proxy crosses the floor."""
    relative = [(m - pivot) * scale for m in markers]

    def bottom(rot):
        return min((rot @ m).z for m in relative)

    if height + bottom(q) >= -0.003:
        return q
    if height + bottom(flat) < -0.003:
        return flat
    lo, hi = 0.0, 1.0
    for _ in range(7):
        t = 0.5 * (lo + hi)
        if height + bottom(q.slerp(flat, t)) < -0.003:
            lo = t
        else:
            hi = t
    return q.slerp(flat, hi)


def _gait_pose(clip, gait_progress, support):
    start, opposite = clip.walk_strike
    stop = len(clip.pose) - 1
    a, b = (start, opposite) if support == 0 else (opposite, stop)
    k = a + (b - a) * gait_progress
    i = min(stop - 1, int(k))
    return [x.slerp(y, k - i) for x, y in zip(clip.pose[i], clip.pose[i + 1])]


def _set_pose(arm, rotations):
    for bone, quat in zip(arm.pose.bones, rotations):
        bone.location = (0, 0, 0)
        bone.rotation_quaternion = quat
    bpy.context.view_layer.update()


def _pelvis(arm, hips, dz):
    m = hips.matrix.copy()
    m.translation += arm.matrix_world.inverted().to_3x3() @ Vector((0, 0, dz))
    hips.matrix = m
    bpy.context.view_layer.update()


def bake_motion(arm, meshes, track, *, root_name, floor, fps, walk, emote=None,
                transition=None, frame_start=0, clear_foot=None):
    """Bake root + evaluated pose. On rejection remove the temporary root."""
    root = None
    previous_frame = bpy.context.scene.frame_current
    try:
        root, hips, legs, vertices = _position_rig(arm, meshes, root_name, track[0].xy, floor)
        return root, _bake(root, arm, hips, legs, vertices, track, floor, fps, walk, emote,
                           transition, frame_start, clear_foot)
    except Exception:
        if root is not None:
            bpy.data.objects.remove(root, do_unlink=True)
        raise
    finally:
        bpy.context.scene.frame_set(previous_frame)
        bpy.context.view_layer.update()


def _bake(root, arm, hips, legs, vertices, track, floor, fps, walk, emote, transition, frame_start, clear_foot):
    view = bpy.context.view_layer
    soles, markers = _shoe_proxies(arm, legs, vertices, floor)
    scale = abs(float(arm.matrix_world.to_scale()[0]))
    offsets = []
    rest_feet = []
    for leg in legs:
        global_pos = arm.matrix_world @ leg[2].head
        offsets.append((global_pos.x - root.location.x, global_pos.y - root.location.y,
                        global_pos.z - floor))
        rest_feet.append((arm.matrix_world @ leg[2].matrix).to_quaternion())
    rest_pose = _pose(arm)
    native_count = sum(f.native_index is not None for f in track)
    feet_plan = None
    anchors = [None, None]
    contact_records = []
    native_join = None
    max_ik = max_pelvis = max_residual = 0.0
    swing_first = 0
    last_quats = None
    proof_frames = []
    turn_windows = {}
    if transition is not None:
        for phase in phase_ranges(track):
            if phase["phase"] != "step_turn":
                continue
            start, end = phase["start_frame"], phase["stop_frame"]
            turn = track[end - 1].yaw - track[max(0, start - 1)].yaw
            measured = float(transition.heading[-1])
            if abs(turn - measured) <= math.radians(22):
                turn_windows.update({i: (i - start) / max(1, end - start - 1)
                                     for i in range(start, end)})
    animated_turn_bones = {"spine", "neck", "head", "arm", "forearm", "hand", "shoulder"}
    for i, f in enumerate(track):
        frame_id = i + frame_start
        root.location = (*f.xy, floor)
        root.rotation_euler.z = f.yaw
        view.update()
        heading = Vector((math.sin(f.yaw), -math.cos(f.yaw), 0.0))
        native = f.native_index is not None
        targets, rotations, stances = [], [], []
        if native:
            _set_pose(arm, emote.pose[f.native_index])
            if emote.heading is not None:
                m = hips.matrix.copy()
                inv = arm.matrix_world.to_quaternion().inverted()
                compensate = inv @ Matrix.Rotation(-float(emote.heading[f.native_index]), 3, "Z").to_quaternion() @ inv.inverted()
                tilted = compensate.to_matrix().to_4x4() @ m
                tilted.translation = m.translation
                hips.matrix = tilted
                view.update()
            dz = float(emote.root[f.native_index, 2]) - 0.035
            _pelvis(arm, hips, dz)
            for side, leg in enumerate(legs):
                foot = leg[2]
                matrix = arm.matrix_world @ foot.matrix
                original_rot = matrix.to_quaternion()
                pivot = int(emote.contact[f.native_index, side])
                point = markers[side][pivot] if pivot >= 0 else markers[side][0]
                position = matrix @ point
                foot_dir = original_rot @ (markers[side][1] - markers[side][0])
                flat_dir = rest_feet[side] @ (markers[side][1] - markers[side][0])
                twist = math.atan2(foot_dir.y, foot_dir.x) - math.atan2(flat_dir.y, flat_dir.x)
                flat = Matrix.Rotation(twist, 3, "Z").to_quaternion() @ rest_feet[side]
                corrected_rot = original_rot
                if pivot < 0:
                    anchors[side] = None
                    goal = position.copy()
                    # Avoid sinking either end during swing without forcing the foot flat.
                    goal.z += max(0.0, floor + 0.008 - min((matrix @ m).z for m in soles[side]))
                    stances.append(None)
                else:
                    if anchors[side] is None or anchors[side][0] != pivot:
                        ground = position.copy()
                        ground.z = floor + 0.014
                        anchors[side] = (pivot, ground)
                    goal = anchors[side][1].copy()
                    corrected_rot = _pitch_guard(original_rot, flat, soles[side], point, scale, goal.z - floor)
                    stances.append((point, goal))
                target = goal - corrected_rot @ (point * scale)
                correction = target - matrix.translation
                max_ik = max(max_ik, correction.length)
                if correction.length > 0.20:
                    raise MotionRejected(f"native_foot_lock_correction_{correction.length:.3f}m_at_{frame_id}_{side}")
                targets.append(target)
                rotations.append(arm.matrix_world.to_quaternion().inverted() @ corrected_rot)
        else:
            if feet_plan is None:
                # First stance comes from the actual evaluated native contact,
                # not an arbitrary frame of the walk FBX.
                pose_track = track[i - 1:] if i else track
                initial = None
                if i:
                    swing_first = 0 if anchors[1] is not None else 1
                    # At this point root already advanced; reconstruct the
                    # previous frame's world feet from the cached evaluation.
                    initial = [FootFrame((p.x, p.y, p.z - floor), track[i - 1].yaw,
                                         side != swing_first)
                               for side, p in enumerate(native_join[1])]
                feet_plan = plan_feet(pose_track, fps, offsets, initial=initial, first_swing=swing_first)
            j = i - native_count + int(native_count > 0)
            step_frames = max(5, round(0.29 * fps))
            swing = (swing_first + max(0, j - 1) // step_frames) % 2
            progress = ((max(0, j - 1) % step_frames) + int(j > 0)) / step_frames
            sample = _gait_pose(walk, progress, 1 - swing)
            feet = feet_plan[j]
            active = any(not foot.stance for foot in feet)
            # Pose amplitude follows activity, smoothly blending the native
            # exit into the chosen gait phase and easing into a settled stance.
            effort = 0.42
            if f.phase == "step_turn":
                effort = 0.30
            if f.phase == "settle":
                elapsed = 0
                k = i
                while k >= 0 and track[k].phase == "settle" and elapsed < 2 * step_frames:
                    elapsed += 1
                    k -= 1
                effort *= 1 - smooth(elapsed / (2 * step_frames))
            rotations_pose = [a.slerp(b, effort) for a, b in zip(rest_pose, sample)]
            # A bind-pose torso has T-pose arms on Mixamo. Keep the relaxed
            # gait-arm baseline; only damp its oscillation when settling.
            center_pose = walk.pose[walk.walk_strike[1]]
            motions = {"arm", "forearm", "shoulder", "hand", "finger", "thumb"}
            for index, bone in enumerate(arm.pose.bones):
                if any(token in bone.name.lower() for token in motions):
                    rotations_pose[index] = center_pose[index].slerp(sample[index], effort)
            if i in turn_windows:
                u = turn_windows[i]
                k = u * (len(transition.pose) - 1)
                a = min(len(transition.pose) - 2, int(k))
                weight = 0.65 * math.sin(math.pi * u) ** 2
                for index, bone in enumerate(arm.pose.bones):
                    if any(token in bone.name.lower() for token in animated_turn_bones):
                        q = transition.pose[a][index].slerp(transition.pose[a + 1][index], k - a)
                        rotations_pose[index] = rotations_pose[index].slerp(q, weight)
            blend = smooth(min(1.0, j / max(4.0, 0.32 * fps))) if native_count else 1.0
            if native_join is not None:
                rotations_pose = [a.slerp(b, blend) for a, b in zip(native_join[0], rotations_pose)]
            _set_pose(arm, rotations_pose)
            bob = (0.014 * math.sin(math.pi * progress) ** 2 if active else 0.0)
            desired_dz = -0.060 + bob
            if native_join is not None:
                desired_dz = (1 - blend) * native_join[3] + blend * desired_dz
            _pelvis(arm, hips, desired_dz)
            for side, foot in enumerate(feet):
                if clear_foot is not None and not clear_foot(i, *foot.xyz[:2]):
                    raise MotionRejected(f"foot_route_blocked_at_{frame_id}")
                target = Vector((*foot.xyz[:2], foot.xyz[2] + floor))
                q_yaw = Matrix.Rotation(foot.yaw, 3, "Z").to_quaternion()
                world_rot = q_yaw @ rest_feet[side]
                if native_join is not None:
                    world_rot = native_join[2][side].slerp(world_rot, blend)
                    world_rot = _pitch_guard(world_rot, q_yaw @ rest_feet[side], soles[side],
                                             Vector((0, 0, 0)), scale, target.z - floor)
                rotations.append(arm.matrix_world.to_quaternion().inverted() @ world_rot)
                targets.append(target)
                stances.append((Vector((0, 0, 0)), target.copy()) if foot.stance else None)

        # Bounded pelvis compression to retain both contacts without stretching;
        # total additional compression is capped at 65 mm.
        need = 0.0
        for leg, target in zip(legs, targets):
            hip, knee, ankle = [arm.matrix_world @ b.head for b in leg[:3]]
            reach = (hip - knee).length + (knee - ankle).length - 0.006
            dxy = math.hypot(target.x - hip.x, target.y - hip.y)
            vertical = max(0.0, hip.z - target.z)
            need = max(need, vertical - math.sqrt(max(0.0, reach * reach - dxy * dxy)))
        # Do not let the reach correction jump on support switches.
        if i:
            need = max(previous_need - 0.012, min(previous_need + 0.012, need))
        previous_need = min(0.065, max(0.0, need))
        max_pelvis = max(max_pelvis, previous_need)
        if previous_need > 1e-5:
            _pelvis(arm, hips, -previous_need)
        for leg, target, rotation in zip(legs, targets, rotations):
            residual = _solve_leg(arm, leg, target, rotation, heading, native=native)
            max_residual = max(max_residual, residual)
            if residual > 0.035:
                raise MotionRejected(f"leg_reach_limit_at_{frame_id}")
        if native and clear_foot is not None:
            for leg in legs:
                target = arm.matrix_world @ leg[2].head
                if not clear_foot(i, target.x, target.y):
                    raise MotionRejected(f"native_foot_route_blocked_at_{frame_id}")
        if native:
            native_join = (_pose(arm), [arm.matrix_world @ leg[2].head for leg in legs],
                           [(arm.matrix_world @ leg[2].matrix).to_quaternion() for leg in legs],
                           dz - previous_need)

        root.keyframe_insert(data_path="location", frame=frame_id)
        root.keyframe_insert(data_path="rotation_euler", frame=frame_id)
        pose = _pose(arm)
        if last_quats is not None:
            for b, q, prev in zip(arm.pose.bones, pose, last_quats):
                if q.dot(prev) < 0:
                    q.negate()
                b.rotation_quaternion = q
        for bone in arm.pose.bones:
            bone.keyframe_insert(data_path="rotation_quaternion", frame=frame_id)
        hips.keyframe_insert(data_path="location", frame=frame_id)
        last_quats = pose
        contact_records.append(stances)
        proof_frames.append(frame_id)

    for ob in (root, arm):
        for fc in ob.animation_data.action.fcurves:
            for key in fc.keyframe_points:
                key.interpolation = "LINEAR"
    qa = _evaluate_bake(arm, hips, legs, proof_frames, contact_records, fps)
    qa.update({"max_native_ik_correction_m": max_ik, "max_pelvis_compression_m": max_pelvis,
               "max_ik_residual_m": max_residual})
    phases = phase_ranges(track, frame_start)
    for phase in phases:
        if phase["phase"] == "translating_emote":
            phase.update(clip_id=emote.id, pose_source="native_clip_and_contact_ik")
        else:
            a, b = phase["start_frame"] - frame_start, phase["stop_frame"] - frame_start
            phase.update(clip_id=walk.id, pose_source="contact_steps_and_gait")
            if a in turn_windows and b - 1 in turn_windows:
                phase["upper_body_transition_clip_id"] = transition.id
            if phase["phase"] == "step_turn":
                phase["turn_deg"] = math.degrees(track[b - 1].yaw - track[max(0, a - 1)].yaw)
    return {
        "solver": "contact_steps_v1", "phases": phases,
        "clips": [c.metadata() for c in (emote, walk, transition if turn_windows else None)
                  if c is not None],
        "transition_clip": ({"id": transition.id, "used_frames": len(turn_windows),
                             "status": "used_upper_body" if turn_windows else "no_matching_turn_angle"}
                            if transition is not None else None),
        "motion_qa": qa,
    }


def _evaluate_bake(arm, hips, legs, frames, contacts, fps):
    """Scrub keyed Blender poses; don't claim success from requested IK targets."""
    scene = bpy.context.scene
    errors = []
    spans = 0
    last_targets = [None, None]
    planted_origins = [None, None]
    drifts = []
    max_hips_step = max_foot_step = 0.0
    max_knee_step = 0.0
    worst_drift_frame = None
    prev = None
    for frame, expected in zip(frames, contacts):
        scene.frame_set(frame)
        bpy.context.view_layer.update()
        world = arm.evaluated_get(bpy.context.evaluated_depsgraph_get())
        ankle_bones = [world.pose.bones[leg[2].name] for leg in legs]
        body = [world.matrix_world @ world.pose.bones[hips.name].head,
                *(world.matrix_world @ foot.head for foot in ankle_bones),
                *(world.matrix_world @ world.pose.bones[leg[1].name].head for leg in legs)]
        if prev is not None:
            max_hips_step = max(max_hips_step, (body[0] - prev[0]).length)
            max_foot_step = max(max_foot_step, *((a - b).length for a, b in zip(body[1:3], prev[1:3])))
            max_knee_step = max(max_knee_step, *((a - b).length for a, b in zip(body[3:], prev[3:])))
        prev = body
        for side, contact in enumerate(expected):
            if contact is not None:
                local, goal = contact
                point = world.matrix_world @ ankle_bones[side].matrix @ local
                errors.append((point - goal).length)
                last = last_targets[side]
                if last is None or (last[0] - local).length > 0.001 or (last[1] - goal).length > 0.001:
                    planted_origins[side] = point
                    spans += 1
                else:
                    drift = (point - planted_origins[side]).length
                    if not drifts or drift > max_drift:
                        max_drift, worst_drift_frame = drift, frame
                    drifts.append(drift)
            last_targets[side] = contact
    if not drifts:
        raise MotionRejected("bake_missing_evaluated_stance")
    p95 = float(np.percentile(drifts, 95))
    if p95 > 0.020 or max(drifts) > 0.055 or float(np.percentile(errors, 95)) > 0.020:
        raise MotionRejected(f"evaluated_stance_drift_p95_{p95:.4f}_max_{max(drifts):.4f}")
    if max_hips_step * fps > 3.2 or max_foot_step * fps > 5.2 or max_knee_step * fps > 4.7:
        raise MotionRejected(f"evaluated_pose_snap_hips_{max_hips_step:.4f}_ankle_{max_foot_step:.4f}"
                             f"_knee_{max_knee_step:.4f}")
    return {"stance_spans": spans, "stance_drift_samples": len(drifts),
            "stance_drift_p95_m": p95, "stance_drift_max_m": max(drifts),
            "worst_stance_frame": worst_drift_frame,
            "stance_target_error_p95_m": float(np.percentile(errors, 95)),
            "max_hips_step_m": max_hips_step, "max_ankle_step_m": max_foot_step,
            "max_knee_step_m": max_knee_step}
