"""Throw the ball into the hoop: pick it up, wind the arm back over the
shoulder, sweep it forward, and let go partway through the sweep.

The shoulder, elbow, and wrist sweep together from --windup to --follow-through,
in a vertical plane that joint_1 turns toward the hoop. Along that arc, FK gives
where the ball is and how fast it moves per rad/s of the lead (fastest) joint;
projectile motion gives the speed that drops it through the rim. The release
point is the one closest to --angle whose lead-joint speed is under
--max-joint-speed, where the arm is collision-free and the ball clears the table,
the hoop, and the board, and where the hand stops without catching the ball.

The sweep is a hand-made trajectory (speed up, hold, brake), not planned by
MoveIt; the checks above stand in for MoveIt's collision checking.

Release: the gripper opens --overhead-lead seconds before the release point (on
the real arm, opening is the release). In Gazebo the ball is held by a joint
(spawn_hoop.py) that is let go at the release point, and Gazebo then reports
whether the ball went through the rim.

Needs the sim, MoveIt, spawn_overhead_camera, ball_detector, and spawn_hoop:
    ros2 run basketball_moveit toss --dry-run      # plan and check only, no motion
    ros2 run basketball_moveit toss                # one throw
    ros2 run basketball_moveit toss --max-joint-speed 1.6   # sim only: faster than the real arm
    ros2 run basketball_moveit toss --skip-pick    # the gripper already holds the ball
"""

import argparse
import math
import os
import signal
import sys
import threading
import time
from types import SimpleNamespace

import rclpy
from builtin_interfaces.msg import Duration
from moveit_msgs.msg import MoveItErrorCodes
from moveit_msgs.srv import GetPositionIK, GetStateValidity
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.signals import SignalHandlerOptions
from sensor_msgs.msg import JointState
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

from basketball_moveit.scripts import vision
from basketball_moveit.scripts.pick_ball import (
    ARM_JOINTS,
    GRIPPER_CLOSED,
    GRIPPER_LENGTH,
    GRIPPER_OPEN,
    TOP_DOWN,
    WORK,
    Picker,
)
from basketball_moveit.scripts.spawn_hoop import (
    BACKBOARD,
    BALL_MODEL,
    BALL_RADIUS,
    BOARD_FACE_X,
    DEFAULT_RIM_Z,
    DEFAULT_Y,
    HOOP_MODEL,
    RIM_INNER_RADIUS,
    Gazebo,
    hoop_center,
)

G = 9.81
BALL_BELOW_EE = GRIPPER_LENGTH  # pick_ball grips with the fingertips level with the ball's center
HELD_ID = "held_ball"
TOUCH_LINKS = [
    "end_effector_link", "gripper_base_link",
    "left_finger_prox_link", "left_finger_dist_link",
    "right_finger_prox_link", "right_finger_dist_link",
]
REAL_ARM_SPEED = 1.0  # rad/s, joints 1-5 (Kinova Gen3 lite user guide)
EPS = 0.01  # rad, for the numerical derivative
BOARD_CLEARANCE = 0.03  # m between the ball and the backboard during the throw



# ------------------------------------------------------------------ math

def rotate(q, v):
    """Rotate vector v by unit quaternion q (x, y, z, w)."""
    x, y, z, w = q
    vx, vy, vz = v
    # v + 2 w (u x v) + 2 u x (u x v), with u = (x, y, z)
    cx, cy, cz = y * vz - z * vy, z * vx - x * vz, x * vy - y * vx
    return (vx + 2 * (w * cx + y * cz - z * cy),
            vy + 2 * (w * cy + z * cx - x * cz),
            vz + 2 * (w * cz + x * cy - y * cx))


# ------------------------------------------------------------------ node

class Tosser(Picker):
    def __init__(self):
        super().__init__()
        self.joints = {}
        self.velocities = {}
        self.flick = None  # release tracking while the throw runs
        self.create_subscription(JointState, "/joint_states", self.on_arm_state, 50,
                                 callback_group=ReentrantCallbackGroup())
        self.ik_client = self.create_client(GetPositionIK, "compute_ik",
                                            callback_group=ReentrantCallbackGroup())
        self.validity_client = self.create_client(GetStateValidity, "check_state_validity",
                                                  callback_group=ReentrantCallbackGroup())
        try:
            self.gz = Gazebo()
            if not self.gz.wait_poses():
                self.gz = None
        except ImportError:
            self.gz = None

    # ------------------------------------------------------------ state

    def on_arm_state(self, msg):
        for i, name in enumerate(msg.name):
            self.joints[name] = msg.position[i]
            if i < len(msg.velocity):
                self.velocities[name] = msg.velocity[i]
        f = self.flick
        if f is None or f.joint not in self.joints:
            return
        progress = f.sign * (self.joints[f.joint] - f.start)
        if not f.opened and progress >= f.open_at:
            f.opened = True
            self.gripper.move_to_position(GRIPPER_OPEN)
        if not f.released and progress >= f.release_at:
            f.released = True
            if self.gz is not None:
                self.gz.detach(wait=False)
            f.release_speed = abs(self.velocities.get(f.joint, float("nan")))
            f.release_progress = progress

    def arm_joints(self):
        return [self.joints[name] for name in ARM_JOINTS]

    # ------------------------------------------------------------ kinematics

    def ball_point(self, joints):
        """Ball center (base_link) when the gripper holds it at these joints."""
        pose = self.moveit2.compute_fk(joint_state=list(joints))
        if pose is None:
            return None
        p, o = pose.pose.position, pose.pose.orientation
        dx, dy, dz = rotate((o.x, o.y, o.z, o.w), (0.0, 0.0, BALL_BELOW_EE))
        return (p.x + dx, p.y + dy, p.z + dz)

    def state_valid(self, joints, timeout=3.0):
        """True if MoveIt finds no collision (self or scene) at these arm joints."""
        request = GetStateValidity.Request()
        request.group_name = "arm"
        request.robot_state.joint_state.name = list(ARM_JOINTS)
        request.robot_state.joint_state.position = [float(c) for c in joints]
        future = self.validity_client.call_async(request)
        deadline = time.time() + timeout
        while not future.done() and time.time() < deadline:
            time.sleep(0.01)
        return future.done() and future.result().valid

    def ik(self, ee_xyz, quat, seed, timeout=0.3):
        """Collision-free IK for end_effector_link. pymoveit2's compute_ik uses
        the solver's 5 ms default timeout, which fails for most of these poses."""
        request = GetPositionIK.Request()
        ik = request.ik_request
        ik.group_name = "arm"
        ik.ik_link_name = "end_effector_link"  # otherwise the group's tip link, which is not this one
        ik.avoid_collisions = True
        ik.pose_stamped.header.frame_id = "base_link"
        pose = ik.pose_stamped.pose
        pose.position.x, pose.position.y, pose.position.z = (float(c) for c in ee_xyz)
        (pose.orientation.x, pose.orientation.y,
         pose.orientation.z, pose.orientation.w) = (float(c) for c in quat)
        ik.robot_state.joint_state.name = list(ARM_JOINTS)
        ik.robot_state.joint_state.position = [float(c) for c in seed]
        ik.timeout = Duration(sec=int(timeout), nanosec=int((timeout % 1) * 1e9))
        future = self.ik_client.call_async(request)
        deadline = time.time() + timeout + 3.0
        while not future.done() and time.time() < deadline:
            time.sleep(0.01)
        if not future.done() or future.result().error_code.val != MoveItErrorCodes.SUCCESS:
            return None
        state = future.result().solution.joint_state
        found = dict(zip(state.name, state.position))
        if not all(name in found for name in ARM_JOINTS):
            return None
        return [found[name] for name in ARM_JOINTS]


# ------------------------------------------------------------------ throw motion

TABLE_CLEARANCE = 0.02  # m between the ball and the table top during the throw


def launch_velocity(start, target, angle):
    """Velocity at `start` that, launched `angle` above horizontal, passes through
    `target` while falling. Returns (velocity, flight time) or None."""
    dx, dy = target[0] - start[0], target[1] - start[1]
    d = math.hypot(dx, dy)
    h = target[2] - start[2]
    c, s = math.cos(angle), math.sin(angle)
    denom = 2 * c * c * (d * math.tan(angle) - h)
    if d < 1e-6 or denom <= 0:
        return None  # too steep a target for this angle
    speed = math.sqrt(G * d * d / denom)
    t = d / (speed * c)
    if speed * s - G * t >= 0:
        return None  # it would still be rising at the rim, i.e. hit the rim from below
    return (speed * c * dx / d, speed * c * dy / d, speed * s), t


def throw_trajectory(start_joints, w, profile, dt=0.01):
    """All joints move along w; how far follows `profile` (joint i moves w[i] * s)."""
    traj = JointTrajectory()
    traj.joint_names = list(ARM_JOINTS)
    steps = int(math.ceil(profile.duration / dt))
    for i in range(steps + 1):
        t = min(i * dt, profile.duration)
        s, sd, sdd = profile.at(t)
        point = JointTrajectoryPoint()
        point.positions = [q + c * s for q, c in zip(start_joints, w)]
        point.velocities = [c * sd for c in w]
        point.accelerations = [c * sdd for c in w]
        point.time_from_start = Duration(sec=int(t), nanosec=int((t % 1) * 1e9))
        traj.points.append(point)
    return traj


def run_throw(node, hoop, args, windup, w, profile, s_release, t_release, lead, advance=0.0):
    """Grab the ball, go to `windup`, and sweep the joints along w (joint i moves
    w[i] * s, s following `profile`); let go when s reaches s_release. `advance`
    sends the release that many seconds early, to make up for Gazebo's delay."""
    log = node.get_logger()
    if not grab(node, args):
        return False

    log.info("Moving to the wind-up pose.")
    node.moveit2.max_velocity = node.moveit2.max_acceleration = 0.3
    try:
        if not node.move_to_joints(windup):
            log.error("Could not reach the wind-up pose; still holding the ball.")
            return False
    finally:
        node.moveit2.max_velocity = node.moveit2.max_acceleration = 0.0
    time.sleep(0.5)

    # Track the release on the fastest joint.
    start = node.arm_joints()
    lead_joint = max(range(len(ARM_JOINTS)), key=lambda i: abs(w[i]))
    scale = abs(w[lead_joint])
    t_open = t_release - lead
    if t_open < 0:
        log.warn(f"Opening {lead} s early is longer than the speed-up; opening as the throw starts.")
    node.flick = SimpleNamespace(
        joint=ARM_JOINTS[lead_joint], sign=1.0 if w[lead_joint] > 0 else -1.0,
        start=start[lead_joint], open_at=max(scale * profile.at(t_open)[0], 1e-4),
        release_at=scale * (s_release if advance <= 0 else profile.at(t_release - advance)[0]),
        opened=False, released=False, release_speed=None, release_progress=None)
    shot = {}
    watcher = None
    if node.gz is not None:
        flick = node.flick
        watcher = threading.Thread(
            target=lambda: shot.update(made=watch_shot(node, hoop, flick)), daemon=True)
        watcher.start()
    log.info("Throw!")
    node.moveit2.execute(throw_trajectory(start, w, profile))
    ok = node.moveit2.wait_until_executed()
    f, node.flick = node.flick, None
    if not f.released:
        log.warn("The release point was never reached; letting go now.")
        node.gripper.move_to_position(GRIPPER_OPEN)
        if node.gz is not None:
            node.gz.detach(wait=False)
    elif f.release_speed is not None:
        planned = scale * profile.at(t_release)[1]
        log.info(f"Released with {f.joint} at {f.release_speed:.2f} rad/s (planned {planned:.2f}), "
                 f"{abs(f.release_progress - f.release_at) * 1000:.0f} mrad late.")
    if not ok:
        log.warn("The controller reported the throw did not finish.")
    let_go_in_moveit(node)

    made = None
    if watcher is not None:
        watcher.join()
        made = shot.get("made", False)
    node.move_fingers(GRIPPER_OPEN)
    node.move_to_joints(WORK)
    return made


# ------------------------------------------------------------------ overhead throw
#
# Like the beer-pong arm: wind the whole arm back over the shoulder, then sweep the
# shoulder, elbow, and wrist forward together and let go partway through the sweep.
# With joint_4 at +90 deg those three axes are parallel, so the ball moves in one
# vertical plane; joint_1 turns that plane so it passes through the hoop. In that
# pose, joint_2 + leans the shoulder back; joint_3 + and joint_5 + bend the elbow
# and wrist forward. All zeros is the arm pointing straight up.
OVERHEAD_J4 = 1.57
OVERHEAD_J6 = 1.57  # fingers close sideways, so neither finger is in front of the ball
JOINT_LIMIT = 2.55  # rad, a little inside the URDF limits (2.53 to 2.68)
OVERHEAD_SAMPLES = 60


def overhead_arc(aim, args):
    """Wind-up joints, joint motion per radian of the lead joint, and the lead
    joint's total travel, for the arm aimed at joint_1 = aim."""
    j2, j3, j5 = args.windup
    f2, f3, f5 = args.follow_through
    windup = [aim, j2, j3, OVERHEAD_J4, j5, OVERHEAD_J6]
    follow = [aim, f2, f3, OVERHEAD_J4, f5, OVERHEAD_J6]
    delta = [b - a for a, b in zip(windup, follow)]
    travel = max(abs(c) for c in delta)
    return windup, [c / travel for c in delta], travel


def ball_motion(node, joints, w):
    """Ball position, and its velocity per rad/s of the lead joint, at `joints`."""
    p0 = node.ball_point(joints)
    p1 = node.ball_point([q + EPS * c for q, c in zip(joints, w)])
    if p0 is None or p1 is None:
        return None
    return p0, [(b - a) / EPS for a, b in zip(p0, p1)]


def aim_overhead(node, hoop, args):
    """joint_1 angle that puts the throwing plane through the hoop (the arm's
    links are offset sideways a little, so it is not just atan2(y, x))."""
    hx, hy, _ = hoop

    def miss(aim):
        windup, w, travel = overhead_arc(aim, args)
        mid = [q + c * travel / 2 for q, c in zip(windup, w)]
        motion = ball_motion(node, mid, w)
        if motion is None:
            return None
        (px, py, _), (vx, vy, _) = motion
        return (vx * (hy - py) - vy * (hx - px)) / math.hypot(vx, vy)

    a0, a1 = math.atan2(hy, hx), math.atan2(hy, hx) + 0.05
    m0, m1 = miss(a0), miss(a1)
    for _ in range(8):
        if m0 is None or m1 is None or m1 == m0:
            return None
        a0, m0, a1 = a1, m1, a1 - m1 * (a1 - a0) / (m1 - m0)
        m1 = miss(a1)
        if m1 is not None and abs(m1) < 0.001:
            return a1
    return None


RELEASE_PRE = 0.03  # rad of the lead joint at full speed before the release
CATCH_CLEARANCE = 0.03  # m between the flying ball and the wrist after release
PALM_SINK = 0.03  # m the ball may sink toward the palm (about 4.7 cm below the held ball)


class Sweep:
    """Speed up at `accel` to `speed`, hold it for `pre` radians, let go, hold it
    for `post` more, then brake at `brake` to a stop. The overhead throw speeds up
    through the whole wind-up and stops hard soon after letting go, so the hand
    does not chase the ball. `post` covers the delay before Gazebo actually lets
    go: if the arm brakes while the ball is still held, the ball leaves slow."""

    def __init__(self, speed, accel, pre, post, brake):
        self.speed, self.accel, self.brake = speed, accel, brake
        self.ta, self.da = speed / accel, speed ** 2 / (2 * accel)
        self.tc = (pre + post) / speed
        self.tb, self.db = speed / brake, speed ** 2 / (2 * brake)
        self.duration = self.ta + self.tc + self.tb
        self.distance = self.da + pre + post + self.db
        self.t_release = self.ta + pre / speed
        self.d_release = self.da + pre

    def at(self, t):
        """(angle, velocity, acceleration) at time t."""
        t = min(max(t, 0.0), self.duration)
        if t < self.ta:
            return 0.5 * self.accel * t * t, self.accel * t, self.accel
        if t < self.ta + self.tc:
            return self.da + self.speed * (t - self.ta), self.speed, 0.0
        r = self.duration - t
        return self.distance - 0.5 * self.brake * r * r, self.brake * r, -self.brake


def gripper_points(node, joints):
    """Points along the gripper (wrist end, middle, between the fingertips)."""
    pose = node.moveit2.compute_fk(joint_state=list(joints))
    if pose is None:
        return None
    p, o = pose.pose.position, pose.pose.orientation
    q = (o.x, o.y, o.z, o.w)
    points = []
    for k in (0.0, 0.5, 1.0):
        d = rotate(q, (0.0, 0.0, k * BALL_BELOW_EE))
        points.append((p.x + d[0], p.y + d[1], p.z + d[2]))
    return points


def hand_catches_ball(node, windup, w, sweep, flight):
    """Follow the flying ball and the moving (then stopped) hand from the release
    until the ball reaches the rim. Returns a problem, or None."""
    cache = {}

    def points_at(s):
        key = round(s, 3)
        if key not in cache:
            cache[key] = gripper_points(node, [q + c * s for q, c in zip(windup, w)])
        return cache[key]

    start = points_at(sweep.d_release)
    if start is None:
        return "FK failed"
    ball0 = start[2]
    v0 = [c * sweep.speed for c in flight.per]
    tip_gap = 0.0
    dt = 0.02
    for k in range(1, int(flight.t / dt) + 1):
        t = k * dt
        ball = (ball0[0] + v0[0] * t, ball0[1] + v0[1] * t, ball0[2] + v0[2] * t - 0.5 * G * t * t)
        pts = points_at(sweep.at(sweep.t_release + t)[0])
        if pts is None:
            return "FK failed"
        wrist, _, tip = pts
        gap = math.dist(ball, tip)
        # Right after letting go the ball is still between the fingers. It must pull
        # steadily away from the fingertip point, must not sink back toward the palm
        # while it is still between the fingers, and must stay clear of the wrist.
        if gap < tip_gap - 0.002:
            return f"the hand catches up with the ball {t:.2f} s after release"
        tip_gap = gap
        axis = [b - a for a, b in zip(wrist, tip)]
        n = math.sqrt(sum(c * c for c in axis))
        rel = [b - a for a, b in zip(tip, ball)]
        depth = sum(r * c / n for r, c in zip(rel, axis))  # < 0: deeper into the gripper
        side = math.sqrt(max(0.0, gap * gap - depth * depth))
        if depth < -PALM_SINK and side < BALL_RADIUS:
            return f"the ball runs back into the palm {t:.2f} s after release"
        if math.dist(ball, wrist) < BALL_RADIUS + CATCH_CLEARANCE:
            return f"the ball hits the wrist {t:.2f} s after release"
    if tip_gap < BALL_RADIUS + CATCH_CLEARANCE:
        return "the ball never gets clear of the fingers"
    return None


def plan_overhead(node, hoop, args):
    """Aim, then find the point on the arc where letting go drops the ball in the
    hoop with the lead joint under --max-joint-speed and the hand out of its way."""
    log = node.get_logger()
    hx, hy, hz = hoop
    aim = aim_overhead(node, hoop, args)
    if aim is None:
        log.error("Could not aim the throwing plane at the hoop.")
        return None
    windup, w, travel = overhead_arc(aim, args)
    follow = [q + c * travel for q, c in zip(windup, w)]
    for label, joints in (("wind-up", windup), ("follow-through", follow)):
        for name, q in zip(ARM_JOINTS, joints):
            if abs(q) > JOINT_LIMIT:
                log.error(f"{name} would reach {q:.2f} rad at the {label} (limit about {JOINT_LIMIT}).")
                return None
    log.info(f"Aim joint_1 at {aim:+.2f} rad. Arc: {travel:.2f} rad on the lead joint.")

    # Every pose along the arc must be collision-free, and the ball must stay above
    # the table (it is not in MoveIt's scene).
    table = vision.TABLE_TOP_Z + BALL_RADIUS + TABLE_CLEARANCE
    samples = []
    for k in range(OVERHEAD_SAMPLES + 1):
        s = travel * k / OVERHEAD_SAMPLES
        joints = [q + c * s for q, c in zip(windup, w)]
        motion = ball_motion(node, joints, w)
        if motion is None:
            log.error("FK failed along the arc.")
            return None
        if not node.state_valid(joints):
            log.error(f"The arm would collide {100 * k // OVERHEAD_SAMPLES}% of the way through the "
                      "arc. Change --windup or --follow-through.")
            return None
        if motion[0][2] < table:
            log.error(f"The ball would hit the table {100 * k // OVERHEAD_SAMPLES}% of the way "
                      "through the arc. Raise --follow-through (smaller joint_3/joint_5).")
            return None
        samples.append((s, joints, *motion))

    # Release points that work on speed alone, best launch angle first.
    board = BOARD_FACE_X - BACKBOARD[0] - BOARD_CLEARANCE
    candidates = []
    for s, joints, ball, per in samples:
        to_hoop = (hx - ball[0], hy - ball[1])
        flat = math.hypot(per[0], per[1])
        if flat < 1e-6 or per[0] * to_hoop[0] + per[1] * to_hoop[1] <= 0:
            continue  # moving straight up/down, or away from the hoop
        angle = math.atan2(per[2], flat)
        found = launch_velocity(ball, hoop, angle)
        if found is None:
            continue
        v, t = found
        speed = math.sqrt(sum(c * c for c in v))
        lead_speed = speed / math.sqrt(sum(c * c for c in per))
        if lead_speed > args.max_joint_speed:
            continue
        ramp = s - RELEASE_PRE  # speed up over the whole wind-up
        if ramp <= 0 or lead_speed ** 2 / (2 * ramp) > args.overhead_accel:
            continue
        sweep = Sweep(lead_speed, lead_speed ** 2 / (2 * ramp), RELEASE_PRE,
                      args.coast * lead_speed, args.brake)
        if sweep.distance > travel:
            continue  # cannot stop before the end of the arc
        if any(b[0] + BALL_RADIUS > board for s2, _, b, _ in samples if s2 <= s):
            continue  # the held ball would pass through the hoop or backboard
        candidates.append(SimpleNamespace(
            s=s, joints=joints, ball=ball, per=per, angle=angle, speed=speed, t=t,
            lead_speed=lead_speed, sweep=sweep, score=abs(math.degrees(angle) - args.angle)))
    if not candidates:
        log.error("No point on the arc can make the shot under --max-joint-speed "
                  f"{args.max_joint_speed} rad/s. Change --windup/--follow-through.")
        return None
    candidates.sort(key=lambda c: c.score)
    for c in candidates:
        problem = hand_catches_ball(node, windup, w, c.sweep, c)
        if problem is None:
            c.windup, c.w, c.travel, c.aim = windup, w, travel, aim
            return c
        log.info(f"  release {100 * c.s / travel:.0f}% through ({math.degrees(c.angle):+.0f} deg): {problem}")
    log.error("Every release point leaves the hand in the ball's way. Try a larger --brake, "
              "a different --angle, or move the hoop farther (spawn_hoop --y).")
    return None


def overhead_once(node, hoop, args):
    log = node.get_logger()
    log.info(f"Hoop at x={hoop[0]:.3f} y={hoop[1]:.3f} z={hoop[2]:.3f}. Planning an overhead throw:")
    plan = plan_overhead(node, hoop, args)
    if plan is None:
        return None
    b, sweep = plan.ball, plan.sweep
    log.info(f"Release {100 * plan.s / plan.travel:.0f}% through the arc, ball at "
             f"({b[0]:.3f}, {b[1]:.3f}, {b[2]:.3f}): {plan.speed:.2f} m/s at "
             f"{math.degrees(plan.angle):.0f} deg, {plan.t:.2f} s of flight. Lead joint speeds up "
             f"to {plan.lead_speed:.2f} rad/s over {sweep.ta:.2f} s, keeps that speed "
             f"{args.coast:.2f} s past the release, then stops in {sweep.tb:.2f} s.")
    stop = [q + c * sweep.distance for q, c in zip(plan.windup, plan.w)]
    log.info("Wind-up: " + " ".join(f"{q:+.2f}" for q in plan.windup)
             + " | release: " + " ".join(f"{q:+.2f}" for q in plan.joints)
             + " | stop: " + " ".join(f"{q:+.2f}" for q in stop))
    if args.dry_run:
        log.info("Dry run: not moving.")
        return None
    return run_throw(node, hoop, args, plan.windup, plan.w, sweep,
                     sweep.d_release, sweep.t_release, lead=args.overhead_lead,
                     advance=args.release_advance)


# ------------------------------------------------------------------ steps

def find_hoop(node, args):
    log = node.get_logger()
    if args.hoop_y is not None or args.rim_z is not None:
        return hoop_center(DEFAULT_Y if args.hoop_y is None else args.hoop_y,
                           DEFAULT_RIM_Z if args.rim_z is None else args.rim_z)
    if node.gz is not None:
        xyz = node.gz.model_xyz(HOOP_MODEL)
        if xyz is not None:
            return xyz
        log.warn("No hoop in Gazebo. Run spawn_hoop first; using its default position.")
    return hoop_center()


GRIP_TOLERANCE = 0.015  # m: real ball farther than this from the fingertips is a bad grip
GRAB_ATTEMPTS = 3


def grab_offset(node):
    """How far the real (Gazebo) ball is from the point between the fingertips,
    or None if Gazebo is not available."""
    if node.gz is None:
        return None
    real = node.gz.model_xyz(BALL_MODEL)
    expected = node.ball_point(node.arm_joints())
    if real is None or expected is None:
        return None
    return math.dist(real, expected)


def pick_attempt(node):
    """One try at grasping the ball from above. True when it is between the fingers."""
    log = node.get_logger()
    node.move_fingers(GRIPPER_OPEN)
    if not node.move_to_joints(WORK):
        log.error("Could not reach the work pose.")
        return False
    ball = node.stable_ball()
    if ball is None:
        log.error("No steady /ball_position. Is ball_detector running and seeing the ball?")
        return False
    x, y, z = ball
    log.info(f"Ball at x={x:.3f} y={y:.3f} z={z:.3f}")
    grasp_z = z + BALL_BELOW_EE
    node.moveit2.remove_collision_object("basketball")
    time.sleep(0.5)
    # A plain pose goal sometimes picks an elbow-down IK branch, from which the
    # straight descent fails partway. Seed IK from the elbow-up WORK pose instead.
    above = node.ik((x, y, grasp_z + 0.12), TOP_DOWN, WORK)
    if above is not None:
        ok = node.move_to_joints(list(above))
    else:
        ok = node.move_to_pose(x, y, grasp_z + 0.12)
    if not ok:
        log.error("Could not reach a spot above the ball.")
        return False
    if not node.move_to_pose(x, y, grasp_z, cartesian=True, speed=0.3):
        return False
    # The move can report done while the arm is still a few cm above the grasp;
    # closing then grabs air over the ball. Let it settle first.
    time.sleep(1.5)
    finger = node.move_fingers(GRIPPER_CLOSED)
    off = grab_offset(node)
    bad = finger is None or finger > 0.75
    if not bad and off is not None and off > GRIP_TOLERANCE:
        # The Gazebo hold locks the ball wherever it is, so an off-center grip would
        # carry the ball beside the fingers and throw it from the wrong spot.
        log.warn(f"Ball is {off * 100:.1f} cm off the fingertips (fingers at {finger:.3f}).")
        bad = True
    if bad:
        log.error(f"Bad grip (fingers at {finger}). Letting go.")
        node.move_fingers(GRIPPER_OPEN)
        node.move_to_pose(x, y, grasp_z + 0.12, cartesian=True, speed=0.3)
        time.sleep(2.0)  # let the ball settle before the camera looks again
        return False
    note = "" if off is None else f", ball {off * 100:.1f} cm from the fingertips"
    log.info(f"Gripped (fingers at {finger:.3f}{note}).")
    return True


def grab(node, args):
    """Pick the ball up (or take the one already held) and hold it."""
    log = node.get_logger()
    if not args.skip_pick:
        for attempt in range(1, GRAB_ATTEMPTS + 1):
            if pick_attempt(node):
                break
            if attempt < GRAB_ATTEMPTS:
                log.info(f"Trying the grab again ({attempt + 1} of {GRAB_ATTEMPTS}).")
        else:
            log.error("Could not get a good grip on the ball.")
            return False
    if node.gz is not None and not node.gz.attach():
        log.warn("Gazebo did not confirm holding the ball; it may slip.")
    ball = node.ball_point(node.arm_joints())
    if ball is not None:
        node.moveit2.add_collision_sphere(id=HELD_ID, radius=BALL_RADIUS, position=ball,
                                          frame_id="base_link")
        time.sleep(0.3)
        node.moveit2.attach_collision_object(HELD_ID, link_name="end_effector_link",
                                             touch_links=TOUCH_LINKS)
    if not args.skip_pick and ball is not None:
        node.move_to_pose(ball[0], ball[1], ball[2] + BALL_BELOW_EE + args.lift,
                          cartesian=True, speed=0.3)
    return True


def let_go_in_moveit(node):
    node.moveit2.detach_collision_object(HELD_ID)
    time.sleep(0.2)
    node.moveit2.remove_collision_object(HELD_ID)


def watch_shot(node, hoop, flick, timeout=4.0):
    """From the release on, follow the Gazebo ball until it drops through rim
    height; report the result. Runs in its own thread during the throw. Timeouts
    are in sim time, since Gazebo can run much slower than real time; the
    wall-clock limit only matters if Gazebo is paused or gone."""
    log = node.get_logger()
    hx, hy, hz = hoop
    give_up = time.time() + 180.0
    deadline = node.gz.sim_time + 10.0
    while not flick.released and node.gz.sim_time < deadline and time.time() < give_up:
        time.sleep(0.002)
    prev = None
    deadline = node.gz.sim_time + timeout
    while node.gz.sim_time < deadline and time.time() < give_up:
        ball = node.gz.model_xyz(BALL_MODEL)
        if ball is not None and prev is not None and ball != prev and prev[2] >= hz > ball[2]:
            f = (prev[2] - hz) / (prev[2] - ball[2])
            x, y = prev[0] + f * (ball[0] - prev[0]), prev[1] + f * (ball[1] - prev[1])
            off = math.hypot(x - hx, y - hy)
            if off <= RIM_INNER_RADIUS - BALL_RADIUS:
                verdict = "MADE (clean)"
            elif off <= RIM_INNER_RADIUS:
                verdict = "MADE (touched the rim)"
            else:
                verdict = "MISSED"
            log.info(f"Ball crossed rim height {off * 100:.1f} cm from the hoop center: {verdict}")
            return verdict.startswith("MADE")
        if ball is not None:
            prev = ball
        time.sleep(0.005)
    log.warn("The ball never dropped through rim height: MISSED (stuck in the gripper or on the rim?).")
    return False


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--lift", type=float, default=0.15, help="lift after the grasp, m")
    parser.add_argument("--hoop-y", type=float, default=None, help="override the hoop's y")
    parser.add_argument("--rim-z", type=float, default=None, help="override the rim height")
    parser.add_argument("--skip-pick", action="store_true", help="the gripper already holds the ball")
    parser.add_argument("--dry-run", action="store_true", help="plan and check, do not move")
    parser.add_argument("--angle", type=float, default=45.0,
                        help="preferred launch angle above horizontal, deg (the release point "
                             "closest to it is used)")
    parser.add_argument("--max-joint-speed", type=float, default=REAL_ARM_SPEED,
                        help="reject plans needing a faster joint, rad/s (default 1.0, the real "
                             "arm's limit for joints 1-5; the URDF's is 1.6, sim only)")
    parser.add_argument("--windup", type=float, nargs=3, default=[1.00, -1.00, -1.00],
                        metavar=("J2", "J3", "J5"),
                        help="shoulder, elbow, wrist at the wind-up, rad (+J2 leans back, -J3/-J5 bend back). "
                             "The elbow and wrist must be bent forward (+) by the release, or the "
                             "ball flies back into the palm")
    parser.add_argument("--follow-through", type=float, nargs=3, default=[-0.70, 0.70, 0.70],
                        metavar=("J2", "J3", "J5"), help="shoulder, elbow, wrist at the far end of the arc, rad; the release "
                             "and stop are planned within it")
    parser.add_argument("--overhead-accel", type=float, default=8.0,
                        help="most the lead joint may speed up, rad/s^2 (it speeds up over the "
                             "whole wind-up, so it rarely needs this much)")
    parser.add_argument("--overhead-lead", type=float, default=0.4,
                        help="start opening the fingers this many seconds before the release. The "
                             "fingers open slowly; opened late, the ball scrapes out between them "
                             "and flies off unpredictably. (Sim: the Gazebo hold keeps the ball "
                             "until the release either way. Real arm: opening is the release.)")
    parser.add_argument("--coast", type=float, default=0.05,
                        help="seconds at full speed after the release point before braking "
                             "(Gazebo lets go a few tens of ms after it is told to)")
    parser.add_argument("--release-advance", type=float, default=0.05,
                        help="send the release this many seconds before the planned point: the "
                             "Gazebo hold lets go about 50 ms (sim time) after it is told to. "
                             "Use 0 on the real arm and tune it there")
    parser.add_argument("--brake", type=float, default=15.0,
                        help="how hard the arm stops after letting go, rad/s^2 on the lead joint")
    args, _ = parser.parse_known_args()

    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)

    def stop(_signum, _frame):
        print("Interrupted. Stopping; the arm holds its position.", flush=True)
        os._exit(130)

    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)

    node = Tosser()
    executor = MultiThreadedExecutor(num_threads=4)
    executor.add_node(node)
    threading.Thread(target=executor.spin, daemon=True).start()

    log = node.get_logger()
    if args.max_joint_speed > REAL_ARM_SPEED:
        log.warn(f"--max-joint-speed {args.max_joint_speed} rad/s is above the real arm's "
                 f"{REAL_ARM_SPEED} rad/s; the sim will do it, the real arm will not.")
    if node.gz is None:
        log.warn("No Gazebo: real-arm mode. The gripper opening is the release, and "
                 "nothing reports whether the ball went in.")

    try:
        if not node.wait_until_ready():
            sys.exit(1)
        deadline = time.time() + 5.0
        while not all(name in node.joints for name in ARM_JOINTS) and time.time() < deadline:
            time.sleep(0.1)
        overhead_once(node, find_hoop(node, args), args)
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()