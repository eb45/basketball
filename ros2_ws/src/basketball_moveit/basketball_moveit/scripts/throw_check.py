"""Robot arm basketball throw using a shoulder swing with an optional elbow assist."""
import argparse
import copy
import json
import math
from pathlib import Path
import threading
import time

from .basketball_scene import (
    ARM_JOINTS, BACKBOARD_CENTER, BACKBOARD_SIZE, BALL_DIAMETER, FRAME,
    HOOP_CENTER, TABLE_CENTER, TABLE_SIZE, WHITEBOARD_CENTER, WHITEBOARD_SIZE,
)
from . import basketball_scene as scene_geometry

# Physics and geometry
G = 9.81
BALL_RADIUS = BALL_DIAMETER / 2
TABLE_TOP = TABLE_CENTER[2] + TABLE_SIZE[2] / 2
RELEASE_TARGET = (0.25, 0.0, 0.55)      # only used to aim toward the hoop
BALL_OFFSET = (0.0, 0.0, 0.10)          # ball center relative to the gripper

# Robot names
EE_LINK = "end_effector_link"
GRIPPER_GROUP = "gripper"
GRIPPER_JOINT = "right_finger_bottom_joint"
GRIPPER_OPEN = 0.0
SHOULDER = "joint_2"
ELBOW = "joint_3"
HOME_FILE = Path.home() / ".ros" / "throw_check_start.json"

# Throw settings
WINDUP_DEG, FOLLOW_DEG, ELBOW_DEG = 60.0, 15.0, 40.0
VEL_SCALE, ACCEL_FACTOR, BRAKE_MULT = 1.0, 8.0, 2.0
RELEASE_FRAC = 0.60                     # fraction of the swing where the ball is released
GRIPPER_LEAD, RELEASE_LATENCY = 0.15, 0.02
MAX_YAW = 25.0
WINDUP_PAUSE, FINISH_PAUSE, PLAYBACK_SPEED = 0.6, 2.0, 0.25
TIMEOUT = 15.0


# ----------------------------------------------------------------------------------
# Math functions (no ROS needed)
# ----------------------------------------------------------------------------------
# Checks whether the ball is touching the backboard or whiteboard
def hits_board(position):
    x, y, z = position
    # Test both boards
    for center, size in ((BACKBOARD_CENTER, BACKBOARD_SIZE), (WHITEBOARD_CENTER, WHITEBOARD_SIZE)):
        # The ball overlaps this board
        if (x + BALL_RADIUS > center[0] - size[0] / 2
                and abs(y - center[1]) < size[1] / 2 + BALL_RADIUS
                and abs(z - center[2]) < size[2] / 2 + BALL_RADIUS):
            return True
    return False


# Calculates the ball's path after release until it lands or hits a board
def simulate_flight(p0, v, dt=0.01):
    points = []
    # Step through at most 3 seconds of flight
    for k in range(301):
        t = k * dt
        pos = (p0[0] + v[0] * t, p0[1] + v[1] * t, p0[2] + v[2] * t - 0.5 * G * t * t)
        points.append((t, pos))
        falling = v[2] - G * t < 0
        on_table = (abs(pos[0] - TABLE_CENTER[0]) <= TABLE_SIZE[0] / 2
                    and abs(pos[1] - TABLE_CENTER[1]) <= TABLE_SIZE[1] / 2)
        landed = falling and on_table and pos[2] <= TABLE_TOP + BALL_RADIUS
        # Stop on landing, falling past the table or hitting a board
        if landed or (falling and pos[2] < TABLE_TOP - 0.5) or (t > 0 and hits_board(pos)):
            break
    return points


# Predicts how far forward and sideways a release would send the ball
def landing_range(p0, vel, aim):
    disc = vel[2] ** 2 + 2 * G * (p0[2] - TABLE_TOP - BALL_RADIUS)
    # The ball never reaches table height
    if disc < 0:
        return None
    t = (vel[2] + math.sqrt(disc)) / G
    dx, dy = vel[0] * t, vel[1] * t
    return dx * aim[0] + dy * aim[1], -dx * aim[1] + dy * aim[0]


# Estimates the ball's velocity from recent (time, position) samples
def estimate_velocity(history, window=0.1):
    recent = [h for h in history if history[-1][0] - h[0] <= window]
    # Use at least the last three samples
    if len(recent) < 3:
        recent = history[-3:]
    mean_t = sum(t for t, _ in recent) / len(recent)
    spread = sum((t - mean_t) ** 2 for t, _ in recent)
    # A velocity needs timestamps that advance
    if spread <= 1e-12:
        raise RuntimeError("Not enough joint-state samples to measure the release velocity")
    return tuple(sum((t - mean_t) * p[k] for t, p in recent) / spread for k in range(3))


# Rotates the ball offset from the gripper's frame into the robot's base frame
def rotated_offset(v, q):
    n = math.sqrt(q.x*q.x + q.y*q.y + q.z*q.z + q.w*q.w)
    x, y, z, w = q.x/n, q.y/n, q.z/n, q.w/n
    a, b, c = v
    tx, ty, tz = 2*(y*c-z*b), 2*(z*a-x*c), 2*(x*b-y*a)
    return (a+w*tx+y*tz-z*ty, b+w*ty+z*tx-x*tz, c+w*tz+x*ty-y*tx)


# Reads each joint's (lower, upper, max speed) from the robot description
def urdf_limits(xml_text):
    import xml.etree.ElementTree as ET
    found = {}
    # Look at every joint in the robot model
    for joint in ET.fromstring(xml_text).findall("joint"):
        name, limit = joint.get("name"), joint.find("limit")
        # Skip joints that are not part of the arm
        if name not in ARM_JOINTS or limit is None:
            continue
        # Continuous joints have no position limits
        if joint.get("type") == "continuous":
            lower, upper = -math.inf, math.inf
        else:
            lower, upper = float(limit.attrib["lower"]), float(limit.attrib["upper"])
        found[name] = (lower, upper, float(limit.get("velocity", 0)))
    # Every arm joint needs a speed limit
    if any(name not in found or found[name][2] <= 0 for name in ARM_JOINTS):
        raise RuntimeError("The robot description is missing arm joint limits")
    return [found[name] for name in ARM_JOINTS]


# Creates the (windup pose, finish pose) pairs to try
def swing_candidates(home, limits, shoulder, elbow):
    # Checks that a joint angle is safely inside its limits
    def inside(q, i):
        return limits[i][0] + 0.01 <= q[i] <= limits[i][1] - 0.01

    # Try both directions and several swing sizes
    for sign in (-1.0, 1.0):
        for back in (1.0, 0.85, 0.7, 0.55, 0.4):
            for forward in (1.0, 0.75, 0.5):
                qa, qb = list(home), list(home)
                qa[shoulder] -= sign * math.radians(WINDUP_DEG) * back
                qb[shoulder] += sign * math.radians(FOLLOW_DEG) * forward
                # Skip swings outside the shoulder limits
                if not (inside(qa, shoulder) and inside(qb, shoulder)):
                    continue
                yield qa, qb
                # Add elbow versions unless the elbow is turned off
                if elbow is None:
                    continue
                # Try full and half elbow travel, in both directions
                for scale in (1.0, 0.5):
                    for relative in (1.0, -1.0):
                        start, finish = list(qa), list(qb)
                        bend = sign * relative * math.radians(ELBOW_DEG) * 0.5 * scale
                        start[elbow], finish[elbow] = home[elbow] - bend, home[elbow] + bend
                        # Keep it only if the elbow stays in its limits
                        if inside(start, elbow) and inside(finish, elbow):
                            yield start, finish


# Plans swing timing (speed up, cruise, brake) so all joints move together
def swing_profile(qa, qb, vmax, amax, s_rel, brake_mult, dt=0.01):
    moving = [(v, a, abs(e - s)) for v, a, s, e in zip(vmax, amax, qa, qb) if abs(e - s) > 1e-6]
    # Nothing to move
    if not moving:
        raise ValueError("Zero-length swing")
    acc = min(a / d for _, a, d in moving)
    brk = acc * brake_mult
    v = min(min(v / d for v, _, d in moving),
            math.sqrt(2 * acc * s_rel), math.sqrt(2 * brk * (1 - s_rel)))
    d1, d3 = v * v / (2 * acc), v * v / (2 * brk)
    t1, tc, t3 = v / acc, (1 - d1 - d3) / v, v / brk
    total = t1 + tc + t3

    # Gives the swing progress, speed and acceleration at time t
    def at(t):
        # Speeding up
        if t <= t1:
            return 0.5 * acc * t * t, acc * t, acc
        # Constant speed
        if t <= t1 + tc:
            return d1 + v * (t - t1), v, 0.0
        u = min(t - t1 - tc, t3)
        return 1 - d3 + v * u - 0.5 * brk * u * u, v - brk * u, -brk

    times = [min(k * dt, total) for k in range(int(math.ceil(total / dt)) + 1)]
    return [(t,) + at(t) for t in times], v


# Turns the swing timing into a trajectory message the robot can run
def make_trajectory(start, finish, profile):
    from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
    from builtin_interfaces.msg import Duration
    change = [b - a for a, b in zip(start, finish)]
    trajectory = JointTrajectory()
    trajectory.joint_names = list(ARM_JOINTS)
    # One trajectory point for each time step
    for t, fraction, rate, acceleration in profile:
        point = JointTrajectoryPoint()
        point.positions = [a + fraction * d for a, d in zip(start, change)]
        point.velocities = [d * rate for d in change]
        point.accelerations = [d * acceleration for d in change]
        nanoseconds = round(t * 1e9)
        point.time_from_start = Duration(sec=nanoseconds // 10**9, nanosec=nanoseconds % 10**9)
        trajectory.points.append(point)
    return trajectory


# Waits until a condition is true, or raises an error after the timeout
def wait_for(condition, description, timeout=TIMEOUT):
    deadline = time.monotonic() + timeout
    # Keep checking until it succeeds
    while not condition():
        # Give up when time runs out
        if time.monotonic() >= deadline:
            raise RuntimeError(f"Timed out waiting for {description}")
        time.sleep(0.01)


# Loads the saved starting pose, saving the current pose if needed
def load_home(current, set_home):
    # Save a new starting pose
    if set_home or not HOME_FILE.exists():
        HOME_FILE.parent.mkdir(parents=True, exist_ok=True)
        HOME_FILE.write_text(json.dumps({"joint_names": ARM_JOINTS, "positions": current}))
        print(f"Saved the current pose as the start: {HOME_FILE}")
        return list(current)
    data = json.loads(HOME_FILE.read_text())
    positions = data.get("positions", [])
    # The saved pose must match this arm
    if data.get("joint_names") != ARM_JOINTS or len(positions) != len(ARM_JOINTS):
        raise RuntimeError("Saved pose does not match this arm; run with --set-home")
    return positions


# ----------------------------------------------------------------------------------
# The throw
# ----------------------------------------------------------------------------------
# Connects to the robot, performs one throw and cleans up
def run_throw(args):
    import rclpy
    from action_msgs.msg import GoalStatus
    from action_msgs.srv import CancelGoal
    from geometry_msgs.msg import Pose
    from moveit_msgs.action import ExecuteTrajectory
    from moveit_msgs.msg import (AttachedCollisionObject, CollisionObject, MoveItErrorCodes,
                                 PlanningScene, PlanningSceneComponents)
    from moveit_msgs.srv import ApplyPlanningScene, GetPlanningScene, GetPositionFK, GetStateValidity
    from pymoveit2 import MoveIt2
    from rcl_interfaces.srv import GetParameters
    from rclpy.action import ActionClient
    from rclpy.callback_groups import ReentrantCallbackGroup
    from rclpy.executors import MultiThreadedExecutor
    from rclpy.node import Node
    from rclpy.parameter import Parameter
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import JointState
    from shape_msgs.msg import SolidPrimitive

    rclpy.init()
    node = Node("illustrative_arm_throw", parameter_overrides=[
        Parameter("use_sim_time", Parameter.Type.BOOL, args.use_sim_time)])
    group = ReentrantCallbackGroup()
    moveit = MoveIt2(node=node, joint_names=ARM_JOINTS, base_link_name=FRAME,
                     end_effector_name=EE_LINK, group_name="arm", callback_group=group)
    gripper = None if args.no_gripper else MoveIt2(
        node=node, joint_names=[GRIPPER_JOINT], base_link_name=FRAME,
        end_effector_name=EE_LINK, group_name=GRIPPER_GROUP, callback_group=group)

    # Creates a connection to one ROS service
    def client(kind, name):
        return node.create_client(kind, name, callback_group=group)

    apply_client = client(ApplyPlanningScene, "apply_planning_scene")
    scene_client = client(GetPlanningScene, "get_planning_scene")
    fk_client = client(GetPositionFK, "compute_fk")
    validity_client = client(GetStateValidity, "check_state_validity")
    cancel_client = client(CancelGoal, "execute_trajectory/_action/cancel_goal")
    arm_client = ActionClient(node, ExecuteTrajectory, "execute_trajectory", callback_group=group)
    latest = [None]             # newest joint-state message
    motion = [None]             # future for the arm motion in progress
    gripper_thread = None
    home = None
    touch_links = [EE_LINK]

    # Saves each new joint-state message that includes the whole arm
    def receive_joints(msg):
        # Ignore messages for other joints
        if set(ARM_JOINTS).issubset(msg.name):
            latest[0] = copy.deepcopy(msg)

    node.create_subscription(JointState, "/joint_states", receive_joints,
                             qos_profile_sensor_data, callback_group=group)
    executor = MultiThreadedExecutor(num_threads=3)
    executor.add_node(node)
    spin = threading.Thread(target=executor.spin, daemon=True)
    spin.start()

    # Waits for a ROS request to finish and returns the answer
    def wait_future(future, description, timeout=TIMEOUT):
        wait_for(future.done, description, timeout)
        result = future.result()
        # An empty answer means the request failed
        if result is None:
            raise RuntimeError(f"No response for {description}")
        return result

    # Returns the current joint angles by name
    def joint_values():
        return dict(zip(latest[0].name, latest[0].position))

    # Builds a robot state with the arm set to the angles q
    def state_with(q):
        state = copy.deepcopy(latest[0])
        values = dict(zip(state.name, state.position))
        values.update(zip(ARM_JOINTS, q))
        state.name, state.position = list(values), list(values.values())
        state.velocity, state.effort = [], []
        return state

    # Finds where the ball would be for a given robot state
    def ball_position(state):
        request = GetPositionFK.Request()
        request.header.frame_id = FRAME
        request.fk_link_names = [EE_LINK]
        request.robot_state.joint_state = state
        request.robot_state.is_diff = True
        result = wait_future(fk_client.call_async(request), "forward kinematics")
        # Forward kinematics failed
        if result.error_code.val != 1:
            raise RuntimeError("compute_fk failed; check EE_LINK and FRAME")
        pose = result.pose_stamped[0].pose
        offset = rotated_offset(BALL_OFFSET, pose.orientation)
        p = pose.position
        return (p.x + offset[0], p.y + offset[1], p.z + offset[2])

    # Checks a straight move from qa to qb for collisions
    def path_is_clear(qa, qb):
        steps = max(10, int(math.ceil(max(abs(b - a) for a, b in zip(qa, qb)) / math.radians(2))))
        # Check about every 2 degrees along the path
        for k in range(steps + 1):
            request = GetStateValidity.Request()
            request.robot_state.joint_state = state_with([a + (b - a) * k / steps for a, b in zip(qa, qb)])
            request.robot_state.is_diff = True
            request.group_name = "arm"
            # Stop at the first collision
            if not wait_future(validity_client.call_async(request), "collision check").valid:
                return False
        return True

    # Sends a trajectory to the arm and returns a future for its result
    def start_motion(trajectory):
        goal = ExecuteTrajectory.Goal()
        goal.trajectory.joint_trajectory = trajectory
        motion[0] = arm_client.send_goal_async(goal)
        handle = wait_future(motion[0], "the arm to accept the motion")
        # MoveIt refused the motion
        if not handle.accepted:
            raise RuntimeError("MoveIt rejected the motion; check the move_group terminal")
        motion[0] = handle.get_result_async()
        return motion[0]

    # Waits for an arm motion to finish and checks that it worked
    def finish_motion(future, label):
        response = wait_future(future, label, 90)
        code = response.result.error_code.val
        # The controller or MoveIt reported a failure
        if response.status != GoalStatus.STATUS_SUCCEEDED or code != MoveItErrorCodes.SUCCESS:
            raise RuntimeError(f"{label} failed with MoveIt error code {code}")

    # Sends a change to the MoveIt planning scene
    def apply(world=(), attached=()):
        scene = PlanningScene()
        scene.is_diff, scene.robot_state.is_diff = True, True
        scene.world.collision_objects = list(world)
        scene.robot_state.attached_collision_objects = list(attached)
        request = ApplyPlanningScene.Request()
        request.scene = scene
        # MoveIt refused the change
        if not wait_future(apply_client.call_async(request), "scene update").success:
            raise RuntimeError("MoveIt rejected a planning-scene update")

    # Creates the ball object at a position
    def ball_object(position):
        obj = CollisionObject()
        obj.id, obj.header.frame_id = "basketball", FRAME
        obj.operation = CollisionObject.ADD
        shape = SolidPrimitive()
        shape.type, shape.dimensions = SolidPrimitive.SPHERE, [BALL_RADIUS]
        pose = Pose()
        pose.position.x, pose.position.y, pose.position.z = position
        pose.orientation.w = 1.0
        obj.primitives, obj.primitive_poses = [shape], [pose]
        return obj

    # Checks whether the ball is attached to the robot
    def ball_is_held():
        request = GetPlanningScene.Request()
        request.components.components = PlanningSceneComponents.ROBOT_STATE_ATTACHED_OBJECTS
        scene = wait_future(scene_client.call_async(request), "scene state").scene
        return any(o.object.id == "basketball" for o in scene.robot_state.attached_collision_objects)

    # Detaches the ball from the gripper and places it at a position
    def place_ball(position):
        # Detach only if the robot is holding it
        if ball_is_held():
            remove = AttachedCollisionObject()
            remove.object.id, remove.object.operation = "basketball", CollisionObject.REMOVE
            apply(attached=[remove])
        apply(world=[ball_object(position)])

    # Puts the ball back on the table
    def reset_ball():
        x, y = scene_geometry.BALL_CENTER_XY
        place_ball((x, y, TABLE_TOP + BALL_RADIUS))

    # Moves the ball to the gripper and attaches it
    def load_ball():
        apply(world=[ball_object(ball_position(latest[0]))])
        held = AttachedCollisionObject()
        held.link_name, held.touch_links = EE_LINK, touch_links
        held.object.id, held.object.operation = "basketball", CollisionObject.ADD
        apply(attached=[held])
        # Confirm the ball is attached
        if not ball_is_held():
            raise RuntimeError("MoveIt did not attach the basketball")

    # Reads the robot description (URDF) from ROS
    def fetch_urdf():
        # Either of these nodes may have it
        for owner in ("robot_state_publisher", "move_group"):
            parameters = client(GetParameters, owner + "/get_parameters")
            # Skip a node that is not running
            if not parameters.wait_for_service(timeout_sec=0.5):
                continue
            request = GetParameters.Request()
            request.names = ["robot_description"]
            values = wait_future(parameters.call_async(request), "robot description").values
            # Return the first description found
            if values and values[0].string_value:
                return values[0].string_value
        raise RuntimeError("Could not read robot_description")

    # Finds the finger links that are allowed to touch the ball
    def find_gripper_links(urdf):
        import xml.etree.ElementTree as ET
        # Look through every link in the robot
        for link in ET.fromstring(urdf).findall("link"):
            name = link.get("name", "")
            # Keep links that belong to the gripper
            if name != EE_LINK and any(w in name.lower() for w in ("finger", "gripper", "knuckle")):
                touch_links.append(name)

    # Moves only the shoulder and elbow back to the starting pose
    def reset_arm(limits):
        start = [joint_values()[name] for name in ARM_JOINTS]
        change = [abs(a - b) for a, b in zip(start, home)]
        # Already at the start
        if max(change) < 0.005:
            return
        swing_joints = [SHOULDER] if args.no_elbow else [SHOULDER, ELBOW]
        # Refuse to fold other joints
        if any(d > 0.02 for name, d in zip(ARM_JOINTS, change) if name not in swing_joints):
            raise RuntimeError("Position the arm in the straight pose and run with --set-home")
        # Do not move through an obstacle
        if not path_is_clear(start, home):
            raise RuntimeError("The return to the starting pose is blocked")
        vmax = [limit[2] for limit in limits]
        profile, _ = swing_profile(start, home, vmax, [ACCEL_FACTOR * v for v in vmax], 0.5, 1.0)
        finish_motion(start_motion(make_trajectory(start, home, profile)), "Arm reset")

    # Opens the gripper fingers (runs in the background)
    def open_gripper():
        try:
            future = gripper.plan_async(joint_positions=[GRIPPER_OPEN], joint_names=[GRIPPER_JOINT],
                                        start_joint_state=latest[0])
            wait_future(future, "gripper plan", 30)
            plan = gripper.get_trajectory(future)
            # Only move if a plan was found
            if plan is not None:
                gripper.execute(plan)
                gripper.wait_until_executed()
        except Exception as error:
            print(f"Gripper did not open: {error}")

    # Tries each swing and returns the safe one that throws farthest
    def find_best_swing(limits, vmax, amax):
        shoulder = ARM_JOINTS.index(SHOULDER)
        elbow = None if args.no_elbow else ARM_JOINTS.index(ELBOW)
        dx, dy = HOOP_CENTER[0] - RELEASE_TARGET[0], HOOP_CENTER[1] - RELEASE_TARGET[1]
        aim = (dx / math.hypot(dx, dy), dy / math.hypot(dx, dy))
        best, best_range = None, 0.0
        # Evaluate every candidate
        for qa, qb in swing_candidates(home, limits, shoulder, elbow):
            _, rate = swing_profile(qa, qb, vmax, amax, RELEASE_FRAC, BRAKE_MULT, dt=1.0)
            q_release = [a + RELEASE_FRAC * (b - a) for a, b in zip(qa, qb)]
            speeds = [(b - a) * rate for a, b in zip(qa, qb)]
            h = 0.002
            after = ball_position(state_with([q + h * w for q, w in zip(q_release, speeds)]))
            before = ball_position(state_with([q - h * w for q, w in zip(q_release, speeds)]))
            velocity = tuple((a - b) / (2 * h) for a, b in zip(after, before))
            position = tuple((a + b) / 2 for a, b in zip(after, before))
            # Release must be above the table and moving upward
            if position[2] < TABLE_TOP + 0.05 or velocity[2] < 0:
                continue
            landing = landing_range(position, velocity, aim)
            # Must beat the best distance so far
            if landing is None or landing[0] <= best_range:
                continue
            # Must be aimed close enough to the hoop
            if abs(landing[1]) > landing[0] * math.tan(math.radians(MAX_YAW)):
                continue
            # Must be collision-free
            if path_is_clear(home, qa) and path_is_clear(qa, qb):
                best, best_range = (qa, qb), landing[0]
        # No swing worked
        if best is None:
            raise RuntimeError("No safe upward throw toward the hoop was found")
        print(f"Best swing: predicted range {best_range:.2f} m")
        return best

    # Winds up, swings, releases the ball and shows its flight
    def throw(limits):
        nonlocal gripper_thread
        vmax = [VEL_SCALE * limit[2] for limit in limits]
        amax = [ACCEL_FACTOR * v for v in vmax]
        qa, qb = find_best_swing(limits, vmax, amax)

        windup_vmax = [limit[2] for limit in limits]
        windup, _ = swing_profile(home, qa, windup_vmax, [ACCEL_FACTOR * v for v in windup_vmax], 0.5, 1.0)
        finish_motion(start_motion(make_trajectory(home, qa, windup)), "Windup")
        time.sleep(WINDUP_PAUSE)

        samples, rate = swing_profile(qa, qb, vmax, amax, RELEASE_FRAC, BRAKE_MULT)
        delta = [b - a for a, b in zip(qa, qb)]
        swing = start_motion(make_trajectory(qa, qb, samples))
        records, progress = [], 0.0
        deadline = time.monotonic() + 30
        # Watch the joints until the release point
        while progress < RELEASE_FRAC - rate * RELEASE_LATENCY:
            # The swing stopped early or took too long
            if swing.done() or time.monotonic() > deadline:
                raise RuntimeError("The swing never reached the release point")
            state = latest[0]
            stamp = state.header.stamp.sec + state.header.stamp.nanosec * 1e-9
            stamp = stamp if stamp > 0 else time.monotonic()
            # Record only new samples
            if not records or stamp > records[-1][0]:
                records.append((stamp, state))
            values = joint_values()
            progress = sum((values[n] - a) * d for n, a, d in zip(ARM_JOINTS, qa, delta)) / sum(d * d for d in delta)
            # Open the fingers slightly before release
            if gripper and not gripper_thread and progress >= RELEASE_FRAC - rate * GRIPPER_LEAD:
                gripper_thread = threading.Thread(target=open_gripper, daemon=True)
                gripper_thread.start()
            time.sleep(0.002)

        launch_position = ball_position(records[-1][1])
        place_ball(launch_position)
        history = [(stamp, ball_position(state)) for stamp, state in records[-8:]]
        velocity = estimate_velocity(history)
        speed = math.sqrt(sum(c * c for c in velocity))
        print(f"Released at {speed:.2f} m/s")

        start_time = time.monotonic()
        # Show the ball flying with the measured velocity
        for t, position in simulate_flight(launch_position, velocity):
            time.sleep(max(0.0, start_time + t / PLAYBACK_SPEED - time.monotonic()))
            moveit.move_collision(id="basketball", position=position,
                                  quat_xyzw=(0.0, 0.0, 0.0, 1.0), frame_id=FRAME)
        finish_motion(swing, "Swing")
        time.sleep(FINISH_PAUSE)

    # Cancels any arm motion and waits for it to stop
    def stop_arm():
        wait_future(cancel_client.call_async(CancelGoal.Request()), "cancel")
        # Nothing was sent
        if motion[0] is None:
            return
        result = wait_future(motion[0], "the arm to stop")
        # A late-accepted goal must also be cancelled
        if getattr(result, "accepted", False):
            result.cancel_goal_async()
            wait_future(result.get_result_async(), "the arm to stop")

    limits = None
    try:
        # Wait for every service and the first joint state
        for service in (apply_client, scene_client, fk_client, validity_client, cancel_client):
            wait_for(service.service_is_ready, service.srv_name)
        wait_for(arm_client.server_is_ready, "execute_trajectory")
        wait_for(lambda: latest[0] is not None, "/joint_states")
        # In simulation, also wait for the clock to start
        if args.use_sim_time:
            wait_for(lambda: node.get_clock().now().nanoseconds > 0, "/clock")
        stop_arm()
        reset_ball()
        urdf = fetch_urdf()
        limits = urdf_limits(urdf)
        find_gripper_links(urdf)
        home = load_home([joint_values()[name] for name in ARM_JOINTS], args.set_home)
        # The starting pose must be within the joint limits
        if any(not lo <= q <= hi for q, (lo, hi, _) in zip(home, limits)):
            raise RuntimeError("The saved pose is outside the joint limits")
        reset_arm(limits)
        load_ball()
        throw(limits)
    finally:
        try:
            # Clean up only if setup got far enough to move things
            if limits is not None:
                stop_arm()
                # Let the gripper finish
                if gripper_thread:
                    gripper_thread.join(timeout=30)
                reset_ball()
                # Return the arm if a starting pose is known
                if home is not None:
                    reset_arm(limits)
        except Exception as error:
            print(f"Cleanup could not finish: {error}")
        finally:
            executor.shutdown(timeout_sec=10.0)
            spin.join(timeout=5)
            node.destroy_node()
            rclpy.try_shutdown()


# Reads the command-line options and starts the throw
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--simple-throw", "--max-throw", action="store_true", help="Optional")
    parser.add_argument("--set-home", action="store_true", help="Save the current pose as the start")
    parser.add_argument("--no-elbow", action="store_true", help="Swing the shoulder only")
    parser.add_argument("--no-gripper", action="store_true", help="Skip finger commands")
    parser.add_argument("--use-sim-time", action="store_true", help="Use the simulation clock")
    args = parser.parse_args()
    try:
        run_throw(args)
    except KeyboardInterrupt:
        print("Interrupted.")
    except (RuntimeError, ValueError) as error:
        parser.exit(1, f"throw_check: {error}\n")


# Run main() when this file is executed
if __name__ == "__main__":
    main()