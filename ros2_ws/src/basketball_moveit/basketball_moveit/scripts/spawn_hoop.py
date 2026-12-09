import argparse
import math
import sys
import threading
import time

from basketball_moveit.scripts import vision
from basketball_moveit.scripts.basketball_scene import (
    ARM_JOINTS,
    FRAME,
    HOOP_INNER_DIAMETER,
    RIM_THICKNESS,
)
from basketball_moveit.scripts.spawn_overhead_camera import BASE_Z_WORLD

WORLD = "empty"
ROBOT_MODEL = "gen3_lite"
BALL_MODEL = "gz_ball"
HOOP_MODEL = "hoop"
GRIP_LINK = "end_effector_link"
BASE_Z = BASE_Z_WORLD  # Gazebo world z of base_link

# Ball: Emma's size and color, now with mass.
BALL_RADIUS = vision.BALL_DIAMETER / 2
BALL_MASS = 0.05  # kg
BALL_REST_Z = vision.TABLE_TOP_Z + BALL_RADIUS  # base_link

# Hoop: Emma's rim size; position chosen for the toss.
RIM_INNER_RADIUS = HOOP_INNER_DIAMETER / 2
RIM_TUBE = RIM_THICKNESS
RIM_RADIUS = RIM_INNER_RADIUS + RIM_TUBE / 2  # centerline
RIM_SEGMENTS = 16
RIM_RGB = "0.8 0.0 0.0"  # red: outside the detector's orange hue range
BOARD_FACE_X = 0.55  # midterm whiteboard surface (whiteboard_setup.station.BOARD_X)
BOARD_THICKNESS = 0.02
BOARD_WIDTH = 1.016
BOARD_HEIGHT = 0.914  # above the tabletop
BACKBOARD = (0.01, 0.30, 0.20)  # thickness, width, height
BACKBOARD_BELOW_RIM = 0.05
RIM_GAP = 0.03  # rim to backboard
# Matched to toss.py's default arc: a nearly level throw, 58 cm across from the
# release, at 0.96 rad/s. The backboard hangs 14 cm past the whiteboard's edge.
DEFAULT_Y = 0.50
DEFAULT_RIM_Z = 0.25  # 31 cm above the tabletop

HOLD_ATTACH = "/basketball/hold/attach"
HOLD_DETACH = "/basketball/hold/detach"
HOLD_STATE = "/basketball/hold/state"


def hoop_center(y=DEFAULT_Y, rim_z=DEFAULT_RIM_Z):
    """Rim center in base_link, with the rim against the backboard."""
    return (BOARD_FACE_X - BACKBOARD[0] - RIM_GAP - RIM_RADIUS, y, rim_z)


def hoop_pieces(center):
    """Each box of the hoop: (id, size, center in base_link, yaw, rgb)."""
    cx, cy, cz = center
    pieces = []
    chord = 2 * RIM_RADIUS * math.sin(math.pi / RIM_SEGMENTS) * 1.05  # overlap the joints
    for i in range(RIM_SEGMENTS):
        a = 2 * math.pi * i / RIM_SEGMENTS
        pieces.append((f"hoop_rim_{i:02d}", (RIM_TUBE, chord, RIM_TUBE),
                       (cx + RIM_RADIUS * math.cos(a), cy + RIM_RADIUS * math.sin(a), cz), a, RIM_RGB))
    t, w, h = BACKBOARD
    bottom = cz - BACKBOARD_BELOW_RIM
    pieces.append(("backboard", BACKBOARD, (BOARD_FACE_X - t / 2, cy, bottom + h / 2), 0.0,
                   "0.95 0.95 0.95"))
    pieces.append(("hoop_bracket", (RIM_GAP + RIM_TUBE, 0.03, RIM_TUBE),
                   (cx + RIM_RADIUS + RIM_GAP / 2, cy, cz), 0.0, RIM_RGB))
    return pieces


# --------------------------------------------------------------------- SDF

def _material(rgb):
    return f"<material><ambient>{rgb} 1</ambient><diffuse>{rgb} 1</diffuse></material>"


def hoop_sdf(center):
    """Static hoop model whose origin is the rim center."""
    cx, cy, cz = center
    shapes = []
    for name, (sx, sy, sz), (x, y, z), yaw, rgb in hoop_pieces(center):
        pose = f"<pose>{x - cx} {y - cy} {z - cz} 0 0 {yaw}</pose>"
        box = f"<geometry><box><size>{sx} {sy} {sz}</size></box></geometry>"
        shapes.append(f"<collision name='{name}'>{pose}{box}</collision>")
        shapes.append(f"<visual name='{name}'>{pose}{box}{_material(rgb)}</visual>")
    return (f"<?xml version='1.0'?><sdf version='1.8'><model name='{HOOP_MODEL}'>"
            f"<static>true</static><link name='link'>{''.join(shapes)}</link></model></sdf>")


def ball_sdf():
    r, m = BALL_RADIUS, BALL_MASS
    inertia = 2.0 / 5.0 * m * r * r
    return (
        f"<?xml version='1.0'?><sdf version='1.8'><model name='{BALL_MODEL}'><link name='link'>"
        f"<inertial><mass>{m}</mass><inertia><ixx>{inertia}</ixx><iyy>{inertia}</iyy>"
        f"<izz>{inertia}</izz><ixy>0</ixy><ixz>0</ixz><iyz>0</iyz></inertia></inertial>"
        f"<collision name='c'><geometry><sphere><radius>{r}</radius></sphere></geometry>"
        "<surface><friction><ode><mu>2.0</mu><mu2>2.0</mu2></ode></friction>"
        "<contact><ode><kp>1e5</kp><kd>10.0</kd><max_vel>0.10</max_vel>"
        "<min_depth>1e-5</min_depth></ode></contact></surface></collision>"
        f"<visual name='v'><geometry><sphere><radius>{r}</radius></sphere></geometry>"
        f"{_material('1 0.45 0')}</visual>"
        # Rolling resistance, so the ball does not roll forever on the table.
        "<velocity_decay><linear>0.0</linear><angular>0.05</angular></velocity_decay>"
        "</link></model></sdf>"
    )


# ------------------------------------------------------------------ Gazebo

class Gazebo:
    """Gazebo through its own transport library. Raises ImportError without it."""

    def __init__(self, world=WORLD):
        from gz.msgs10.pose_v_pb2 import Pose_V
        from gz.msgs10.stringmsg_pb2 import StringMsg
        from gz.msgs10.empty_pb2 import Empty
        from gz.transport13 import Node

        self.world = world
        self.node = Node()
        self.poses = {}  # name -> (id, x, y, z), world frame for models
        self.sim_time = 0.0  # seconds, from the latest poses
        self.attached = None
        self.node.subscribe(Pose_V, f"/world/{world}/pose/info", self._on_poses)
        self.node.subscribe(StringMsg, HOLD_STATE, self._on_hold_state)
        self._Empty = Empty
        self._attach_pub = self.node.advertise(HOLD_ATTACH, Empty)
        self._detach_pub = self.node.advertise(HOLD_DETACH, Empty)

    def _on_poses(self, msg):
        self.sim_time = msg.header.stamp.sec + msg.header.stamp.nsec * 1e-9
        self.poses = {p.name: (p.id, p.position.x, p.position.y, p.position.z) for p in msg.pose}

    def _on_hold_state(self, msg):
        self.attached = msg.data.strip().lower() == "attached"

    def wait_poses(self, timeout=3.0):
        deadline = time.time() + timeout
        while not self.poses and time.time() < deadline:
            time.sleep(0.05)
        return bool(self.poses)

    def model_xyz(self, name):
        """A model's position in base_link, or None."""
        pose = self.poses.get(name)
        return None if pose is None else (pose[1], pose[2], pose[3] - BASE_Z)

    def _request(self, service, request, request_type, timeout_ms=1000):
        """Send a Gazebo service request. In this container the Python binding
        does not receive the reply (it times out even when Gazebo carries the
        request out), so callers check the result in the poses instead."""
        from gz.msgs10.boolean_pb2 import Boolean
        self.node.request(f"/world/{self.world}/{service}", request, request_type, Boolean, timeout_ms)

    def _wait_for(self, condition, timeout=10.0):
        deadline = time.time() + timeout
        while time.time() < deadline:
            if condition():
                return True
            time.sleep(0.1)
        return False

    def create(self, name, sdf, xyz):
        """Spawn a model at xyz in base_link; True once Gazebo reports it."""
        from gz.msgs10.entity_factory_pb2 import EntityFactory
        request = EntityFactory()
        request.sdf = sdf
        request.name = name
        request.allow_renaming = False
        request.pose.position.x, request.pose.position.y = xyz[0], xyz[1]
        request.pose.position.z = xyz[2] + BASE_Z
        request.pose.orientation.w = 1.0
        self._request("create", request, EntityFactory)
        return self._wait_for(lambda: name in self.poses)

    def remove(self, name):
        """Remove a model; True once Gazebo no longer reports it."""
        from gz.msgs10.entity_pb2 import Entity
        request = Entity()
        request.name = name
        request.type = Entity.MODEL
        self._request("remove", request, Entity)
        return self._wait_for(lambda: name not in self.poses)

    def set_pose(self, name, xyz):
        """Move a model to xyz in base_link."""
        from gz.msgs10.pose_pb2 import Pose
        request = Pose()
        request.name = name
        request.position.x, request.position.y = xyz[0], xyz[1]
        request.position.z = xyz[2] + BASE_Z
        request.orientation.w = 1.0
        self._request("set_pose", request, Pose)
        return self._wait_for(lambda: (p := self.model_xyz(name)) is not None
                              and math.dist(p, xyz) < 0.02, timeout=5.0)

    def add_hold(self):
        """Give the arm a DetachableJoint to the ball. Gazebo attaches it at
        once, so it is released straight away; attach() holds the ball again."""
        from gz.msgs10.boolean_pb2 import Boolean
        from gz.msgs10.entity_plugin_v_pb2 import EntityPlugin_V
        robot = self.poses.get(ROBOT_MODEL)
        if robot is None:
            return False
        request = EntityPlugin_V()
        request.entity.id = robot[0]
        plugin = request.plugins.add()
        plugin.name = "gz::sim::systems::DetachableJoint"
        plugin.filename = "gz-sim-detachable-joint-system"
        plugin.innerxml = (
            f"<parent_link>{GRIP_LINK}</parent_link><child_model>{BALL_MODEL}</child_model>"
            f"<child_link>link</child_link><detach_topic>{HOLD_DETACH}</detach_topic>"
            f"<attach_topic>{HOLD_ATTACH}</attach_topic><output_topic>{HOLD_STATE}</output_topic>"
        )
        self.node.request(f"/world/{self.world}/entity/system/add", request,
                          EntityPlugin_V, Boolean, 1000)
        if not self.wait_attached(True, timeout=10.0):
            return False
        return self.detach()

    def wait_attached(self, attached, timeout=5.0):
        deadline = time.time() + timeout
        while time.time() < deadline:
            if self.attached == attached:
                return True
            time.sleep(0.02)
        return False

    def attach(self):
        self._attach_pub.publish(self._Empty())
        return self.wait_attached(True)

    def detach(self, wait=True):
        for _ in range(3):
            self._detach_pub.publish(self._Empty())
        return self.wait_attached(False) if wait else True


# ------------------------------------------------------------------ MoveIt

def update_planning_scene(center, timeout=10.0):
    """Write the hoop, the Gazebo whiteboard, and the ball into MoveIt."""
    import rclpy
    from moveit_msgs.srv import GetPositionFK
    from pymoveit2 import MoveIt2
    from rclpy.executors import SingleThreadedExecutor
    from rclpy.node import Node

    rclpy.init()
    node = Node("spawn_hoop")
    moveit2 = MoveIt2(node=node, joint_names=ARM_JOINTS, base_link_name=FRAME,
                      end_effector_name="end_effector_link", group_name="arm")
    executor = SingleThreadedExecutor()
    executor.add_node(node)
    threading.Thread(target=executor.spin, daemon=True).start()
    try:
        if not node.create_client(GetPositionFK, "compute_fk").wait_for_service(timeout_sec=timeout):
            print("MoveIt is not running: skipped the planning scene.")
            return
        time.sleep(1.0)  # let the collision-object publisher connect
        for name, size, xyz, yaw, _rgb in hoop_pieces(center):
            moveit2.add_collision_box(id=name, size=size, position=xyz,
                                      quat_xyzw=(0.0, 0.0, math.sin(yaw / 2), math.cos(yaw / 2)),
                                      frame_id=FRAME)
        moveit2.add_collision_box(
            id="whiteboard", size=(BOARD_THICKNESS, BOARD_WIDTH, BOARD_HEIGHT),
            position=(BOARD_FACE_X + BOARD_THICKNESS / 2, 0.0, vision.TABLE_TOP_Z + BOARD_HEIGHT / 2),
            quat_xyzw=(0.0, 0.0, 0.0, 1.0), frame_id=FRAME)
        moveit2.add_collision_sphere(id="basketball", radius=BALL_RADIUS,
                                     position=(*vision.BALL_XY, BALL_REST_Z), frame_id=FRAME)
        time.sleep(1.0)
        print("Planning scene: hoop, whiteboard, and an 80 mm 'basketball' updated.")
    finally:
        executor.shutdown()
        node.destroy_node()
        rclpy.try_shutdown()


def main():
    parser = argparse.ArgumentParser(description="Spawn the hoop and a throwable ball in Gazebo, and the hoop in the MoveIt scene.")
    parser.add_argument("--y", type=float, default=DEFAULT_Y, help="rim center y, base_link (m)")
    parser.add_argument("--rim-z", type=float, default=DEFAULT_RIM_Z, help="rim height, base_link (m)")
    parser.add_argument("--no-moveit", action="store_true", help="only change Gazebo")
    parser.add_argument("--new-ball", action="store_true",
                        help="remake the ball and its hold even though a hoop exists")
    args, _ = parser.parse_known_args()

    center = hoop_center(args.y, args.rim_z)
    gz = Gazebo()
    if not gz.wait_poses():
        sys.exit("No poses from Gazebo. Is basketball_sim.launch.py running?")
    time.sleep(0.5)  # a full set of poses

    first_time = HOOP_MODEL not in gz.poses
    if not first_time and not gz.remove(HOOP_MODEL):
        sys.exit("Gazebo did not remove the old hoop.")
    if not gz.create(HOOP_MODEL, hoop_sdf(center), center):
        sys.exit("Gazebo did not add the hoop.")
    print(f"Hoop rim center at x={center[0]:.3f} y={center[1]:.3f} z={center[2]:.3f} (base_link).")

    if first_time or args.new_ball:
        ball = gz.model_xyz(BALL_MODEL)
        xy = ball[:2] if ball else vision.BALL_XY
        if ball and not gz.remove(BALL_MODEL):
            sys.exit("Gazebo did not remove the old ball.")
        if not gz.create(BALL_MODEL, ball_sdf(), (xy[0], xy[1], BALL_REST_Z + 0.001)):
            sys.exit("Gazebo did not add the ball.")
        if gz.add_hold():
            print("Ball now has mass; the gripper hold is ready (released).")
        else:
            print("WARNING: Gazebo did not confirm the gripper hold. toss.py will not be able "
                  "to hold the ball in the simulation.")
    else:
        print("Ball and hold already set up; left as they are (--new-ball remakes them).")

    if not args.no_moveit:
        update_planning_scene(center)


if __name__ == "__main__":
    main()
