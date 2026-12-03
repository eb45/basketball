# Basketball Scene (Kinova Gen3 Lite, ROS 2 Jazzy)

Overhead camera + ball detector + MoveIt planning scene. Runs in the course Docker image.

## Setup (once)

On the VM:
```bash
cd ~/workspaces && git clone https://github.com/eb45/basketball.git
xhost +local:
docker run --rm -it --name kinova --net=host --gpus all -e DISPLAY=$DISPLAY -e ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST -v /tmp/.X11-unix:/tmp/.X11-unix:ro -v ~/workspaces:/root/workspaces ghcr.io/mems-intro-to-robotics/mems-robotics-toolkit:kinova-jazzy-latest
```

In the container:
```bash
cd /root/workspaces/basketball/ros2_ws
colcon build --symlink-install
source install/setup.bash
```

## Run

Terminal 1 is the container from `docker run`. For terminals 2 to 7, run this on the VM first:
```bash
docker exec -it kinova bash
cd /root/workspaces/basketball/ros2_ws && source install/setup.bash
```

| # | Command |
|---|---|
| 1 | `ros2 launch basketball_moveit basketball_sim.launch.py` |
| 2 | `kinova-sim-moveit` |
| 3 | `ros2 run basketball_moveit spawn_overhead_camera` |
| 4 | `ros2 run basketball_moveit ball_detector` |
| 5 | `ros2 run rqt_image_view rqt_image_view /ball_detector/debug` |
| 6 | `ros2 run basketball_moveit check_ball --trials 5` |
| 7 | `ros2 run basketball_moveit basketball_scene`|
| 8 | `ros2 run basketball_moveit throw_check --simple-throw`|

Start them in order, and wait for Gazebo to finish loading before terminal 3.

## Toss the ball into the hoop (sim)

The arm picks up the ball, winds back over its shoulder, and throws it into a hoop. Start terminals 1 to 5 as above, but not 6 to 8: `basketball_scene` puts its own hoop in the MoveIt scene, in the way of this one. Then:

| # | Command |
|---|---|
| 6 | `ros2 run basketball_moveit spawn_hoop --y 0.70` |
| 7 | `ros2 run basketball_moveit toss --max-joint-speed 1.0 --windup 1.00 -1.00 -1.00 --follow-through -0.70 0.70 0.70` |

`spawn_hoop` adds the hoop to Gazebo and MoveIt, and a ball the gripper can hold and let go of. Wait for `the gripper hold is ready`. If it prints `WARNING: Gazebo did not confirm the gripper hold` instead, restart the sim: `toss` cannot hold the ball without it (this happens on some starts).

`toss` finds the ball with the camera, grabs it, throws, and prints whether it went in (`Ball crossed rim height ... MADE`). Add `--dry-run` to only plan and check the throw, without moving.

- `--max-joint-speed 1.0` keeps every joint at or under 1.0 rad/s, the real Gen3 Lite's limit for joints 1 to 5 (Kinova user guide). Without it the planner uses the URDF's 1.6 rad/s, which works in the sim but not on the real arm.
- `--windup` and `--follow-through` (shoulder, elbow, wrist in rad) set the throwing arc. These values swing all three joints, which is what reaches a hoop at `--y 0.70` (0.79 m from the base) under 1.0 rad/s. A hoop at `--y 0.35` also works with the default arc (leave both flags out). At 1.0 rad/s, `--y 0.80` and farther could not be planned.
- One throw per start: after a throw the ball is somewhere past the hoop. Restart the sim, or put the ball back on its spot in Gazebo, wait until it stops rolling, and run `toss` again:
  ```bash
  gz service -s /world/empty/set_pose --reqtype gz.msgs.Pose --reptype gz.msgs.Boolean --timeout 3000 --req 'name: "gz_ball", position: {x: 0.24, y: 0.0, z: 0.2773}'
  ```

Tested in Gazebo with a stand-in table at the station's table height, not yet with terminal 1's full station: with the hoop at `--y 0.35` the ball went in from 4 of 4 start spots at 1.6 rad/s and 3 of 3 at 1.0 rad/s, and at `--y 0.70` it went in on the one throw tried.

Before the real arm: the arm stops sharply after letting go (about 16 rad/s²; `--brake` sets it), and the real arm's acceleration limit has not been checked. On the real arm, opening the fingers is the release, so `--overhead-lead` and `--release-advance` will need tuning there. `toss --help` lists every option.

## RViz

Set Fixed Frame to `base_link`. Then Add > By topic > `/ball_marker` as Marker.

The camera image is shown in terminal 5 (`rqt_image_view`) instead of RViz, because RViz closes when an Image display is added. The marker display is lost when RViz closes. Use File > Save Config As to keep it.

## Topics

| Topic | Content |
|---|---|
| `/overhead_camera/image` | Raw camera image |
| `/ball_position` | Ball position in `base_link`, meters |
| `/ball_marker` | Orange sphere for RViz |
| `/ball_detector/debug` | Annotated image |