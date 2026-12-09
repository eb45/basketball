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
| 6 | `ros2 run basketball_moveit spawn_hoop` |
| 7 | `ros2 run basketball_moveit toss` |

`spawn_hoop` adds the hoop to Gazebo and MoveIt, and a ball the gripper can hold and let go of. Wait for `the gripper hold is ready`. If it prints `WARNING: Gazebo did not confirm the gripper hold` instead, restart the sim: `toss` cannot hold the ball without it (this happens on some starts).

`toss` finds the ball with the camera, grabs it, throws, and prints whether it went in (`Ball crossed rim height ... MADE`). Add `--dry-run` to only plan and check the throw, without moving.

- `--max-joint-speed` defaults to 1.0 rad/s, the real Gen3 Lite's limit for joints 1 to 5 (Kinova user guide). That limits the plan; the speed measured at release has read up to 1.11 in a slow sim. 1.6 (the URDF's limit) works in the sim but not on the real arm.
- The default hoop (`--y 0.50 --rim-z 0.25`) and the default arc go together: the ball leaves almost level and flies 58 cm across. `--windup` and `--follow-through` (shoulder, elbow, wrist in rad) change the arc. At 1.0 rad/s a farther hoop has to be lower: `--y 0.70` only planned at `--rim-z 0.08`. For a 1 m shot, sim only: `spawn_hoop --y 0.70 --rim-z 0.40`, then `toss --max-joint-speed 1.6`.
- To throw again, replace the ball (moving it with `set_pose` does not stop it rolling), then run `toss`. Give `spawn_hoop` the same `--y` and `--rim-z` as before if you changed them:
  ```bash
  gz service -s /world/empty/remove --reqtype gz.msgs.Entity --reptype gz.msgs.Boolean --timeout 5000 --req 'name: "gz_ball", type: MODEL'
  ros2 run basketball_moveit spawn_hoop --new-ball
  ```

Tested with terminal 1's full station and court: the default shot and the 1 m shot each went in on the first throw tried. Earlier, with a stand-in table and the previous default arc (`--windup 1.50 -0.30 -0.30 --follow-through 0.00 0.60 0.60`) and rim height (`--rim-z 0.08`): with the hoop at `--y 0.35` the ball went in from 4 of 4 start spots at 1.6 rad/s and 3 of 3 at 1.0 rad/s, and at `--y 0.70`, with the arc that is now the default, it went in on the one throw tried.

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