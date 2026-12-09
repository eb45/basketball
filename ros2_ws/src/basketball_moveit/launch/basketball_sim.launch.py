"""Basketball simulation: the midterm station and arm, without the pen."""

import os
import xml.etree.ElementTree as ET

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import ExecuteProcess, IncludeLaunchDescription, TimerAction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare
import xml.etree.ElementTree as ET

from whiteboard_setup.station import STATION_MODEL, station_sdf

CAMERA_POSE = ("pose: {position: {x: -0.75, y: -1.05, z: 1.05}, "
               "orientation: {x: -0.0588, y: 0.1468, z: 0.3672, w: 0.9166}}")

def duke_station_sdf():

    root = ET.fromstring(station_sdf())
    link = root.find("./model/link")

    court_path = os.path.join(
        get_package_share_directory("basketball_moveit"), "models", "duke_court")

    court = ET.fromstring(f"""
        <visual name="duke_court">
            <pose>-0.212 0 0.2374 0 0 0</pose>

            <geometry>
                <mesh>
                    <uri>file://{court_path}/court.obj</uri>
                    <scale>1 1 1</scale>
                </mesh>
            </geometry>

            <material>
                <ambient>1 1 1 1</ambient>
                <diffuse>1 1 1 1</diffuse>
                <pbr>
                    <metal>
                        <albedo_map>{court_path}/court.png</albedo_map>
                        <roughness>0.7</roughness>
                        <metalness>0.0</metalness>
                    </metal>
                </pbr>
            </material>
        </visual>
    """)

    link.append(court)

    return ET.tostring(root, encoding="unicode")

def generate_launch_description() -> LaunchDescription:
    kinova = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            [FindPackageShare("kortex_bringup"), "/launch/kortex_sim_control.launch.py"]),
        launch_arguments={
            "sim_gazebo": "true",
            "robot_type": "gen3_lite",
            "gripper": "gen3_lite_2f",
            "robot_name": "gen3_lite",
            "dof": "6",
            "launch_rviz": "false",
            "use_sim_time": "true",
            "robot_controller": "joint_trajectory_controller",
        }.items(),
    )
    station = Node(
        package="ros_gz_sim",
        executable="create",
        arguments=["-string", duke_station_sdf(), "-name", STATION_MODEL, "-allow_renaming", "false"],
        output="screen",
    )
    scene = Node(package="whiteboard_setup", executable="whiteboard_scene", output="screen",
                 parameters=[{"watch": True, "use_sim_time": True}])
    camera = ExecuteProcess(
        cmd=["bash", "-c",
             "for i in $(seq 30); do gz service -s /gui/move_to/pose --reqtype gz.msgs.GUICamera "
             "--reptype gz.msgs.Boolean --timeout 2000 "
             f"--req '{CAMERA_POSE}' 2>/dev/null | grep -q true && exit 0; sleep 2; done"],
    )
    return LaunchDescription([
        kinova,
        TimerAction(period=5.0, actions=[station]),
        TimerAction(period=8.0, actions=[camera, scene]),
    ])