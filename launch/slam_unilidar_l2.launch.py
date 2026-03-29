from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    rviz_arg = DeclareLaunchArgument(
        "rviz", default_value="true", description="Launch RViz."
    )
    time_lag_arg = DeclareLaunchArgument(
        "time_lag_imu_to_lidar",
        default_value="-0.005",
        description="IMU to lidar time offset tuned for the overlap bag.",
    )

    point_lio_node = Node(
        package="point_lio",
        executable="pointlio_mapping",
        name="laserMapping",
        output="screen",
        parameters=[
            PathJoinSubstitution(
                [FindPackageShare("point_lio"), "config", "unilidar_l2.yaml"]
            ),
            {
                "common.time_lag_imu_to_lidar": LaunchConfiguration("time_lag_imu_to_lidar"),
                "mapping.extrinsic_R": [
                    1.0, 0.0, 0.0,
                    0.0, 1.0, 0.0,
                    0.0, 0.0, 1.0,
                ],
                "use_imu_as_input": False,
                "prop_at_freq_of_imu": True,
                "check_satu": True,
                "init_map_size": 10,
                "point_filter_num": 1,
                "space_down_sample": True,
                "filter_size_surf": 0.1,
                "filter_size_map": 0.1,
                "cube_side_length": 1000.0,
                "runtime_pos_log_enable": True,
            },
        ],
    )

    backend_node = Node(
        package="point_lio_slam",
        executable="pointlio_slam_backend",
        name="point_lio_slam_backend",
        output="screen",
        parameters=[
            PathJoinSubstitution(
                [FindPackageShare("point_lio_slam"), "config", "slam_backend.yaml"]
            )
        ],
    )

    rviz_node = Node(
        package="rviz2",
        executable="rviz2",
        name="rviz",
        arguments=[
            "-d",
            PathJoinSubstitution(
                [FindPackageShare("point_lio"), "rviz_cfg", "loam_livox.rviz"]
            ),
        ],
        condition=IfCondition(LaunchConfiguration("rviz")),
        prefix="nice",
    )

    return LaunchDescription([rviz_arg, time_lag_arg, point_lio_node, backend_node, rviz_node])
