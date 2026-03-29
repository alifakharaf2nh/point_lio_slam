cmake_minimum_required(VERSION 3.8)
project(point_lio_slam)

if(NOT CMAKE_CXX_STANDARD)
  set(CMAKE_CXX_STANDARD 17)
endif()

find_package(ament_cmake REQUIRED)
find_package(Eigen3 REQUIRED)
find_package(GTSAM REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(nav_msgs REQUIRED)
find_package(PCL REQUIRED COMPONENTS common filters registration)
find_package(pcl_conversions REQUIRED)
find_package(rclcpp REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(visualization_msgs REQUIRED)

include_directories(
  include
  ${EIGEN3_INCLUDE_DIR}
  ${GTSAM_INCLUDE_DIR}
  ${PCL_INCLUDE_DIRS}
)

add_executable(pointlio_slam_backend
  src/scan_context.cpp
  src/slam_backend.cpp
)

ament_target_dependencies(pointlio_slam_backend
  geometry_msgs
  nav_msgs
  pcl_conversions
  rclcpp
  sensor_msgs
  visualization_msgs
)
target_link_libraries(pointlio_slam_backend ${PCL_LIBRARIES})
target_link_libraries(pointlio_slam_backend gtsam)

install(TARGETS
  pointlio_slam_backend
  DESTINATION lib/${PROJECT_NAME}
)

install(
  DIRECTORY config launch
  DESTINATION share/${PROJECT_NAME}
)

ament_export_dependencies(
  Eigen3
  GTSAM
  geometry_msgs
  nav_msgs
  pcl_conversions
  rclcpp
  sensor_msgs
  visualization_msgs
)

ament_package()
