#pragma once

#include <deque>
#include <mutex>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <Eigen/Core>
#include <Eigen/Geometry>

#include <gtsam/geometry/Pose3.h>
#include <gtsam/inference/Symbol.h>
#include <gtsam/nonlinear/ISAM2.h>
#include <gtsam/nonlinear/NonlinearFactorGraph.h>
#include <gtsam/nonlinear/Values.h>
#include <gtsam/slam/BetweenFactor.h>
#include <gtsam/slam/PriorFactor.h>
#include <nav_msgs/msg/odometry.hpp>
#include <nav_msgs/msg/path.hpp>
#include <pcl/registration/icp.h>
#include <pcl/filters/voxel_grid.h>
#include <pcl/point_cloud.h>
#include <pcl/point_types.h>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <visualization_msgs/msg/marker_array.hpp>

#include "scan_context.hpp"

class SlamBackendNode : public rclcpp::Node {
public:
  SlamBackendNode();

private:
  using PointType = pcl::PointXYZI;
  using Cloud = pcl::PointCloud<PointType>;

  struct Keyframe {
    size_t id;
    rclcpp::Time stamp;
    Eigen::Isometry3d odom_pose;
    Eigen::Isometry3d optimized_pose;
    Cloud::Ptr local_cloud;
  };

  struct PoseSample {
    rclcpp::Time stamp;
    Eigen::Isometry3d pose;
  };

  void odomCallback(const nav_msgs::msg::Odometry::SharedPtr msg);
  void pathCallback(const nav_msgs::msg::Path::SharedPtr msg);
  void cloudCallback(const sensor_msgs::msg::PointCloud2::SharedPtr msg);
  void publishTimerCallback();

  bool shouldCreateKeyframe(const Eigen::Isometry3d &pose) const;
  Cloud::Ptr downsampleCloud(const Cloud::Ptr &cloud) const;
  void appendKeyframe(const sensor_msgs::msg::PointCloud2::SharedPtr &cloud_msg,
                      const Eigen::Isometry3d &odom_pose);
  bool addLoopConstraintForLatestKeyframeLocked();
  void optimizeGraphLocked();
  void rebuildGlobalMapLocked();
  void publishPathLocked() const;
  void publishMapLocked() const;
  void publishMarkersLocked() const;
  void resetBackendLocked(const std::string &reason);

  static Eigen::Isometry3d odomToPose(const nav_msgs::msg::Odometry &odom);
  static geometry_msgs::msg::Pose poseToMsg(const Eigen::Isometry3d &pose);
  static double rotationDeltaRad(const Eigen::Isometry3d &lhs,
                                 const Eigen::Isometry3d &rhs);
  static gtsam::Pose3 eigenToGtsamPose(const Eigen::Isometry3d &pose);
  static Eigen::Isometry3d gtsamToEigenPose(const gtsam::Pose3 &pose);
  static Cloud::Ptr transformCloud(const Cloud::Ptr &cloud,
                                   const Eigen::Isometry3d &pose);
  Cloud::Ptr buildLocalSubmap(size_t center_id, size_t radius) const;

  std::string odom_topic_;
  std::string path_topic_;
  std::string cloud_topic_;
  std::string global_frame_;
  double max_sync_offset_sec_;
  double keyframe_translation_thresh_;
  double keyframe_rotation_thresh_deg_;
  double keyframe_leaf_size_;
  double map_leaf_size_;
  double prior_noise_translation_;
  double prior_noise_rotation_deg_;
  double odom_noise_translation_;
  double odom_noise_rotation_deg_;
  double loop_noise_translation_;
  double loop_noise_rotation_deg_;
  double loop_icp_max_distance_;
  double loop_fitness_threshold_;
  double loop_scan_context_threshold_;
  double loop_pose_distance_threshold_;
  double loop_max_correction_translation_;
  int loop_exclude_recent_;
  int loop_num_candidates_;
  int loop_submap_radius_;
  int loop_duplicate_match_window_;
  int loop_duplicate_current_window_;
  int scan_context_num_rings_;
  int scan_context_num_sectors_;
  double scan_context_max_radius_;
  double scan_context_search_ratio_;
  bool debug_logging_;
  int publish_rate_hz_;

  mutable std::mutex mutex_;
  std::deque<PoseSample> pose_buffer_;
  std::optional<rclcpp::Time> last_cloud_stamp_;
  size_t pose_buffer_size_;
  std::vector<Keyframe> keyframes_;
  Cloud::Ptr global_map_;
  nav_msgs::msg::Path optimized_path_;
  gtsam::ISAM2 isam_;
  gtsam::NonlinearFactorGraph pending_factors_;
  gtsam::Values pending_values_;
  gtsam::Values optimized_values_;
  gtsam::SharedDiagonal prior_noise_;
  gtsam::SharedDiagonal odom_noise_;
  gtsam::SharedDiagonal loop_noise_;
  ScanContextManager scan_context_manager_;
  std::vector<std::pair<size_t, size_t>> loop_edges_;
  size_t received_cloud_count_{0};
  size_t sync_reject_count_{0};
  size_t threshold_reject_count_{0};
  size_t empty_cloud_count_{0};
  size_t loop_detect_count_{0};
  size_t loop_accept_count_{0};

  rclcpp::Subscription<nav_msgs::msg::Odometry>::SharedPtr odom_sub_;
  rclcpp::Subscription<nav_msgs::msg::Path>::SharedPtr path_sub_;
  rclcpp::Subscription<sensor_msgs::msg::PointCloud2>::SharedPtr cloud_sub_;
  rclcpp::Publisher<nav_msgs::msg::Path>::SharedPtr path_pub_;
  rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr map_pub_;
  rclcpp::Publisher<visualization_msgs::msg::MarkerArray>::SharedPtr marker_pub_;
  rclcpp::TimerBase::SharedPtr publish_timer_;
};
