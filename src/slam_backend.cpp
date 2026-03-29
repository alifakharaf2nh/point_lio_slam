#include "slam_backend.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <utility>

#include <geometry_msgs/msg/pose_stamped.hpp>
#include <pcl/common/transforms.h>
#include <pcl_conversions/pcl_conversions.h>

namespace {
constexpr double kDegToRad = M_PI / 180.0;

gtsam::Vector6 MakeNoiseSigmas(double translation_sigma, double rotation_sigma_deg) {
  gtsam::Vector6 sigmas;
  const double rotation_sigma = rotation_sigma_deg * kDegToRad;
  sigmas << rotation_sigma, rotation_sigma, rotation_sigma, translation_sigma,
      translation_sigma, translation_sigma;
  return sigmas;
}
}

SlamBackendNode::SlamBackendNode()
    : Node("point_lio_slam_backend"),
      global_map_(new Cloud()),
      isam_(gtsam::ISAM2(gtsam::ISAM2Params())),
      scan_context_manager_(20, 60, 80.0, 30, 5, 0.1, 0.18) {
  odom_topic_ = declare_parameter<std::string>("odom_topic", "/Odometry");
  path_topic_ = declare_parameter<std::string>("path_topic", "/path");
  cloud_topic_ = declare_parameter<std::string>("cloud_topic", "/cloud_registered");
  global_frame_ = declare_parameter<std::string>("global_frame", "camera_init");
  max_sync_offset_sec_ = declare_parameter<double>("max_sync_offset_sec", 0.05);
  keyframe_translation_thresh_ =
      declare_parameter<double>("keyframe_translation_thresh", 0.5);
  keyframe_rotation_thresh_deg_ =
      declare_parameter<double>("keyframe_rotation_thresh_deg", 10.0);
  keyframe_leaf_size_ = declare_parameter<double>("keyframe_leaf_size", 0.2);
  map_leaf_size_ = declare_parameter<double>("map_leaf_size", 0.15);
  prior_noise_translation_ =
      declare_parameter<double>("prior_noise_translation", 0.1);
  prior_noise_rotation_deg_ =
      declare_parameter<double>("prior_noise_rotation_deg", 2.0);
  odom_noise_translation_ =
      declare_parameter<double>("odom_noise_translation", 0.2);
  odom_noise_rotation_deg_ =
      declare_parameter<double>("odom_noise_rotation_deg", 3.0);
  loop_noise_translation_ =
      declare_parameter<double>("loop_noise_translation", 0.08);
  loop_noise_rotation_deg_ =
      declare_parameter<double>("loop_noise_rotation_deg", 2.0);
  loop_icp_max_distance_ =
      declare_parameter<double>("loop_icp_max_correspondence_distance", 1.5);
  loop_fitness_threshold_ =
      declare_parameter<double>("loop_icp_fitness_threshold", 0.35);
  loop_scan_context_threshold_ =
      declare_parameter<double>("loop_scan_context_threshold", 0.18);
  loop_pose_distance_threshold_ =
      declare_parameter<double>("loop_pose_distance_threshold", 2.5);
  loop_max_correction_translation_ =
      declare_parameter<double>("loop_max_correction_translation", 1.5);
  loop_exclude_recent_ =
      declare_parameter<int>("loop_exclude_recent", 30);
  loop_num_candidates_ =
      declare_parameter<int>("loop_num_candidates", 5);
  loop_submap_radius_ =
      declare_parameter<int>("loop_submap_radius", 3);
  loop_duplicate_match_window_ =
      declare_parameter<int>("loop_duplicate_match_window", 5);
  loop_duplicate_current_window_ =
      declare_parameter<int>("loop_duplicate_current_window", 5);
  scan_context_num_rings_ =
      declare_parameter<int>("scan_context_num_rings", 20);
  scan_context_num_sectors_ =
      declare_parameter<int>("scan_context_num_sectors", 60);
  scan_context_max_radius_ =
      declare_parameter<double>("scan_context_max_radius", 80.0);
  scan_context_search_ratio_ =
      declare_parameter<double>("scan_context_search_ratio", 0.1);
  pose_buffer_size_ =
      static_cast<size_t>(declare_parameter<int>("pose_buffer_size", 2000));
  debug_logging_ = declare_parameter<bool>("debug_logging", true);
  publish_rate_hz_ = declare_parameter<int>("publish_rate_hz", 1);

  scan_context_manager_ = ScanContextManager(
      scan_context_num_rings_, scan_context_num_sectors_,
      scan_context_max_radius_, loop_exclude_recent_, loop_num_candidates_,
      scan_context_search_ratio_, loop_scan_context_threshold_);
  optimized_path_.header.frame_id = global_frame_;
  prior_noise_ = gtsam::noiseModel::Diagonal::Sigmas(
      MakeNoiseSigmas(prior_noise_translation_, prior_noise_rotation_deg_));
  odom_noise_ = gtsam::noiseModel::Diagonal::Sigmas(
      MakeNoiseSigmas(odom_noise_translation_, odom_noise_rotation_deg_));
  loop_noise_ = gtsam::noiseModel::Diagonal::Sigmas(
      MakeNoiseSigmas(loop_noise_translation_, loop_noise_rotation_deg_));

  auto odom_qos = rclcpp::QoS(rclcpp::KeepLast(pose_buffer_size_)).reliable();
  auto path_qos = rclcpp::QoS(rclcpp::KeepLast(200)).reliable();
  auto cloud_qos = rclcpp::QoS(rclcpp::KeepLast(50)).reliable();

  odom_sub_ = create_subscription<nav_msgs::msg::Odometry>(
      odom_topic_, odom_qos,
      std::bind(&SlamBackendNode::odomCallback, this, std::placeholders::_1));
  path_sub_ = create_subscription<nav_msgs::msg::Path>(
      path_topic_, path_qos,
      std::bind(&SlamBackendNode::pathCallback, this, std::placeholders::_1));
  cloud_sub_ = create_subscription<sensor_msgs::msg::PointCloud2>(
      cloud_topic_, cloud_qos,
      std::bind(&SlamBackendNode::cloudCallback, this, std::placeholders::_1));

  path_pub_ = create_publisher<nav_msgs::msg::Path>("/slam/path_optimized", 10);
  map_pub_ = create_publisher<sensor_msgs::msg::PointCloud2>("/slam/map_global", 2);
  marker_pub_ =
      create_publisher<visualization_msgs::msg::MarkerArray>("/slam/loop_markers", 2);

  const auto period_ms = std::max(1000 / std::max(publish_rate_hz_, 1), 1);
  publish_timer_ = create_wall_timer(
      std::chrono::milliseconds(period_ms),
      std::bind(&SlamBackendNode::publishTimerCallback, this));

  RCLCPP_INFO(get_logger(),
              "point_lio_slam backend listening on odom=%s path=%s cloud=%s",
              odom_topic_.c_str(), path_topic_.c_str(), cloud_topic_.c_str());
}

void SlamBackendNode::odomCallback(const nav_msgs::msg::Odometry::SharedPtr msg) {
  std::lock_guard<std::mutex> lock(mutex_);
  pose_buffer_.push_back(PoseSample{
      rclcpp::Time(msg->header.stamp),
      odomToPose(*msg),
  });
  while (pose_buffer_.size() > pose_buffer_size_) {
    pose_buffer_.pop_front();
  }
}

void SlamBackendNode::pathCallback(const nav_msgs::msg::Path::SharedPtr msg) {
  if (msg->poses.empty()) {
    return;
  }

  const auto &latest_pose = msg->poses.back();
  nav_msgs::msg::Odometry odom_msg;
  odom_msg.header = latest_pose.header;
  odom_msg.pose.pose = latest_pose.pose;

  std::lock_guard<std::mutex> lock(mutex_);
  pose_buffer_.push_back(PoseSample{
      rclcpp::Time(latest_pose.header.stamp),
      odomToPose(odom_msg),
  });
  while (pose_buffer_.size() > pose_buffer_size_) {
    pose_buffer_.pop_front();
  }
}

void SlamBackendNode::cloudCallback(
    const sensor_msgs::msg::PointCloud2::SharedPtr msg) {
  std::optional<PoseSample> pose_sample;
  const rclcpp::Time cloud_time(msg->header.stamp);
  {
    std::lock_guard<std::mutex> lock(mutex_);
    ++received_cloud_count_;
    if (!pose_buffer_.empty()) {
      auto best_it = pose_buffer_.begin();
      auto best_offset = std::abs((cloud_time - best_it->stamp).seconds());
      for (auto it = std::next(pose_buffer_.begin()); it != pose_buffer_.end(); ++it) {
        const auto offset = std::abs((cloud_time - it->stamp).seconds());
        if (offset < best_offset) {
          best_offset = offset;
          best_it = it;
        }
      }
      pose_sample = *best_it;
    }
  }

  if (!pose_sample) {
    RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 3000,
                         "Skipping cloud because no pose sample has arrived yet");
    return;
  }

  {
    std::lock_guard<std::mutex> lock(mutex_);
    if (last_cloud_stamp_ && cloud_time < *last_cloud_stamp_) {
      resetBackendLocked("cloud timestamp moved backwards");
    }
    last_cloud_stamp_ = cloud_time;
  }
  const double sync_offset = std::abs((cloud_time - pose_sample->stamp).seconds());
  if (sync_offset > max_sync_offset_sec_) {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      ++sync_reject_count_;
    }
    RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 5000,
                         "Skipping cloud due to pose/cloud sync offset %.3f s "
                         "(clouds=%zu sync_rejects=%zu threshold_rejects=%zu)",
                         sync_offset, received_cloud_count_, sync_reject_count_,
                         threshold_reject_count_);
    return;
  }

  const auto &odom_pose = pose_sample->pose;
  if (!shouldCreateKeyframe(odom_pose)) {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      ++threshold_reject_count_;
    }
    return;
  }

  appendKeyframe(msg, odom_pose);
}

void SlamBackendNode::publishTimerCallback() {
  std::lock_guard<std::mutex> lock(mutex_);
  publishPathLocked();
  publishMapLocked();
  publishMarkersLocked();
}

bool SlamBackendNode::shouldCreateKeyframe(const Eigen::Isometry3d &pose) const {
  std::lock_guard<std::mutex> lock(mutex_);
  if (keyframes_.empty()) {
    return true;
  }

  const Eigen::Vector3d delta_t =
      pose.translation() - keyframes_.back().odom_pose.translation();
  const double delta_translation = delta_t.norm();
  const double delta_r = rotationDeltaRad(pose, keyframes_.back().odom_pose);
  const bool passes_translation =
      delta_translation >= keyframe_translation_thresh_;
  const bool passes_rotation =
      delta_r >= keyframe_rotation_thresh_deg_ * kDegToRad;

  if (debug_logging_ && !passes_translation && !passes_rotation) {
    RCLCPP_INFO_THROTTLE(
        get_logger(), *get_clock(), 3000,
        "Holding keyframe: delta_t=%.3f m delta_r=%.2f deg "
        "(thresholds %.3f m / %.2f deg)",
        delta_translation, delta_r / kDegToRad, keyframe_translation_thresh_,
        keyframe_rotation_thresh_deg_);
  }

  if (passes_translation) {
    return true;
  }

  return passes_rotation;
}

SlamBackendNode::Cloud::Ptr SlamBackendNode::downsampleCloud(
    const Cloud::Ptr &cloud) const {
  auto filtered = Cloud::Ptr(new Cloud());
  if (cloud->empty()) {
    return filtered;
  }
  pcl::VoxelGrid<PointType> voxel;
  voxel.setLeafSize(keyframe_leaf_size_, keyframe_leaf_size_, keyframe_leaf_size_);
  voxel.setInputCloud(cloud);
  voxel.filter(*filtered);
  return filtered;
}

void SlamBackendNode::appendKeyframe(
    const sensor_msgs::msg::PointCloud2::SharedPtr &cloud_msg,
    const Eigen::Isometry3d &odom_pose) {
  auto raw_cloud = Cloud::Ptr(new Cloud());
  pcl::fromROSMsg(*cloud_msg, *raw_cloud);
  if (raw_cloud->empty()) {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      ++empty_cloud_count_;
    }
    RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 3000,
                         "Skipping empty cloud (empty_count=%zu)",
                         empty_cloud_count_);
    return;
  }

  const Cloud::Ptr local_cloud =
      downsampleCloud(transformCloud(raw_cloud, odom_pose.inverse()));
  if (local_cloud->empty()) {
    return;
  }

  Keyframe keyframe;
  keyframe.stamp = cloud_msg->header.stamp;
  keyframe.odom_pose = odom_pose;
  keyframe.optimized_pose = odom_pose;
  keyframe.local_cloud = local_cloud;

  std::lock_guard<std::mutex> lock(mutex_);
  keyframe.id = keyframes_.size();
  const gtsam::Symbol current_symbol('x', keyframe.id);
  pending_values_.insert(current_symbol, eigenToGtsamPose(keyframe.odom_pose));

  if (keyframes_.empty()) {
    pending_factors_.add(gtsam::PriorFactor<gtsam::Pose3>(
        current_symbol, eigenToGtsamPose(keyframe.odom_pose), prior_noise_));
  } else {
    const auto &previous_keyframe = keyframes_.back();
    const gtsam::Symbol previous_symbol('x', previous_keyframe.id);
    const Eigen::Isometry3d delta =
        previous_keyframe.odom_pose.inverse() * keyframe.odom_pose;
    pending_factors_.add(gtsam::BetweenFactor<gtsam::Pose3>(
        previous_symbol, current_symbol, eigenToGtsamPose(delta), odom_noise_));
  }

  keyframes_.push_back(keyframe);
  scan_context_manager_.addContext(*keyframe.local_cloud);
  addLoopConstraintForLatestKeyframeLocked();
  optimizeGraphLocked();
  rebuildGlobalMapLocked();

  const auto &optimized = keyframes_.back().optimized_pose.translation();
  RCLCPP_INFO(get_logger(),
              "Stored keyframe %zu, total=%zu, optimized_xyz=(%.2f, %.2f, %.2f) "
              "(clouds=%zu sync_rejects=%zu threshold_rejects=%zu empty=%zu "
              "loops=%zu/%zu)",
              keyframe.id, keyframes_.size(), optimized.x(), optimized.y(),
              optimized.z(), received_cloud_count_, sync_reject_count_,
              threshold_reject_count_, empty_cloud_count_, loop_accept_count_,
              loop_detect_count_);
}

bool SlamBackendNode::addLoopConstraintForLatestKeyframeLocked() {
  if (keyframes_.size() <= static_cast<size_t>(loop_exclude_recent_)) {
    return false;
  }

  ++loop_detect_count_;
  const auto result = scan_context_manager_.detectLoop();
  if (result.match_id < 0) {
    return false;
  }

  const size_t current_id = keyframes_.back().id;
  const size_t matched_id = static_cast<size_t>(result.match_id);
  if (matched_id >= current_id) {
    return false;
  }

  for (const auto &edge : loop_edges_) {
    if (edge.first == matched_id && edge.second == current_id) {
      return false;
    }
    if (std::abs(static_cast<int>(edge.first) - static_cast<int>(matched_id)) <=
            loop_duplicate_match_window_ &&
        std::abs(static_cast<int>(edge.second) - static_cast<int>(current_id)) <=
            loop_duplicate_current_window_) {
      RCLCPP_INFO(get_logger(),
                  "Rejected loop %zu -> %zu: duplicate of nearby loop edge %zu -> %zu",
                  matched_id, current_id, edge.first, edge.second);
      return false;
    }
  }

  const Cloud::Ptr source_cloud =
      buildLocalSubmap(current_id, static_cast<size_t>(loop_submap_radius_));
  const Cloud::Ptr target_cloud =
      buildLocalSubmap(matched_id, static_cast<size_t>(loop_submap_radius_));
  if (source_cloud->empty() || target_cloud->empty()) {
    return false;
  }

  const double pose_distance =
      (keyframes_[current_id].optimized_pose.translation() -
       keyframes_[matched_id].optimized_pose.translation())
          .norm();
  if (pose_distance > loop_pose_distance_threshold_) {
    RCLCPP_INFO(get_logger(),
                "Rejected loop %zu -> %zu: pose distance %.2f m exceeds %.2f m",
                matched_id, current_id, pose_distance,
                loop_pose_distance_threshold_);
    return false;
  }

  pcl::IterativeClosestPoint<PointType, PointType> icp;
  icp.setMaxCorrespondenceDistance(loop_icp_max_distance_);
  icp.setMaximumIterations(50);
  icp.setTransformationEpsilon(1e-3);
  icp.setEuclideanFitnessEpsilon(1e-3);
  icp.setInputSource(source_cloud);
  icp.setInputTarget(target_cloud);

  const Eigen::Isometry3d initial_relative =
      keyframes_[matched_id].optimized_pose.inverse() *
      keyframes_[current_id].optimized_pose;
  Cloud aligned;
  icp.align(aligned, initial_relative.matrix().cast<float>());

  if (!icp.hasConverged() || icp.getFitnessScore() > loop_fitness_threshold_) {
    RCLCPP_INFO(
        get_logger(),
        "Rejected loop %zu -> %zu: sc_dist=%.3f fitness=%.3f converged=%d",
        matched_id, current_id, result.distance, icp.getFitnessScore(),
        icp.hasConverged());
    return false;
  }

  const Eigen::Matrix4f icp_tf = icp.getFinalTransformation();
  Eigen::Isometry3d relative_pose = Eigen::Isometry3d::Identity();
  relative_pose.matrix() = icp_tf.cast<double>();
  const Eigen::Vector3d correction_delta =
      relative_pose.translation() - initial_relative.translation();
  if (correction_delta.norm() > loop_max_correction_translation_) {
    RCLCPP_INFO(
        get_logger(),
        "Rejected loop %zu -> %zu: correction %.2f m exceeds %.2f m",
        matched_id, current_id, correction_delta.norm(),
        loop_max_correction_translation_);
    return false;
  }

  pending_factors_.add(gtsam::BetweenFactor<gtsam::Pose3>(
      gtsam::Symbol('x', matched_id), gtsam::Symbol('x', current_id),
      eigenToGtsamPose(relative_pose), loop_noise_));
  loop_edges_.emplace_back(matched_id, current_id);
  ++loop_accept_count_;

  RCLCPP_INFO(
      get_logger(),
      "Accepted loop %zu -> %zu: sc_dist=%.3f fitness=%.3f yaw_hint_deg=%.1f",
      matched_id, current_id, result.distance, icp.getFitnessScore(),
      result.yaw_rad / kDegToRad);
  return true;
}

void SlamBackendNode::optimizeGraphLocked() {
  if (pending_factors_.empty() && pending_values_.empty()) {
    return;
  }

  isam_.update(pending_factors_, pending_values_);
  optimized_values_ = isam_.calculateEstimate();
  pending_factors_.resize(0);
  pending_values_.clear();

  optimized_path_.header.frame_id = global_frame_;
  optimized_path_.poses.clear();
  optimized_path_.poses.reserve(keyframes_.size());

  for (auto &keyframe : keyframes_) {
    const gtsam::Symbol symbol('x', keyframe.id);
    if (!optimized_values_.exists(symbol)) {
      continue;
    }

    keyframe.optimized_pose = gtsamToEigenPose(optimized_values_.at<gtsam::Pose3>(symbol));

    geometry_msgs::msg::PoseStamped pose_stamped;
    pose_stamped.header.stamp = keyframe.stamp;
    pose_stamped.header.frame_id = global_frame_;
    pose_stamped.pose = poseToMsg(keyframe.optimized_pose);
    optimized_path_.poses.push_back(std::move(pose_stamped));
  }

  if (!keyframes_.empty()) {
    optimized_path_.header.stamp = keyframes_.back().stamp;
  }
}

void SlamBackendNode::rebuildGlobalMapLocked() {
  Cloud accumulated;
  for (const auto &keyframe : keyframes_) {
    const Cloud::Ptr global_cloud =
        transformCloud(keyframe.local_cloud, keyframe.optimized_pose);
    accumulated += *global_cloud;
  }

  pcl::VoxelGrid<PointType> voxel;
  voxel.setLeafSize(map_leaf_size_, map_leaf_size_, map_leaf_size_);
  voxel.setInputCloud(accumulated.makeShared());
  voxel.filter(*global_map_);
}

void SlamBackendNode::publishPathLocked() const {
  if (optimized_path_.poses.empty()) {
    return;
  }
  path_pub_->publish(optimized_path_);
}

void SlamBackendNode::publishMapLocked() const {
  if (global_map_->empty()) {
    return;
  }

  sensor_msgs::msg::PointCloud2 msg;
  pcl::toROSMsg(*global_map_, msg);
  msg.header.frame_id = global_frame_;
  msg.header.stamp = now();
  map_pub_->publish(msg);
}

void SlamBackendNode::publishMarkersLocked() const {
  visualization_msgs::msg::MarkerArray markers;
  visualization_msgs::msg::Marker marker;
  marker.header.frame_id = global_frame_;
  marker.header.stamp = now();
  marker.ns = "keyframes";
  marker.id = 0;
  marker.type = visualization_msgs::msg::Marker::SPHERE_LIST;
  marker.action = visualization_msgs::msg::Marker::ADD;
  marker.scale.x = 0.2;
  marker.scale.y = 0.2;
  marker.scale.z = 0.2;
  marker.color.r = 0.1f;
  marker.color.g = 0.8f;
  marker.color.b = 0.2f;
  marker.color.a = 1.0f;
  marker.points.reserve(keyframes_.size());

  for (const auto &keyframe : keyframes_) {
    geometry_msgs::msg::Point point;
    point.x = keyframe.optimized_pose.translation().x();
    point.y = keyframe.optimized_pose.translation().y();
    point.z = keyframe.optimized_pose.translation().z();
    marker.points.push_back(point);
  }

  markers.markers.push_back(marker);

  visualization_msgs::msg::Marker loop_marker;
  loop_marker.header.frame_id = global_frame_;
  loop_marker.header.stamp = now();
  loop_marker.ns = "loops";
  loop_marker.id = 1;
  loop_marker.type = visualization_msgs::msg::Marker::LINE_LIST;
  loop_marker.action = visualization_msgs::msg::Marker::ADD;
  loop_marker.scale.x = 0.08;
  loop_marker.color.r = 1.0f;
  loop_marker.color.g = 0.3f;
  loop_marker.color.b = 0.1f;
  loop_marker.color.a = 1.0f;

  for (const auto &[from_id, to_id] : loop_edges_) {
    if (from_id >= keyframes_.size() || to_id >= keyframes_.size()) {
      continue;
    }

    geometry_msgs::msg::Point from_point;
    from_point.x = keyframes_[from_id].optimized_pose.translation().x();
    from_point.y = keyframes_[from_id].optimized_pose.translation().y();
    from_point.z = keyframes_[from_id].optimized_pose.translation().z();

    geometry_msgs::msg::Point to_point;
    to_point.x = keyframes_[to_id].optimized_pose.translation().x();
    to_point.y = keyframes_[to_id].optimized_pose.translation().y();
    to_point.z = keyframes_[to_id].optimized_pose.translation().z();

    loop_marker.points.push_back(from_point);
    loop_marker.points.push_back(to_point);
  }

  markers.markers.push_back(loop_marker);
  marker_pub_->publish(markers);
}

Eigen::Isometry3d SlamBackendNode::odomToPose(const nav_msgs::msg::Odometry &odom) {
  Eigen::Quaterniond q(odom.pose.pose.orientation.w, odom.pose.pose.orientation.x,
                       odom.pose.pose.orientation.y, odom.pose.pose.orientation.z);
  q.normalize();

  Eigen::Isometry3d pose = Eigen::Isometry3d::Identity();
  pose.linear() = q.toRotationMatrix();
  pose.translation() =
      Eigen::Vector3d(odom.pose.pose.position.x, odom.pose.pose.position.y,
                      odom.pose.pose.position.z);
  return pose;
}

geometry_msgs::msg::Pose SlamBackendNode::poseToMsg(
    const Eigen::Isometry3d &pose) {
  geometry_msgs::msg::Pose msg;
  msg.position.x = pose.translation().x();
  msg.position.y = pose.translation().y();
  msg.position.z = pose.translation().z();

  const Eigen::Quaterniond q(pose.linear());
  msg.orientation.w = q.w();
  msg.orientation.x = q.x();
  msg.orientation.y = q.y();
  msg.orientation.z = q.z();
  return msg;
}

double SlamBackendNode::rotationDeltaRad(const Eigen::Isometry3d &lhs,
                                         const Eigen::Isometry3d &rhs) {
  const Eigen::Matrix3d delta = rhs.linear().transpose() * lhs.linear();
  const Eigen::AngleAxisd aa(delta);
  return std::abs(aa.angle());
}

gtsam::Pose3 SlamBackendNode::eigenToGtsamPose(const Eigen::Isometry3d &pose) {
  return gtsam::Pose3(gtsam::Rot3(pose.rotation()), gtsam::Point3(
      pose.translation().x(), pose.translation().y(), pose.translation().z()));
}

Eigen::Isometry3d SlamBackendNode::gtsamToEigenPose(const gtsam::Pose3 &pose) {
  Eigen::Isometry3d eigen_pose = Eigen::Isometry3d::Identity();
  eigen_pose.linear() = pose.rotation().matrix();
  eigen_pose.translation() =
      Eigen::Vector3d(pose.x(), pose.y(), pose.z());
  return eigen_pose;
}

SlamBackendNode::Cloud::Ptr SlamBackendNode::transformCloud(
    const Cloud::Ptr &cloud, const Eigen::Isometry3d &pose) {
  auto transformed = Cloud::Ptr(new Cloud());
  if (cloud->empty()) {
    return transformed;
  }

  pcl::transformPointCloud(*cloud, *transformed, pose.matrix());
  return transformed;
}

SlamBackendNode::Cloud::Ptr SlamBackendNode::buildLocalSubmap(size_t center_id,
                                                              size_t radius) const {
  auto submap = Cloud::Ptr(new Cloud());
  if (keyframes_.empty() || center_id >= keyframes_.size()) {
    return submap;
  }

  const size_t begin = center_id > radius ? center_id - radius : 0;
  const size_t end = std::min(center_id + radius, keyframes_.size() - 1);
  for (size_t idx = begin; idx <= end; ++idx) {
    const Eigen::Isometry3d relative =
        keyframes_[center_id].optimized_pose.inverse() *
        keyframes_[idx].optimized_pose;
    const Cloud::Ptr transformed = transformCloud(keyframes_[idx].local_cloud, relative);
    *submap += *transformed;
  }

  return downsampleCloud(submap);
}

void SlamBackendNode::resetBackendLocked(const std::string &reason) {
  RCLCPP_WARN(get_logger(), "Resetting backend state: %s", reason.c_str());

  keyframes_.clear();
  global_map_->clear();
  optimized_path_.poses.clear();
  pose_buffer_.clear();
  last_cloud_stamp_.reset();
  pending_factors_.resize(0);
  pending_values_.clear();
  optimized_values_.clear();
  loop_edges_.clear();
  received_cloud_count_ = 0;
  sync_reject_count_ = 0;
  threshold_reject_count_ = 0;
  empty_cloud_count_ = 0;
  loop_detect_count_ = 0;
  loop_accept_count_ = 0;
  isam_ = gtsam::ISAM2(gtsam::ISAM2Params());
  scan_context_manager_ = ScanContextManager(
      scan_context_num_rings_, scan_context_num_sectors_,
      scan_context_max_radius_, loop_exclude_recent_, loop_num_candidates_,
      scan_context_search_ratio_, loop_scan_context_threshold_);
}

int main(int argc, char **argv) {
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<SlamBackendNode>());
  rclcpp::shutdown();
  return 0;
}
