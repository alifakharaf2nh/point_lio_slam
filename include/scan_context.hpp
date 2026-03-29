#pragma once

#include <utility>
#include <vector>

#include <Eigen/Core>
#include <pcl/point_cloud.h>
#include <pcl/point_types.h>

class ScanContextManager {
public:
  using PointType = pcl::PointXYZI;
  using Cloud = pcl::PointCloud<PointType>;

  struct Result {
    int match_id{-1};
    double distance{1.0};
    double yaw_rad{0.0};
  };

  ScanContextManager(int num_rings, int num_sectors, double max_radius,
                     int exclude_recent, int num_candidates,
                     double search_ratio, double distance_threshold);

  void addContext(const Cloud &cloud);
  Result detectLoop() const;

private:
  using Descriptor = Eigen::MatrixXd;
  using KeyVector = Eigen::VectorXd;

  Descriptor makeScanContext(const Cloud &cloud) const;
  KeyVector makeRingKey(const Descriptor &desc) const;
  KeyVector makeSectorKey(const Descriptor &desc) const;
  static double xyToThetaDeg(double x, double y);
  static Descriptor circShift(const Descriptor &mat, int shift);
  static double directDistance(const Descriptor &lhs, const Descriptor &rhs);
  int fastAlignUsingSectorKey(const KeyVector &lhs, const KeyVector &rhs) const;
  std::pair<double, int> distanceBetweenContexts(const Descriptor &lhs,
                                                 const Descriptor &rhs) const;

  int num_rings_;
  int num_sectors_;
  double max_radius_;
  int exclude_recent_;
  int num_candidates_;
  double search_ratio_;
  double distance_threshold_;
  double unit_sector_angle_deg_;

  std::vector<Descriptor> contexts_;
  std::vector<KeyVector> ring_keys_;
  std::vector<KeyVector> sector_keys_;
};
