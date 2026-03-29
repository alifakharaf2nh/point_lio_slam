#include "scan_context.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace {
constexpr double kPi = 3.14159265358979323846;
constexpr double kNoPoint = -1000.0;
}

ScanContextManager::ScanContextManager(int num_rings, int num_sectors,
                                       double max_radius, int exclude_recent,
                                       int num_candidates, double search_ratio,
                                       double distance_threshold)
    : num_rings_(num_rings),
      num_sectors_(num_sectors),
      max_radius_(max_radius),
      exclude_recent_(exclude_recent),
      num_candidates_(num_candidates),
      search_ratio_(search_ratio),
      distance_threshold_(distance_threshold),
      unit_sector_angle_deg_(360.0 / static_cast<double>(num_sectors)) {}

void ScanContextManager::addContext(const Cloud &cloud) {
  const Descriptor desc = makeScanContext(cloud);
  contexts_.push_back(desc);
  ring_keys_.push_back(makeRingKey(desc));
  sector_keys_.push_back(makeSectorKey(desc));
}

ScanContextManager::Result ScanContextManager::detectLoop() const {
  Result result;
  if (contexts_.size() <= static_cast<size_t>(exclude_recent_)) {
    return result;
  }

  const int current_index = static_cast<int>(contexts_.size()) - 1;
  const KeyVector &current_ring_key = ring_keys_.back();

  std::vector<std::pair<double, int>> ring_candidates;
  ring_candidates.reserve(current_index);
  for (int idx = 0; idx < current_index - exclude_recent_; ++idx) {
    const double ring_distance = (current_ring_key - ring_keys_[idx]).norm();
    ring_candidates.emplace_back(ring_distance, idx);
  }

  if (ring_candidates.empty()) {
    return result;
  }

  std::sort(ring_candidates.begin(), ring_candidates.end(),
            [](const auto &lhs, const auto &rhs) {
              return lhs.first < rhs.first;
            });

  const int max_candidates =
      std::min(num_candidates_, static_cast<int>(ring_candidates.size()));
  for (int candidate_idx = 0; candidate_idx < max_candidates; ++candidate_idx) {
    const int index = ring_candidates[candidate_idx].second;
    const auto [distance, shift] =
        distanceBetweenContexts(contexts_.back(), contexts_[index]);
    if (distance < result.distance) {
      result.distance = distance;
      result.match_id = index;
      result.yaw_rad = (shift * unit_sector_angle_deg_) * kPi / 180.0;
    }
  }

  if (result.distance > distance_threshold_) {
    result.match_id = -1;
  }

  return result;
}

ScanContextManager::Descriptor
ScanContextManager::makeScanContext(const Cloud &cloud) const {
  Descriptor desc =
      Descriptor::Constant(num_rings_, num_sectors_, kNoPoint);

  for (const auto &point : cloud.points) {
    const double range = std::hypot(point.x, point.y);
    if (range > max_radius_ || range < 1e-6) {
      continue;
    }

    const double angle_deg = xyToThetaDeg(point.x, point.y);
    int ring_idx = static_cast<int>(std::ceil((range / max_radius_) * num_rings_));
    int sector_idx =
        static_cast<int>(std::ceil((angle_deg / 360.0) * num_sectors_));

    ring_idx = std::clamp(ring_idx, 1, num_rings_) - 1;
    sector_idx = std::clamp(sector_idx, 1, num_sectors_) - 1;

    desc(ring_idx, sector_idx) = std::max(desc(ring_idx, sector_idx),
                                          static_cast<double>(point.z));
  }

  for (int row = 0; row < desc.rows(); ++row) {
    for (int col = 0; col < desc.cols(); ++col) {
      if (desc(row, col) == kNoPoint) {
        desc(row, col) = 0.0;
      }
    }
  }

  return desc;
}

ScanContextManager::KeyVector
ScanContextManager::makeRingKey(const Descriptor &desc) const {
  KeyVector key(desc.rows());
  for (int row = 0; row < desc.rows(); ++row) {
    key(row) = desc.row(row).mean();
  }
  return key;
}

ScanContextManager::KeyVector
ScanContextManager::makeSectorKey(const Descriptor &desc) const {
  KeyVector key(desc.cols());
  for (int col = 0; col < desc.cols(); ++col) {
    key(col) = desc.col(col).mean();
  }
  return key;
}

double ScanContextManager::xyToThetaDeg(double x, double y) {
  double angle = std::atan2(y, x) * 180.0 / kPi;
  if (angle < 0.0) {
    angle += 360.0;
  }
  return angle;
}

ScanContextManager::Descriptor
ScanContextManager::circShift(const Descriptor &mat, int shift) {
  if (shift == 0) {
    return mat;
  }

  Descriptor shifted = Descriptor::Zero(mat.rows(), mat.cols());
  for (int col = 0; col < mat.cols(); ++col) {
    const int new_col = (col + shift) % mat.cols();
    shifted.col(new_col) = mat.col(col);
  }
  return shifted;
}

double ScanContextManager::directDistance(const Descriptor &lhs,
                                          const Descriptor &rhs) {
  double similarity_sum = 0.0;
  int valid_columns = 0;
  for (int col = 0; col < lhs.cols(); ++col) {
    const Eigen::VectorXd lhs_col = lhs.col(col);
    const Eigen::VectorXd rhs_col = rhs.col(col);
    const double lhs_norm = lhs_col.norm();
    const double rhs_norm = rhs_col.norm();
    if (lhs_norm == 0.0 || rhs_norm == 0.0) {
      continue;
    }

    similarity_sum += lhs_col.dot(rhs_col) / (lhs_norm * rhs_norm);
    ++valid_columns;
  }

  if (valid_columns == 0) {
    return 1.0;
  }

  return 1.0 - (similarity_sum / static_cast<double>(valid_columns));
}

int ScanContextManager::fastAlignUsingSectorKey(const KeyVector &lhs,
                                                const KeyVector &rhs) const {
  int best_shift = 0;
  double min_norm = std::numeric_limits<double>::max();
  for (int shift = 0; shift < rhs.size(); ++shift) {
    Eigen::VectorXd shifted(rhs.size());
    for (int col = 0; col < rhs.size(); ++col) {
      shifted((col + shift) % rhs.size()) = rhs(col);
    }
    const double diff_norm = (lhs - shifted).norm();
    if (diff_norm < min_norm) {
      min_norm = diff_norm;
      best_shift = shift;
    }
  }
  return best_shift;
}

std::pair<double, int> ScanContextManager::distanceBetweenContexts(
    const Descriptor &lhs, const Descriptor &rhs) const {
  const int best_shift =
      fastAlignUsingSectorKey(makeSectorKey(lhs), makeSectorKey(rhs));
  const int search_radius =
      std::max(1, static_cast<int>(std::round(0.5 * search_ratio_ * lhs.cols())));

  double min_distance = std::numeric_limits<double>::max();
  int min_shift = best_shift;
  for (int delta = -search_radius; delta <= search_radius; ++delta) {
    const int shift = (best_shift + delta + lhs.cols()) % lhs.cols();
    const Descriptor shifted = circShift(rhs, shift);
    const double distance = directDistance(lhs, shifted);
    if (distance < min_distance) {
      min_distance = distance;
      min_shift = shift;
    }
  }

  return {min_distance, min_shift};
}
