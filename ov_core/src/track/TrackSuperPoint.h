/*
 * OpenVINS: An Open Platform for Visual-Inertial Research
 * SuperPoint front-end replacement for KLT tracking.
 *
 * Uses SuperPoint (LibTorch) for keypoint detection + description,
 * and OpenCV BruteForce-L2 with ratio/symmetry/RANSAC for matching.
 */

#ifndef OV_CORE_TRACK_SUPERPOINT_H
#define OV_CORE_TRACK_SUPERPOINT_H

#include "TrackBase.h"

namespace ov_core { struct SuperPointModel; }

namespace ov_core {

/**
 * @brief SuperPoint-based visual feature tracking.
 *
 * Replaces the KLT optical-flow front-end of OpenVINS with SuperPoint
 * (deep keypoint detector + 256-d descriptor) followed by mutual
 * nearest-neighbour matching (BruteForce-L2 + ratio test + symmetry
 * test + RANSAC).
 *
 * Switching between baseline KLT and this class requires only a single
 * config flag: use_superpoint: true
 */
class TrackSuperPoint : public TrackBase {

public:
  /**
   * @param cameras        Camera calibration map
   * @param numfeats       Max features to track per frame
   * @param numaruco       Max ArUco ID (ensures non-overlapping IDs)
   * @param stereo         True = stereo constraints; false = binocular
   * @param histmethod     Image pre-processing method
   * @param min_px_dist    Minimum pixel distance between extracted features
   * @param knn_ratio      Lowe ratio threshold for descriptor matching
   * @param model_path     Path to superpoint_v1.pth weights file
   * @param sp_threshold   SuperPoint score threshold (e.g. 0.015)
   */
  explicit TrackSuperPoint(std::unordered_map<size_t, std::shared_ptr<CamBase>> cameras, int numfeats, int numaruco,
                           bool stereo, HistogramMethod histmethod, int min_px_dist, double knn_ratio,
                           const char *model_path, double sp_threshold = 0.015);
  ~TrackSuperPoint();

  void feed_new_camera(const CameraData &message) override;

protected:
  void feed_monocular(const CameraData &message, size_t msg_id);
  void feed_stereo(const CameraData &message, size_t msg_id_left, size_t msg_id_right);

  /**
   * @brief Detect SuperPoint features and filter by min_px_dist grid.
   * @param img    Grayscale image (CV_8UC1)
   * @param mask   Optional mask (non-zero = valid region)
   * @param pts    Output keypoints
   * @param desc   Output descriptors [N x 256, CV_32FC1]
   * @param ids    Output unique feature IDs (assigned here, replaced after matching)
   */
  void perform_detection_monocular(const cv::Mat &img, const cv::Mat &mask, std::vector<cv::KeyPoint> &pts, cv::Mat &desc,
                                   std::vector<size_t> &ids);

  void perform_detection_stereo(const cv::Mat &img0, const cv::Mat &img1, const cv::Mat &mask0, const cv::Mat &mask1,
                                std::vector<cv::KeyPoint> &pts0, std::vector<cv::KeyPoint> &pts1, cv::Mat &desc0,
                                cv::Mat &desc1, size_t cam_id0, size_t cam_id1, std::vector<size_t> &ids0,
                                std::vector<size_t> &ids1);

  /**
   * @brief Mutual-NN matching with ratio test, symmetry test, and RANSAC.
   */
  void robust_match(const std::vector<cv::KeyPoint> &pts0, const std::vector<cv::KeyPoint> &pts1, const cv::Mat &desc0,
                    const cv::Mat &desc1, size_t id0, size_t id1, std::vector<cv::DMatch> &matches);

  void robust_ratio_test(std::vector<std::vector<cv::DMatch>> &matches);
  void robust_symmetry_test(std::vector<std::vector<cv::DMatch>> &matches1, std::vector<std::vector<cv::DMatch>> &matches2,
                            std::vector<cv::DMatch> &good_matches);

  // SuperPoint model
  std::shared_ptr<SuperPointModel> sp_model;
  double sp_threshold;
  bool use_cuda;

  // Descriptor matcher (BruteForce L2 for 256-d float descriptors)
  cv::Ptr<cv::BFMatcher> matcher;

  int min_px_dist;
  double knn_ratio;

  // Stored descriptors from the last frame, keyed by camera id
  std::unordered_map<size_t, cv::Mat> desc_last;
};

} // namespace ov_core

#endif // OV_CORE_TRACK_SUPERPOINT_H
