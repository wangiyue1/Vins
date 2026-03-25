#include "TrackSuperPoint.h"
#include "SuperPoint.h"

#include <thread>

#include "cam/CamBase.h"
#include "feat/Feature.h"
#include "feat/FeatureDatabase.h"
#include "utils/print.h"

using namespace ov_core;

TrackSuperPoint::~TrackSuperPoint() = default;

TrackSuperPoint::TrackSuperPoint(std::unordered_map<size_t, std::shared_ptr<CamBase>> cameras, int numfeats,
                                 int numaruco, bool stereo, HistogramMethod histmethod, int min_px_dist_,
                                 double knn_ratio_, const char *model_path, double sp_threshold_)
    : TrackBase(cameras, numfeats, numaruco, stereo, histmethod), sp_threshold(sp_threshold_),
      use_cuda(torch::cuda::is_available()), min_px_dist(min_px_dist_), knn_ratio(knn_ratio_) {

  // Load SuperPoint model from file
  sp_model = std::make_shared<SuperPointModel>();
  try {
    torch::load(sp_model, model_path);
    sp_model->eval();
    PRINT_INFO(GREEN "[TrackSuperPoint]: Loaded SuperPoint model from %s\n" RESET, model_path);
  } catch (const std::exception &e) {
    PRINT_ERROR(RED "[TrackSuperPoint]: Failed to load model: %s\n" RESET, e.what());
    std::exit(EXIT_FAILURE);
  }

  // BruteForce L2 matcher for float descriptors
  matcher = cv::BFMatcher::create(cv::NORM_L2);
  PRINT_INFO("[TrackSuperPoint]: CUDA available: %s | threshold: %.4f | min_px_dist: %d\n",
             use_cuda ? "yes" : "no", sp_threshold, min_px_dist);
}

void TrackSuperPoint::feed_new_camera(const CameraData &message) {
  if (message.sensor_ids.empty() || message.sensor_ids.size() != message.images.size() ||
      message.images.size() != message.masks.size()) {
    PRINT_ERROR(RED "[ERROR]: MESSAGE DATA SIZES DO NOT MATCH OR EMPTY!!!\n" RESET);
    std::exit(EXIT_FAILURE);
  }

  size_t num_images = message.images.size();
  if (num_images == 1) {
    feed_monocular(message, 0);
  } else if (num_images == 2 && use_stereo) {
    feed_stereo(message, 0, 1);
  } else if (!use_stereo) {
    for (int i = 0; i < (int)num_images; i++) {
      feed_monocular(message, i);
    }
  } else {
    PRINT_ERROR(RED "[ERROR]: invalid number of images passed %zu\n" RESET, num_images);
    std::exit(EXIT_FAILURE);
  }
}

void TrackSuperPoint::feed_monocular(const CameraData &message, size_t msg_id) {
  rT1 = boost::posix_time::microsec_clock::local_time();

  size_t cam_id = message.sensor_ids.at(msg_id);
  std::lock_guard<std::mutex> lck(mtx_feeds.at(cam_id));

  // Histogram equalization
  cv::Mat img, mask;
  if (histogram_method == HistogramMethod::HISTOGRAM) {
    cv::equalizeHist(message.images.at(msg_id), img);
  } else if (histogram_method == HistogramMethod::CLAHE) {
    double eq_clip_limit = 10.0;
    cv::Size eq_win_size = cv::Size(8, 8);
    cv::Ptr<cv::CLAHE> clahe = cv::createCLAHE(eq_clip_limit, eq_win_size);
    clahe->apply(message.images.at(msg_id), img);
  } else {
    img = message.images.at(msg_id);
  }
  mask = message.masks.at(msg_id);

  // First frame: just detect and store
  if (pts_last.find(cam_id) == pts_last.end() || pts_last[cam_id].empty()) {
    std::vector<cv::KeyPoint> good_left;
    std::vector<size_t> good_ids_left;
    cv::Mat good_desc_left;
    perform_detection_monocular(img, mask, good_left, good_desc_left, good_ids_left);
    std::lock_guard<std::mutex> lckv(mtx_last_vars);
    img_last[cam_id] = img;
    img_mask_last[cam_id] = mask;
    pts_last[cam_id] = good_left;
    ids_last[cam_id] = good_ids_left;
    desc_last[cam_id] = good_desc_left;
    return;
  }

  // Detect features in current frame
  std::vector<cv::KeyPoint> pts_new;
  cv::Mat desc_new;
  std::vector<size_t> ids_new;
  perform_detection_monocular(img, mask, pts_new, desc_new, ids_new);
  rT2 = boost::posix_time::microsec_clock::local_time();

  // Match current frame to last frame
  std::vector<cv::DMatch> matches_ll;
  robust_match(pts_last[cam_id], pts_new, desc_last[cam_id], desc_new, cam_id, cam_id, matches_ll);
  rT3 = boost::posix_time::microsec_clock::local_time();

  // Propagate feature IDs: if a new point matches an old point, keep the old ID
  std::vector<cv::KeyPoint> good_left;
  std::vector<size_t> good_ids_left;
  cv::Mat good_desc_left;
  int num_tracklast = 0;

  for (size_t i = 0; i < pts_new.size(); i++) {
    int idll = -1;
    for (size_t j = 0; j < matches_ll.size(); j++) {
      if (matches_ll[j].trainIdx == (int)i) {
        idll = matches_ll[j].queryIdx;
        break;
      }
    }
    good_left.push_back(pts_new[i]);
    good_desc_left.push_back(desc_new.row((int)i));
    if (idll != -1) {
      good_ids_left.push_back(ids_last[cam_id][idll]);
      num_tracklast++;
    } else {
      good_ids_left.push_back(ids_new[i]);
    }
  }
  rT4 = boost::posix_time::microsec_clock::local_time();

  // Update feature database
  for (size_t i = 0; i < good_left.size(); i++) {
    cv::Point2f npt = camera_calib.at(cam_id)->undistort_cv(good_left.at(i).pt);
    database->update_feature(good_ids_left.at(i), message.timestamp, cam_id, good_left.at(i).pt.x,
                             good_left.at(i).pt.y, npt.x, npt.y);
  }

  // Advance state
  {
    std::lock_guard<std::mutex> lckv(mtx_last_vars);
    img_last[cam_id] = img;
    img_mask_last[cam_id] = mask;
    pts_last[cam_id] = good_left;
    ids_last[cam_id] = good_ids_left;
    desc_last[cam_id] = good_desc_left;
  }
  rT5 = boost::posix_time::microsec_clock::local_time();

  PRINT_ALL("[TIME-SP]: %.4f detect | %.4f match | %.4f merge | %.4f db | total %.4f (%d feats, %d tracked)\n",
            (rT2 - rT1).total_microseconds() * 1e-6, (rT3 - rT2).total_microseconds() * 1e-6,
            (rT4 - rT3).total_microseconds() * 1e-6, (rT5 - rT4).total_microseconds() * 1e-6,
            (rT5 - rT1).total_microseconds() * 1e-6, (int)good_left.size(), num_tracklast);
}

void TrackSuperPoint::feed_stereo(const CameraData &message, size_t msg_id_left, size_t msg_id_right) {
  rT1 = boost::posix_time::microsec_clock::local_time();

  size_t cam_id_left = message.sensor_ids.at(msg_id_left);
  size_t cam_id_right = message.sensor_ids.at(msg_id_right);
  std::lock_guard<std::mutex> lck1(mtx_feeds.at(cam_id_left));
  std::lock_guard<std::mutex> lck2(mtx_feeds.at(cam_id_right));

  // Histogram equalization
  cv::Mat img_left, img_right, mask_left, mask_right;
  if (histogram_method == HistogramMethod::HISTOGRAM) {
    cv::equalizeHist(message.images.at(msg_id_left), img_left);
    cv::equalizeHist(message.images.at(msg_id_right), img_right);
  } else if (histogram_method == HistogramMethod::CLAHE) {
    double eq_clip_limit = 10.0;
    cv::Size eq_win_size = cv::Size(8, 8);
    cv::Ptr<cv::CLAHE> clahe = cv::createCLAHE(eq_clip_limit, eq_win_size);
    clahe->apply(message.images.at(msg_id_left), img_left);
    clahe->apply(message.images.at(msg_id_right), img_right);
  } else {
    img_left = message.images.at(msg_id_left);
    img_right = message.images.at(msg_id_right);
  }
  mask_left = message.masks.at(msg_id_left);
  mask_right = message.masks.at(msg_id_right);

  // First frame
  if (pts_last[cam_id_left].empty() || pts_last[cam_id_right].empty()) {
    std::vector<cv::KeyPoint> good_left, good_right;
    std::vector<size_t> good_ids_left, good_ids_right;
    cv::Mat good_desc_left, good_desc_right;
    perform_detection_stereo(img_left, img_right, mask_left, mask_right, good_left, good_right, good_desc_left,
                             good_desc_right, cam_id_left, cam_id_right, good_ids_left, good_ids_right);
    std::lock_guard<std::mutex> lckv(mtx_last_vars);
    img_last[cam_id_left] = img_left;
    img_last[cam_id_right] = img_right;
    img_mask_last[cam_id_left] = mask_left;
    img_mask_last[cam_id_right] = mask_right;
    pts_last[cam_id_left] = good_left;
    pts_last[cam_id_right] = good_right;
    ids_last[cam_id_left] = good_ids_left;
    ids_last[cam_id_right] = good_ids_right;
    desc_last[cam_id_left] = good_desc_left;
    desc_last[cam_id_right] = good_desc_right;
    return;
  }

  // Detect on both images
  std::vector<cv::KeyPoint> pts_left_new, pts_right_new;
  cv::Mat desc_left_new, desc_right_new;
  std::vector<size_t> ids_left_new, ids_right_new;
  perform_detection_stereo(img_left, img_right, mask_left, mask_right, pts_left_new, pts_right_new, desc_left_new,
                           desc_right_new, cam_id_left, cam_id_right, ids_left_new, ids_right_new);
  rT2 = boost::posix_time::microsec_clock::local_time();

  // Temporal matching for left and right in parallel
  std::vector<cv::DMatch> matches_ll, matches_rr;
  {
    std::thread t([&]() {
      robust_match(pts_last[cam_id_left], pts_left_new, desc_last[cam_id_left], desc_left_new,
                   cam_id_left, cam_id_left, matches_ll);
    });
    robust_match(pts_last[cam_id_right], pts_right_new, desc_last[cam_id_right], desc_right_new,
                 cam_id_right, cam_id_right, matches_rr);
    t.join();
  }
  rT3 = boost::posix_time::microsec_clock::local_time();

  assert(pts_last[cam_id_left].size() == pts_last[cam_id_right].size());
  assert(pts_left_new.size() == pts_right_new.size());

  std::vector<cv::KeyPoint> good_left, good_right;
  std::vector<size_t> good_ids_left, good_ids_right;
  cv::Mat good_desc_left, good_desc_right;
  int num_tracklast = 0;

  for (size_t i = 0; i < pts_left_new.size(); i++) {
    int idll = -1, idrr = -1;
    for (size_t j = 0; j < matches_ll.size(); j++) {
      if (matches_ll[j].trainIdx == (int)i) {
        idll = matches_ll[j].queryIdx;
        break;
      }
    }
    for (size_t j = 0; j < matches_rr.size(); j++) {
      if (matches_rr[j].trainIdx == (int)i) {
        idrr = matches_rr[j].queryIdx;
        break;
      }
    }

    good_left.push_back(pts_left_new[i]);
    good_right.push_back(pts_right_new[i]);
    good_desc_left.push_back(desc_left_new.row((int)i));
    good_desc_right.push_back(desc_right_new.row((int)i));

    if (idll != -1 && idrr != -1 && ids_last[cam_id_left][idll] == ids_last[cam_id_right][idrr]) {
      good_ids_left.push_back(ids_last[cam_id_left][idll]);
      good_ids_right.push_back(ids_last[cam_id_right][idrr]);
      num_tracklast++;
    } else {
      good_ids_left.push_back(ids_left_new[i]);
      good_ids_right.push_back(ids_left_new[i]);
    }
  }
  rT4 = boost::posix_time::microsec_clock::local_time();

  for (size_t i = 0; i < good_left.size(); i++) {
    assert(good_ids_left.at(i) == good_ids_right.at(i));
    cv::Point2f npt_l = camera_calib.at(cam_id_left)->undistort_cv(good_left.at(i).pt);
    cv::Point2f npt_r = camera_calib.at(cam_id_right)->undistort_cv(good_right.at(i).pt);
    database->update_feature(good_ids_left.at(i), message.timestamp, cam_id_left, good_left.at(i).pt.x,
                             good_left.at(i).pt.y, npt_l.x, npt_l.y);
    database->update_feature(good_ids_left.at(i), message.timestamp, cam_id_right, good_right.at(i).pt.x,
                             good_right.at(i).pt.y, npt_r.x, npt_r.y);
  }

  {
    std::lock_guard<std::mutex> lckv(mtx_last_vars);
    img_last[cam_id_left] = img_left;
    img_last[cam_id_right] = img_right;
    img_mask_last[cam_id_left] = mask_left;
    img_mask_last[cam_id_right] = mask_right;
    pts_last[cam_id_left] = good_left;
    pts_last[cam_id_right] = good_right;
    ids_last[cam_id_left] = good_ids_left;
    ids_last[cam_id_right] = good_ids_right;
    desc_last[cam_id_left] = good_desc_left;
    desc_last[cam_id_right] = good_desc_right;
  }
  rT5 = boost::posix_time::microsec_clock::local_time();

  PRINT_ALL("[TIME-SP]: %.4f detect | %.4f match | %.4f merge | %.4f db | total %.4f (%d feats, %d tracked)\n",
            (rT2 - rT1).total_microseconds() * 1e-6, (rT3 - rT2).total_microseconds() * 1e-6,
            (rT4 - rT3).total_microseconds() * 1e-6, (rT5 - rT4).total_microseconds() * 1e-6,
            (rT5 - rT1).total_microseconds() * 1e-6, (int)good_left.size(), num_tracklast);
}

void TrackSuperPoint::perform_detection_monocular(const cv::Mat &img, const cv::Mat &mask,
                                                  std::vector<cv::KeyPoint> &pts, cv::Mat &desc,
                                                  std::vector<size_t> &ids) {
  assert(pts.empty());

  // Run SuperPoint inference (no NMS - we do our own grid filtering)
  std::vector<cv::KeyPoint> kps_all;
  cv::Mat desc_all = SPdetect(sp_model, img, kps_all, sp_threshold, use_cuda);

  if (kps_all.empty() || desc_all.empty()) {
    return;
  }

  // Sort by response (highest score first) so grid keeps the best points
  std::vector<int> order(kps_all.size());
  std::iota(order.begin(), order.end(), 0);
  std::sort(order.begin(), order.end(),
            [&](int a, int b) { return kps_all[a].response > kps_all[b].response; });

  // Build occupancy grid to enforce min_px_dist spacing
  cv::Size grid_size((int)std::ceil((float)img.cols / (float)min_px_dist),
                     (int)std::ceil((float)img.rows / (float)min_px_dist));
  cv::Mat grid_2d = cv::Mat::zeros(grid_size, CV_8UC1);

  for (int idx : order) {
    if ((int)pts.size() >= num_features)
      break;

    const cv::KeyPoint &kp = kps_all[idx];
    int x = (int)kp.pt.x;
    int y = (int)kp.pt.y;
    int x_grid = (int)(kp.pt.x / (float)min_px_dist);
    int y_grid = (int)(kp.pt.y / (float)min_px_dist);

    // Bounds check
    if (x < 0 || x >= img.cols || y < 0 || y >= img.rows)
      continue;
    if (x_grid < 0 || x_grid >= grid_size.width || y_grid < 0 || y_grid >= grid_size.height)
      continue;

    // Skip if too close to an existing feature
    if (grid_2d.at<uint8_t>(y_grid, x_grid) > 127)
      continue;

    // Skip masked regions
    if (!mask.empty() && mask.at<uint8_t>(y, x) == 0)
      continue;

    pts.push_back(kp);
    desc.push_back(desc_all.row(idx));
    ids.push_back(++currid);
    grid_2d.at<uint8_t>(y_grid, x_grid) = 255;
  }
}

void TrackSuperPoint::perform_detection_stereo(const cv::Mat &img0, const cv::Mat &img1, const cv::Mat &mask0,
                                               const cv::Mat &mask1, std::vector<cv::KeyPoint> &pts0,
                                               std::vector<cv::KeyPoint> &pts1, cv::Mat &desc0, cv::Mat &desc1,
                                               size_t cam_id0, size_t cam_id1, std::vector<size_t> &ids0,
                                               std::vector<size_t> &ids1) {
  assert(pts0.empty());
  assert(pts1.empty());

  // Detect independently on each image (SuperPoint is not thread-safe across two models,
  // but we only have one model - run sequentially)
  std::vector<cv::KeyPoint> pts0_ext, pts1_ext;
  cv::Mat desc0_ext, desc1_ext;
  perform_detection_monocular(img0, mask0, pts0_ext, desc0_ext, ids0);
  perform_detection_monocular(img1, mask1, pts1_ext, desc1_ext, ids1);

  // Match left-to-right for stereo constraint
  std::vector<cv::DMatch> stereo_matches;
  robust_match(pts0_ext, pts1_ext, desc0_ext, desc1_ext, cam_id0, cam_id1, stereo_matches);

  // Build occupancy grids to enforce min_px_dist in both images
  cv::Size size0((int)std::ceil((float)img0.cols / (float)min_px_dist),
                 (int)std::ceil((float)img0.rows / (float)min_px_dist));
  cv::Size size1((int)std::ceil((float)img1.cols / (float)min_px_dist),
                 (int)std::ceil((float)img1.rows / (float)min_px_dist));
  cv::Mat grid_2d_0 = cv::Mat::zeros(size0, CV_8UC1);
  cv::Mat grid_2d_1 = cv::Mat::zeros(size1, CV_8UC1);

  // Reset output ids (will be reassigned as stereo pairs)
  ids0.clear();
  ids1.clear();

  for (const auto &m : stereo_matches) {
    int idx0 = m.queryIdx;
    int idx1 = m.trainIdx;

    const cv::KeyPoint &kp0 = pts0_ext[idx0];
    const cv::KeyPoint &kp1 = pts1_ext[idx1];

    int x0_grid = (int)(kp0.pt.x / (float)min_px_dist);
    int y0_grid = (int)(kp0.pt.y / (float)min_px_dist);
    int x1_grid = (int)(kp1.pt.x / (float)min_px_dist);
    int y1_grid = (int)(kp1.pt.y / (float)min_px_dist);

    if (x0_grid < 0 || x0_grid >= size0.width || y0_grid < 0 || y0_grid >= size0.height)
      continue;
    if (x1_grid < 0 || x1_grid >= size1.width || y1_grid < 0 || y1_grid >= size1.height)
      continue;
    if (grid_2d_0.at<uint8_t>(y0_grid, x0_grid) > 127 || grid_2d_1.at<uint8_t>(y1_grid, x1_grid) > 127)
      continue;

    pts0.push_back(kp0);
    pts1.push_back(kp1);
    desc0.push_back(desc0_ext.row(idx0));
    desc1.push_back(desc1_ext.row(idx1));

    size_t new_id = ++currid;
    ids0.push_back(new_id);
    ids1.push_back(new_id);

    grid_2d_0.at<uint8_t>(y0_grid, x0_grid) = 255;
    grid_2d_1.at<uint8_t>(y1_grid, x1_grid) = 255;
  }
}

void TrackSuperPoint::robust_match(const std::vector<cv::KeyPoint> &pts0, const std::vector<cv::KeyPoint> &pts1,
                                   const cv::Mat &desc0, const cv::Mat &desc1, size_t id0, size_t id1,
                                   std::vector<cv::DMatch> &matches) {
  if (desc0.empty() || desc1.empty())
    return;

  std::vector<std::vector<cv::DMatch>> matches0to1, matches1to0;
  matcher->knnMatch(desc0, desc1, matches0to1, 2);
  matcher->knnMatch(desc1, desc0, matches1to0, 2);

  robust_ratio_test(matches0to1);
  robust_ratio_test(matches1to0);

  std::vector<cv::DMatch> matches_good;
  robust_symmetry_test(matches0to1, matches1to0, matches_good);

  if (matches_good.size() < 10)
    return;

  // Undistort points for RANSAC
  std::vector<cv::Point2f> pts0_n, pts1_n;
  for (const auto &m : matches_good) {
    pts0_n.push_back(camera_calib.at(id0)->undistort_cv(pts0[m.queryIdx].pt));
    pts1_n.push_back(camera_calib.at(id1)->undistort_cv(pts1[m.trainIdx].pt));
  }

  std::vector<uchar> mask_rsc;
  double max_f0 = std::max(camera_calib.at(id0)->get_K()(0, 0), camera_calib.at(id0)->get_K()(1, 1));
  double max_f1 = std::max(camera_calib.at(id1)->get_K()(0, 0), camera_calib.at(id1)->get_K()(1, 1));
  double max_f = std::max(max_f0, max_f1);
  cv::findFundamentalMat(pts0_n, pts1_n, cv::FM_RANSAC, 1.0 / max_f, 0.999, mask_rsc);

  for (size_t i = 0; i < matches_good.size(); i++) {
    if (mask_rsc[i] == 1)
      matches.push_back(matches_good[i]);
  }
}

void TrackSuperPoint::robust_ratio_test(std::vector<std::vector<cv::DMatch>> &matches) {
  for (auto &match : matches) {
    if (match.size() > 1) {
      if (match[0].distance / match[1].distance > knn_ratio)
        match.clear();
    } else {
      match.clear();
    }
  }
}

void TrackSuperPoint::robust_symmetry_test(std::vector<std::vector<cv::DMatch>> &matches1,
                                           std::vector<std::vector<cv::DMatch>> &matches2,
                                           std::vector<cv::DMatch> &good_matches) {
  for (auto &m1 : matches1) {
    if (m1.empty() || m1.size() < 2)
      continue;
    for (auto &m2 : matches2) {
      if (m2.empty() || m2.size() < 2)
        continue;
      if (m1[0].queryIdx == m2[0].trainIdx && m2[0].queryIdx == m1[0].trainIdx) {
        good_matches.emplace_back(cv::DMatch(m1[0].queryIdx, m1[0].trainIdx, m1[0].distance));
        break;
      }
    }
  }
}
