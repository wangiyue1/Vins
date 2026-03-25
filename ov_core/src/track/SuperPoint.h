#ifndef SUPERPOINT_H
#define SUPERPOINT_H

#include <torch/torch.h>
#include <opencv2/opencv.hpp>
#include <vector>

#ifdef EIGEN_MPL2_ONLY
#undef EIGEN_MPL2_ONLY
#endif

namespace ov_core {

/// SuperPoint network architecture (VGG-like encoder + detector head + descriptor head)
struct SuperPointModel : torch::nn::Module {
  SuperPointModel();
  std::vector<torch::Tensor> forward(torch::Tensor x);

  torch::nn::Conv2d conv1a, conv1b;
  torch::nn::Conv2d conv2a, conv2b;
  torch::nn::Conv2d conv3a, conv3b;
  torch::nn::Conv2d conv4a, conv4b;
  torch::nn::Conv2d convPa, convPb;
  torch::nn::Conv2d convDa, convDb;
};

/**
 * @brief Run SuperPoint detection on a grayscale image.
 *
 * @param model  Shared pointer to a loaded SuperPointModel
 * @param img    Grayscale CV_8UC1 image
 * @param keypoints  Output keypoints (filled by this function)
 * @param threshold  Score threshold for keeping a keypoint (e.g. 0.015)
 * @param cuda   Whether to use CUDA (will fall back to CPU if unavailable)
 * @return cv::Mat of shape [N, 256] CV_32FC1 descriptors corresponding to keypoints
 */
cv::Mat SPdetect(std::shared_ptr<SuperPointModel> model, cv::Mat img, std::vector<cv::KeyPoint> &keypoints,
                 double threshold, bool cuda);

} // namespace ov_core

#endif // SUPERPOINT_H
