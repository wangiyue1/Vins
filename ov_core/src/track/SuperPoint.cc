#include "SuperPoint.h"

namespace ov_core {

static const int c1 = 64, c2 = 64, c3 = 128, c4 = 128, c5 = 256, d1 = 256;

SuperPointModel::SuperPointModel()
    : conv1a(torch::nn::Conv2dOptions(1, c1, 3).stride(1).padding(1)),
      conv1b(torch::nn::Conv2dOptions(c1, c1, 3).stride(1).padding(1)),
      conv2a(torch::nn::Conv2dOptions(c1, c2, 3).stride(1).padding(1)),
      conv2b(torch::nn::Conv2dOptions(c2, c2, 3).stride(1).padding(1)),
      conv3a(torch::nn::Conv2dOptions(c2, c3, 3).stride(1).padding(1)),
      conv3b(torch::nn::Conv2dOptions(c3, c3, 3).stride(1).padding(1)),
      conv4a(torch::nn::Conv2dOptions(c3, c4, 3).stride(1).padding(1)),
      conv4b(torch::nn::Conv2dOptions(c4, c4, 3).stride(1).padding(1)),
      convPa(torch::nn::Conv2dOptions(c4, c5, 3).stride(1).padding(1)),
      convPb(torch::nn::Conv2dOptions(c5, 65, 1).stride(1).padding(0)),
      convDa(torch::nn::Conv2dOptions(c4, c5, 3).stride(1).padding(1)),
      convDb(torch::nn::Conv2dOptions(c5, d1, 1).stride(1).padding(0)) {
  register_module("conv1a", conv1a);
  register_module("conv1b", conv1b);
  register_module("conv2a", conv2a);
  register_module("conv2b", conv2b);
  register_module("conv3a", conv3a);
  register_module("conv3b", conv3b);
  register_module("conv4a", conv4a);
  register_module("conv4b", conv4b);
  register_module("convPa", convPa);
  register_module("convPb", convPb);
  register_module("convDa", convDa);
  register_module("convDb", convDb);
}

std::vector<torch::Tensor> SuperPointModel::forward(torch::Tensor x) {
  x = torch::relu(conv1a->forward(x));
  x = torch::relu(conv1b->forward(x));
  x = torch::max_pool2d(x, 2, 2);

  x = torch::relu(conv2a->forward(x));
  x = torch::relu(conv2b->forward(x));
  x = torch::max_pool2d(x, 2, 2);

  x = torch::relu(conv3a->forward(x));
  x = torch::relu(conv3b->forward(x));
  x = torch::max_pool2d(x, 2, 2);

  x = torch::relu(conv4a->forward(x));
  x = torch::relu(conv4b->forward(x));

  auto cPa = torch::relu(convPa->forward(x));
  auto semi = convPb->forward(cPa); // [B, 65, H/8, W/8]

  auto cDa = torch::relu(convDa->forward(x));
  auto desc = convDb->forward(cDa); // [B, 256, H/8, W/8]

  // normalize descriptors
  auto dn = torch::norm(desc, 2, 1);
  desc = desc.div(torch::unsqueeze(dn, 1));

  // reshape score map to pixel-level [B, H, W]
  semi = torch::softmax(semi, 1);
  semi = semi.slice(1, 0, 64);        // drop dustbin channel
  semi = semi.permute({0, 2, 3, 1});  // [B, H/8, W/8, 64]
  int Hc = semi.size(1), Wc = semi.size(2);
  semi = semi.contiguous().view({-1, Hc, Wc, 8, 8});
  semi = semi.permute({0, 1, 3, 2, 4});
  semi = semi.contiguous().view({-1, Hc * 8, Wc * 8}); // [B, H, W]

  return {semi, desc};
}

cv::Mat SPdetect(std::shared_ptr<SuperPointModel> model, cv::Mat img, std::vector<cv::KeyPoint> &keypoints,
                 double threshold, bool cuda) {
  // Prepare input tensor
  auto x = torch::from_blob(img.clone().data, {1, 1, img.rows, img.cols}, torch::kByte);
  x = x.to(torch::kFloat) / 255.0f;

  bool use_cuda = cuda && torch::cuda::is_available();
  torch::Device device(use_cuda ? torch::kCUDA : torch::kCPU);
  model->to(device);

  torch::NoGradGuard no_grad;
  auto out = model->forward(x.to(device));
  auto prob = out[0].squeeze(0);  // [H, W]
  auto desc = out[1];             // [1, 256, H/8, W/8]

  // Threshold to find candidate keypoint positions
  auto kpts = torch::nonzero(prob > threshold); // [N, 2]  (row=y, col=x)
  if (kpts.size(0) == 0) {
    return cv::Mat();
  }

  // Sample descriptors at keypoint locations via grid_sample
  auto fkpts = kpts.to(torch::kFloat);
  auto grid = torch::zeros({1, 1, kpts.size(0), 2}).to(device);
  grid[0][0].slice(1, 0, 1) = 2.0f * fkpts.slice(1, 1, 2) / (float)prob.size(1) - 1.0f; // x
  grid[0][0].slice(1, 1, 2) = 2.0f * fkpts.slice(1, 0, 1) / (float)prob.size(0) - 1.0f; // y

  desc = torch::grid_sampler(desc, grid, 0, 0, true); // [1, 256, 1, N]
  desc = desc.squeeze(0).squeeze(1);            // [256, N]

  // Re-normalize sampled descriptors
  auto dn = torch::norm(desc, 2, 0); // norm along dim 0
  desc = desc.div(dn.unsqueeze(0));

  desc = desc.transpose(0, 1).contiguous(); // [N, 256]
  if (use_cuda)
    desc = desc.to(torch::kCPU);

  // Build keypoints with response scores
  keypoints.clear();
  keypoints.reserve(kpts.size(0));
  for (int i = 0; i < kpts.size(0); i++) {
    float y = kpts[i][0].item<float>();
    float x_pos = kpts[i][1].item<float>();
    float response = prob[kpts[i][0]][kpts[i][1]].item<float>();
    keypoints.emplace_back(cv::KeyPoint(x_pos, y, 8.0f, -1.0f, response));
  }

  // Copy descriptor data to cv::Mat (safe deep copy)
  cv::Mat desc_mat(desc.size(0), desc.size(1), CV_32FC1);
  std::memcpy(desc_mat.data, desc.data_ptr<float>(), desc.size(0) * desc.size(1) * sizeof(float));

  return desc_mat;
}

} // namespace ov_core
