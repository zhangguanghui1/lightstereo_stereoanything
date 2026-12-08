#pragma once

// SceneFlow 裁剪评测：从原图（960x540）左上角裁出 crop_w x crop_h 的子图，
// 左图 / 右图 / 视差真值使用同一裁剪区域，模型在子图上推理，
// EPE 直接在子图分辨率上计算（不缩放回原图）。
//
// 左上角裁剪对双目是自洽的：左图 x 处像素的匹配点在右图 x-d 处，仍落在右图同一裁剪框内；
// 只有 x < d 的左边缘像素在右图中不可见（这一点与整图评测相同）。

#include <deque>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

#include <opencv2/opencv.hpp>

#include "deploy_core/base_stereo.hpp"
#include "eval_utils/my_fixture.hpp"

namespace easy_deploy {
namespace sceneflow_crop {

inline cv::Mat1f ReadPfm(const std::string &path)
{
  std::ifstream file(path, std::ios::binary);
  if (!file) throw std::runtime_error("Failed to open pfm: " + path);

  std::string tag;
  int         width = 0, height = 0;
  float       scale = 0.f;
  file >> tag >> width >> height >> scale;
  file.get(); // 消耗换行符
  if (tag != "Pf") throw std::runtime_error("Unsupported PFM format: " + tag);
  if (scale >= 0.f) throw std::runtime_error("Big endian PFM not supported: " + path);

  cv::Mat1f image(height, width);
  file.read(reinterpret_cast<char *>(image.data), sizeof(float) * width * height);
  cv::Mat1f flipped;
  cv::flip(image, flipped, 0); // PFM 从左下角开始存储
  return flipped;
}

inline void EvalSceneFlowCrop(const std::shared_ptr<BaseStereoMatchingModel> &model,
                              const std::string                              &sceneflow_val_txt_path,
                              const int                                       crop_w,
                              const int                                       crop_h,
                              const float                                     max_disp = 192.f)
{
  namespace fs = std::filesystem;
  std::ifstream infile(sceneflow_val_txt_path);
  if (!infile) throw std::runtime_error("Failed to open file : " + sceneflow_val_txt_path);

  const fs::path                                                root = fs::path(sceneflow_val_txt_path).parent_path();
  std::vector<std::tuple<std::string, std::string, std::string>> items;
  std::string                                                   l, r, g;
  while (infile >> l >> r >> g)
    items.emplace_back((root / l).string(), (root / r).string(), (root / g).string());

  const cv::Rect roi(0, 0, crop_w, crop_h);
  model->InitPipeline();

  // 滑动窗口异步推理：保持 kInFlight 帧在流水线中，兼顾吞吐和内存
  constexpr size_t                                  kInFlight = 8;
  std::deque<std::pair<std::future<cv::Mat>, cv::Mat1f>> inflight;

  double total_epe = 0.0, total_bad1 = 0.0, total_bad3 = 0.0;
  size_t total_pixels = 0, done = 0;

  auto consume = [&]() {
    auto [fut, gt] = std::move(inflight.front());
    inflight.pop_front();
    cv::Mat pred = fut.get();
    if (pred.size() != gt.size())
      throw std::runtime_error("Predicted/GT disp size mismatch!");

    cv::Mat1b mask = (gt > 0) & (gt < max_disp);
    cv::Mat1f abs_diff;
    cv::absdiff(pred, gt, abs_diff);
    const int valid = cv::countNonZero(mask);
    if (valid > 0)
    {
      cv::Mat1f mask_f;
      mask.convertTo(mask_f, CV_32F, 1.0 / 255.0); // 0/255 -> 0/1
      total_epe += cv::sum(abs_diff.mul(mask_f))[0];
      total_bad1 += cv::countNonZero((abs_diff > 1.f) & mask);
      total_bad3 += cv::countNonZero((abs_diff > 3.f) & mask);
      total_pixels += valid;
    }
    if (++done % 200 == 0 || done == items.size())
      std::cout << "\r[" << done << "/" << items.size() << "]" << std::flush;
  };

  for (const auto &[lp, rp, gp] : items)
  {
    cv::Mat   left  = cv::imread(lp, cv::IMREAD_COLOR);
    cv::Mat   right = cv::imread(rp, cv::IMREAD_COLOR);
    cv::Mat1f gt    = ReadPfm(gp);
    if (left.empty() || right.empty()) throw std::runtime_error("Failed to read image: " + lp);
    if (left.cols < crop_w || left.rows < crop_h)
      throw std::runtime_error("Image smaller than crop: " + lp);

    // clone: ROI 不连续，前处理按连续内存读取
    cv::Mat   left_crop  = left(roi).clone();
    cv::Mat   right_crop = right(roi).clone();
    cv::Mat1f gt_crop    = gt(roi).clone();

    auto fut = model->ComputeDispAsync(left_crop, right_crop);
    if (!fut.valid()) throw std::runtime_error("Failed to call compute disp async API!");
    inflight.emplace_back(std::move(fut), gt_crop);
    if (inflight.size() >= kInFlight) consume();
  }
  while (!inflight.empty()) consume();

  std::cout << "\nFinished SceneFlow crop(" << crop_w << "x" << crop_h << ") validation, "
            << "EPE: " << total_epe / total_pixels
            << ", D1(>1px): " << 100.0 * total_bad1 / total_pixels << "%"
            << ", D3(>3px): " << 100.0 * total_bad3 / total_pixels << "%"
            << ", frames: " << done << std::endl;
}

} // namespace sceneflow_crop
} // namespace easy_deploy

// 注册一个裁剪评测用例：FACTORY 返回 {model, sceneflow_val_txt_path}
#define RegisterEvalSceneFlowCrop(NAME, FACTORY, CROP_W, CROP_H)                              \
  static struct NAME##_CropReg {                                                              \
    NAME##_CropReg()                                                                          \
    {                                                                                         \
      ::easy_deploy::FixtureRegistry::instance().add(#NAME, []() {                            \
        auto [model, txt] = FACTORY();                                                        \
        ::easy_deploy::sceneflow_crop::EvalSceneFlowCrop(model, txt, CROP_W, CROP_H);         \
      });                                                                                     \
    }                                                                                         \
  } NAME##_crop_reg_obj;
