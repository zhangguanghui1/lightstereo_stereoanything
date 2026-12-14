#pragma once

// Middlebury 2014 (MiddEval3) 缩放评测：
//   左右图直接 resize 到 dst_w x dst_h（如 320x240，不保持宽高比），送入模型，
//   预测视差分别在两种分辨率下与真值比较：
//     - 缩放分辨率（dst_w x dst_h）：真值最近邻缩小，视差乘 sx = dst_w / W
//     - 原始分辨率（W x H）       ：预测双线性放大，视差乘 W / dst_w
//   区域：all（全部有效像素）/ nocc（mask0nocc.png == 255 的非遮挡像素）
//
// 数据目录结构：<root>/<scene>/{im0.png, im1.png, disp0GT.pfm, mask0nocc.png}
// 真值中 inf 表示无效像素。

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include <opencv2/opencv.hpp>

#include "deploy_core/base_stereo.hpp"
#include "eval_utils/my_fixture.hpp"
#include "sceneflow_crop_eval.hpp"

namespace easy_deploy {
namespace middlebury_resize {

struct Accum {
  double epe = 0.0;
  size_t bad05 = 0, bad1 = 0, bad2 = 0, bad4 = 0, n = 0;

  // 累加一帧，返回该帧指标（用于逐帧输出）
  Accum Add(const cv::Mat1f &pred, const cv::Mat1f &gt, const cv::Mat1b &mask)
  {
    Accum f;
    for (int y = 0; y < gt.rows; ++y)
      for (int x = 0; x < gt.cols; ++x)
      {
        if (!mask(y, x)) continue;
        const float e = std::abs(pred(y, x) - gt(y, x));
        f.epe += e;
        f.bad05 += e > 0.5f;
        f.bad1 += e > 1.f;
        f.bad2 += e > 2.f;
        f.bad4 += e > 4.f;
        ++f.n;
      }
    epe += f.epe;
    bad05 += f.bad05;
    bad1 += f.bad1;
    bad2 += f.bad2;
    bad4 += f.bad4;
    n += f.n;
    return f;
  }

  std::string Csv() const
  {
    const double v = std::max<double>(n, 1);
    return std::to_string(n) + "," + std::to_string(epe / v) + "," + std::to_string(100.0 * bad05 / v) +
           "," + std::to_string(100.0 * bad1 / v) + "," + std::to_string(100.0 * bad2 / v) + "," +
           std::to_string(100.0 * bad4 / v);
  }

  void Print(const std::string &tag) const
  {
    const double v = std::max<double>(n, 1);
    std::cout << tag << " EPE: " << epe / v << ", bad0.5: " << 100.0 * bad05 / v
              << "%, bad1: " << 100.0 * bad1 / v << "%, bad2: " << 100.0 * bad2 / v
              << "%, bad4: " << 100.0 * bad4 / v << "%, valid px: " << n << std::endl;
  }
};

inline void EvalResize(const std::shared_ptr<BaseStereoMatchingModel> &model,
                       const std::string                              &root,
                       const int                                       dst_w,
                       const int                                       dst_h,
                       const std::string                              &per_frame_csv = "")
{
  namespace fs = std::filesystem;
  std::vector<fs::path> scenes;
  for (const auto &e : fs::directory_iterator(root))
    if (e.is_directory() && fs::exists(e.path() / "disp0GT.pfm")) scenes.push_back(e.path());
  std::sort(scenes.begin(), scenes.end());
  if (scenes.empty()) throw std::runtime_error("No Middlebury scenes found in: " + root);

  model->InitPipeline();

  std::ofstream csv;
  if (!per_frame_csv.empty())
  {
    csv.open(per_frame_csv);
    if (!csv) throw std::runtime_error("Failed to open per-frame csv: " + per_frame_csv);
    csv << "scene,width,height";
    for (const char *g : {"small_all", "small_nocc", "full_all", "full_nocc"})
      for (const char *m : {"valid_px", "epe", "bad05_pct", "bad1_pct", "bad2_pct", "bad4_pct"})
        csv << "," << g << "_" << m;
    csv << "\n";
  }

  Accum small_all, small_nocc, full_all, full_nocc;
  for (const auto &s : scenes)
  {
    cv::Mat   left  = cv::imread((s / "im0.png").string(), cv::IMREAD_COLOR);
    cv::Mat   right = cv::imread((s / "im1.png").string(), cv::IMREAD_COLOR);
    cv::Mat1f gt    = sceneflow_crop::ReadPfm((s / "disp0GT.pfm").string());
    cv::Mat1b nocc  = cv::imread((s / "mask0nocc.png").string(), cv::IMREAD_GRAYSCALE);
    if (left.empty() || right.empty() || nocc.empty())
      throw std::runtime_error("Failed to read scene: " + s.string());
    const int   W = left.cols, H = left.rows;
    const float sx = static_cast<float>(dst_w) / W;

    cv::Mat left_s, right_s;
    cv::resize(left, left_s, {dst_w, dst_h}, 0, 0, cv::INTER_AREA);
    cv::resize(right, right_s, {dst_w, dst_h}, 0, 0, cv::INTER_AREA);

    auto fut = model->ComputeDispAsync(left_s, right_s);
    if (!fut.valid()) throw std::runtime_error("Failed to call compute disp async API!");
    cv::Mat1f pred_s = fut.get();
    if (pred_s.size() != left_s.size()) throw std::runtime_error("Predicted disp size mismatch!");

    // 原始分辨率
    cv::Mat1b valid_full = (gt == gt) & (gt > 0) & (gt < std::numeric_limits<float>::infinity());
    cv::Mat1f pred_full;
    cv::resize(pred_s, pred_full, {W, H}, 0, 0, cv::INTER_LINEAR);
    pred_full *= 1.f / sx;
    // inf 参与 absdiff 不影响结果（被 mask 掉），但避免 NaN 传播，置 0
    cv::Mat1f gt_clean = gt.clone();
    gt_clean.setTo(0.f, ~valid_full);

    // 缩放分辨率：真值最近邻缩小
    cv::Mat1f gt_s;
    cv::Mat1b valid_s, nocc_s;
    cv::resize(gt_clean, gt_s, {dst_w, dst_h}, 0, 0, cv::INTER_NEAREST);
    cv::resize(valid_full, valid_s, {dst_w, dst_h}, 0, 0, cv::INTER_NEAREST);
    cv::resize(nocc, nocc_s, {dst_w, dst_h}, 0, 0, cv::INTER_NEAREST);
    gt_s *= sx;

    const Accum fsa = small_all.Add(pred_s, gt_s, valid_s);
    const Accum fsn = small_nocc.Add(pred_s, gt_s, valid_s & (nocc_s == 255));
    const Accum ffa = full_all.Add(pred_full, gt_clean, valid_full);
    const Accum ffn = full_nocc.Add(pred_full, gt_clean, valid_full & (nocc == 255));

    std::cout << s.filename().string() << " (" << W << "x" << H << "): EPE@" << dst_w << "x"
              << dst_h << " all " << fsa.epe / std::max<size_t>(fsa.n, 1) << " / nocc "
              << fsn.epe / std::max<size_t>(fsn.n, 1) << ", EPE@full all "
              << ffa.epe / std::max<size_t>(ffa.n, 1) << std::endl;
    if (csv.is_open())
      csv << s.filename().string() << "," << W << "," << H << "," << fsa.Csv() << "," << fsn.Csv()
          << "," << ffa.Csv() << "," << ffn.Csv() << "\n";
  }

  const std::string sz = std::to_string(dst_w) + "x" + std::to_string(dst_h);
  std::cout << "\nFinished Middlebury resize(" << sz << ") validation on " << scenes.size()
            << " scenes" << std::endl;
  small_all.Print("[@" + sz + "  all ]");
  small_nocc.Print("[@" + sz + "  nocc]");
  full_all.Print("[@full     all ]");
  full_nocc.Print("[@full     nocc]");
  if (csv.is_open()) std::cout << "Per-frame results: " << per_frame_csv << std::endl;
}

} // namespace middlebury_resize
} // namespace easy_deploy

// 注册 Middlebury 缩放评测：FACTORY 返回 {model, 任意}，ROOT 为 trainingQ/H/F 目录
#define RegisterEvalMiddleburyResize(NAME, FACTORY, ROOT, DST_W, DST_H)                     \
  static struct NAME##_MbReg {                                                              \
    NAME##_MbReg()                                                                          \
    {                                                                                       \
      ::easy_deploy::FixtureRegistry::instance().add(#NAME, []() {                          \
        auto [model, unused] = FACTORY();                                                   \
        (void)unused;                                                                       \
        ::easy_deploy::middlebury_resize::EvalResize(model, ROOT, DST_W, DST_H,             \
                                                     #NAME "_per_frame.csv");               \
      });                                                                                   \
    }                                                                                       \
  } NAME##_mb_reg_obj;
