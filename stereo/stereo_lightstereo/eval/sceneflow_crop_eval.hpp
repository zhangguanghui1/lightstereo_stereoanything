#pragma once

// 裁剪评测：从原图裁出 crop_w x crop_h 的子图，左图 / 右图 / 视差真值使用同一裁剪区域，
// 模型在子图上推理，EPE 直接在子图分辨率上计算（不缩放回原图）。
//
// 支持的数据：列表文件每行 "<left> <right> <gt>"（相对列表文件所在目录）
//   - SceneFlow：gt 为 .pfm（float 视差）
//   - KITTI 2012/2015：gt 为 16 位 .png，视差 = 像素值 / 256，0 表示无效
//
// 裁剪位置只能贴左边（TOP_LEFT / BOTTOM_LEFT）：左图 x 处像素的匹配点在右图 x-d 处，
// 仍落在右图同一裁剪框内，双目几何是自洽的。

#include <deque>
#include <filesystem>
#include <fstream>
#include <future>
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

enum class CropAnchor { TOP_LEFT, BOTTOM_LEFT };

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

// KITTI 视差真值：uint16 png，disp = value / 256，0 为无效像素
inline cv::Mat1f ReadKittiDispPng(const std::string &path)
{
  cv::Mat raw = cv::imread(path, cv::IMREAD_ANYDEPTH);
  if (raw.empty() || raw.type() != CV_16UC1)
    throw std::runtime_error("Failed to read KITTI uint16 disparity png: " + path);
  cv::Mat1f disp;
  raw.convertTo(disp, CV_32F, 1.0 / 256.0);
  return disp;
}

inline cv::Mat1f ReadDispGt(const std::string &path)
{
  const std::string ext = std::filesystem::path(path).extension().string();
  if (ext == ".pfm") return ReadPfm(path);
  if (ext == ".png") return ReadKittiDispPng(path);
  throw std::runtime_error("Unsupported disparity gt format: " + path);
}

inline cv::Rect CropRoi(const cv::Size &img, int crop_w, int crop_h, CropAnchor anchor)
{
  const int y = (anchor == CropAnchor::BOTTOM_LEFT) ? img.height - crop_h : 0;
  return {0, y, crop_w, crop_h};
}

inline const char *AnchorName(CropAnchor anchor)
{
  return anchor == CropAnchor::BOTTOM_LEFT ? "bottom-left" : "top-left";
}

inline void EvalCrop(const std::shared_ptr<BaseStereoMatchingModel> &model,
                     const std::string                              &val_txt_path,
                     const int                                       crop_w,
                     const int                                       crop_h,
                     const CropAnchor                                anchor   = CropAnchor::TOP_LEFT,
                     const float                                     max_disp = 192.f,
                     const std::string                              &per_frame_csv = "")
{
  namespace fs = std::filesystem;
  std::ifstream infile(val_txt_path);
  if (!infile) throw std::runtime_error("Failed to open file : " + val_txt_path);

  const fs::path root = fs::path(val_txt_path).parent_path();
  std::vector<std::tuple<std::string, std::string, std::string>> items;
  std::string l, r, g;
  while (infile >> l >> r >> g)
    items.emplace_back((root / l).string(), (root / r).string(), (root / g).string());
  if (items.empty()) throw std::runtime_error("Empty list file: " + val_txt_path);

  model->InitPipeline();

  // 滑动窗口异步推理：保持 kInFlight 帧在流水线中，兼顾吞吐和内存
  constexpr size_t kInFlight = 8;
  struct InFlight {
    std::future<cv::Mat> fut;
    cv::Mat1f            gt;
    std::string          name;
  };
  std::deque<InFlight> inflight;

  // 逐帧结果：frame,valid_px,epe,bad1_pct,bad3_pct,d1_kitti_pct,gt_max_disp,out_of_view_pct
  std::ofstream csv;
  if (!per_frame_csv.empty())
  {
    csv.open(per_frame_csv);
    if (!csv) throw std::runtime_error("Failed to open per-frame csv: " + per_frame_csv);
    csv << "frame,valid_px,epe,bad1_pct,bad3_pct,d1_kitti_pct,gt_max_disp,out_of_view_pct\n";
  }
  // 列索引 x < gt 的像素：其匹配点落在右图裁剪框左侧之外
  cv::Mat1f col_idx(crop_h, crop_w);
  for (int y = 0; y < crop_h; ++y)
    for (int x = 0; x < crop_w; ++x) col_idx(y, x) = static_cast<float>(x);

  double total_epe = 0.0;
  size_t total_bad1 = 0, total_bad3 = 0, total_d1_kitti = 0, total_pixels = 0, done = 0;

  auto consume = [&]() {
    InFlight item = std::move(inflight.front());
    inflight.pop_front();
    cv::Mat         pred = item.fut.get();
    const cv::Mat1f &gt  = item.gt;
    if (pred.size() != gt.size()) throw std::runtime_error("Predicted/GT disp size mismatch!");

    cv::Mat1b mask = (gt > 0) & (gt < max_disp);
    cv::Mat1f abs_diff;
    cv::absdiff(pred, gt, abs_diff);
    const int valid = cv::countNonZero(mask);
    if (valid > 0)
    {
      cv::Mat1f mask_f;
      mask.convertTo(mask_f, CV_32F, 1.0 / 255.0); // 0/255 -> 0/1
      const double epe  = cv::sum(abs_diff.mul(mask_f))[0];
      const int    bad1 = cv::countNonZero((abs_diff > 1.f) & mask);
      const int    bad3 = cv::countNonZero((abs_diff > 3.f) & mask);
      // KITTI 官方 D1：误差 > 3px 且 > 5% * gt
      cv::Mat1f rel_thr = gt * 0.05f;
      const int d1      = cv::countNonZero((abs_diff > 3.f) & (abs_diff > rel_thr) & mask);
      total_epe += epe;
      total_bad1 += bad1;
      total_bad3 += bad3;
      total_d1_kitti += d1;
      total_pixels += valid;

      if (csv.is_open())
      {
        double gt_max = 0.0;
        cv::minMaxLoc(gt, nullptr, &gt_max, nullptr, nullptr, mask);
        const int oov = cv::countNonZero((col_idx < gt) & mask);
        const double v = static_cast<double>(valid);
        csv << item.name << "," << valid << "," << epe / v << "," << 100.0 * bad1 / v << ","
            << 100.0 * bad3 / v << "," << 100.0 * d1 / v << "," << gt_max << ","
            << 100.0 * oov / v << "\n";
      }
    }
    else if (csv.is_open())
    {
      csv << item.name << ",0,,,,,,\n";
    }
    ++done;
    if (done % 50 == 0 || done == items.size())
      std::cout << "\r[" << done << "/" << items.size() << "]" << std::flush;
  };

  for (const auto &[lp, rp, gp] : items)
  {
    cv::Mat   left  = cv::imread(lp, cv::IMREAD_COLOR);
    cv::Mat   right = cv::imread(rp, cv::IMREAD_COLOR);
    cv::Mat1f gt    = ReadDispGt(gp);
    if (left.empty() || right.empty()) throw std::runtime_error("Failed to read image: " + lp);
    if (left.size() != right.size() || left.size() != gt.size())
      throw std::runtime_error("Left/right/gt size mismatch: " + lp);
    if (left.cols < crop_w || left.rows < crop_h)
      throw std::runtime_error("Image smaller than crop: " + lp);

    const cv::Rect roi = CropRoi(left.size(), crop_w, crop_h, anchor);
    // clone: ROI 不连续，前处理按连续内存读取
    cv::Mat   left_crop  = left(roi).clone();
    cv::Mat   right_crop = right(roi).clone();
    cv::Mat1f gt_crop    = gt(roi).clone();

    auto fut = model->ComputeDispAsync(left_crop, right_crop);
    if (!fut.valid()) throw std::runtime_error("Failed to call compute disp async API!");
    inflight.push_back({std::move(fut), gt_crop, fs::path(lp).filename().string()});
    if (inflight.size() >= kInFlight) consume();
  }
  while (!inflight.empty()) consume();

  if (total_pixels == 0) throw std::runtime_error("No valid gt pixels in crops!");
  const double n = static_cast<double>(total_pixels);
  std::cout << "\nFinished crop(" << crop_w << "x" << crop_h << ", " << AnchorName(anchor)
            << ") validation on " << fs::path(val_txt_path).filename().string()
            << ", EPE: " << total_epe / n
            << ", bad1(>1px): " << 100.0 * total_bad1 / n << "%"
            << ", bad3(>3px): " << 100.0 * total_bad3 / n << "%"
            << ", D1-KITTI(>3px&>5%): " << 100.0 * total_d1_kitti / n << "%"
            << ", frames: " << done << ", valid px: " << total_pixels << std::endl;
  if (csv.is_open()) std::cout << "Per-frame results: " << per_frame_csv << std::endl;
}

} // namespace sceneflow_crop
} // namespace easy_deploy

// 注册一个裁剪评测用例：FACTORY 返回 {model, val_txt_path}（val_txt_path 会被 TXT 覆盖，若 TXT 非空）
#define RegisterEvalCrop(NAME, FACTORY, TXT, CROP_W, CROP_H, ANCHOR)                          \
  static struct NAME##_CropReg {                                                              \
    NAME##_CropReg()                                                                          \
    {                                                                                         \
      ::easy_deploy::FixtureRegistry::instance().add(#NAME, []() {                            \
        auto [model, default_txt] = FACTORY();                                                \
        const std::string txt     = std::string(TXT).empty() ? default_txt : std::string(TXT); \
        ::easy_deploy::sceneflow_crop::EvalCrop(model, txt, CROP_W, CROP_H,                   \
                                                ::easy_deploy::sceneflow_crop::CropAnchor::ANCHOR, \
                                                192.f, #NAME "_per_frame.csv");               \
      });                                                                                     \
    }                                                                                         \
  } NAME##_crop_reg_obj;

// 兼容旧名字：SceneFlow 左上角裁剪
#define RegisterEvalSceneFlowCrop(NAME, FACTORY, CROP_W, CROP_H) \
  RegisterEvalCrop(NAME, FACTORY, "", CROP_W, CROP_H, TOP_LEFT)
