#include "image_processing_utils/image_processing_utils.hpp"
#include "stereo_lightstereo/lightstereo.hpp"
#include "eval_utils/stereo_matching_eval_utils.hpp"
#include "sceneflow_crop_eval.hpp"
#include "middlebury_resize_eval.hpp"

using namespace easy_deploy;

#ifdef ENABLE_TENSORRT

#include "trt_core/trt_core.hpp"

class EvalAccuracyLightStereoTensorRTFixture : public EvalAccuracyStereoMatchingFixture {
public:
  SetUpReturnType SetUp() override
  {
    auto engine =
        CreateTrtInferCore("/workspace/models/lightstereo_s_sceneflow_general_opt_576_960.engine");
    auto preprocess_block = CreateCudaImageProcessingResizePad(
        ImageProcessingPadMode::TOP_RIGHT, ImageProcessingPadValue::EDGE, true, true,
        {123.675, 116.28, 103.53}, {58.395, 57.12, 57.375});

    auto model = CreateLightStereoModel(engine, preprocess_block, 576, 960,
                                        {"left_img", "right_img"}, {"disp_pred"});

    const std::string sceneflow_val_txt_path =
        "/workspace/test_data/sceneflow/sceneflow_finalpass_test.txt";
    return {model, sceneflow_val_txt_path};
  }
};

RegisterEvalAccuracyStereoMatching(EvalAccuracyLightStereoTensorRTFixture);

#endif

#ifdef ENABLE_ORT

#include "ort_core/ort_core.hpp"

class EvalAccuracyLightStereoOnnxRuntimeFixture : public EvalAccuracyStereoMatchingFixture {
public:
  SetUpReturnType SetUp() override
  {
    auto engine =
        CreateOrtInferCore("/workspace/models/lightstereo_s_sceneflow_general_opt_576_960.onnx",
                           {{"left_img", {1, 3, 576, 960}}, {"right_img", {1, 3, 576, 960}}},
                           {{"disp_pred", {1, 1, 576, 960}}});
    auto preprocess_block = CreateCpuImageProcessingResizePad(
        ImageProcessingPadMode::TOP_RIGHT, ImageProcessingPadValue::EDGE, true, true,
        {123.675, 116.28, 103.53}, {58.395, 57.12, 57.375});

    auto model = CreateLightStereoModel(engine, preprocess_block, 576, 960,
                                        {"left_img", "right_img"}, {"disp_pred"});

    const std::string sceneflow_val_txt_path =
        "/workspace/test_data/sceneflow/sceneflow_finalpass_test.txt";
    return {model, sceneflow_val_txt_path};
  }
};

RegisterEvalAccuracyStereoMatching(EvalAccuracyLightStereoOnnxRuntimeFixture);

#endif

#ifdef ENABLE_RKNN

#include "rknn_core/rknn_core.hpp"

class EvalAccuracyLightStereoRknnFixture : public EvalAccuracyStereoMatchingFixture {
public:
  SetUpReturnType SetUp() override
  {
    auto engine = CreateRknnInferCore(
        "/workspace/models/lightstereo_s_sceneflow_general_opt_576_960.rknn",
        {{"left_img", RknnInputTensorType::RK_UINT8}, {"right_img", RknnInputTensorType::RK_UINT8}},
        5, 3);
    auto preprocess_block = CreateCpuImageProcessingResizePad(
        ImageProcessingPadMode::TOP_RIGHT, ImageProcessingPadValue::EDGE, false, false, {}, {});

    auto model = CreateLightStereoModel(engine, preprocess_block, 576, 960,
                                        {"left_img", "right_img"}, {"disp_pred"});

    const std::string sceneflow_val_txt_path =
        "/workspace/test_data/sceneflow/sceneflow_finalpass_test.txt";
    return {model, sceneflow_val_txt_path};
  }
};

RegisterEvalAccuracyStereoMatching(EvalAccuracyLightStereoRknnFixture);

// 256x320 模型输入：SceneFlow 960x540 图像会被缩到 320x180 再推理，
// 用于评估低分辨率输入带来的精度损失（EPE 在原图分辨率上计算）。
class EvalAccuracyLightStereoRknn256x320Fixture : public EvalAccuracyStereoMatchingFixture {
public:
  SetUpReturnType SetUp() override
  {
    auto engine = CreateRknnInferCore(
        "/workspace/models/rknn250/stereoanything_lightstereo_s_256_320.rknn",
        {{"left_img", RknnInputTensorType::RK_UINT8}, {"right_img", RknnInputTensorType::RK_UINT8}},
        5, 3);
    auto preprocess_block = CreateCpuImageProcessingResizePad(
        ImageProcessingPadMode::TOP_RIGHT, ImageProcessingPadValue::EDGE, false, false, {}, {});

    auto model = CreateLightStereoModel(engine, preprocess_block, 256, 320,
                                        {"left_img", "right_img"}, {"disp_pred"});

    const std::string sceneflow_val_txt_path =
        "/workspace/test_data/sceneflow/sceneflow_finalpass_test.txt";
    return {model, sceneflow_val_txt_path};
  }
};

RegisterEvalAccuracyStereoMatching(EvalAccuracyLightStereoRknn256x320Fixture);

// 裁剪评测：SceneFlow 原图左上角裁 320x240 子图（左/右/真值相同区域），
// 模型输入 256x320（顶部补 16 行，推理后裁掉），EPE 在 320x240 子图上直接计算。
static EvalAccuracyStereoMatchingFixture::SetUpReturnType CreateLightStereoRknn256x320ForCrop()
{
  return EvalAccuracyLightStereoRknn256x320Fixture().SetUp();
}
RegisterEvalSceneFlowCrop(EvalCropLightStereoRknn256x320, CreateLightStereoRknn256x320ForCrop,
                          320, 240);

// KITTI 2015（training 200 帧，左 image_2 / 右 image_3 / 第 10 帧）：
// 从原图（约 1242x375）左下角裁 320x240，真值同样裁剪，EPE 在子图上计算。
//   occ: 全部有效像素（KITTI 官方 D1-all 口径）；noc: 仅非遮挡像素
RegisterEvalCrop(EvalKittiCropLightStereoRknn256x320_occ, CreateLightStereoRknn256x320ForCrop,
                 "/workspace/test_data/KITTI15/kitti15_train200_occ.txt", 320, 240,
                 BOTTOM_LEFT);
RegisterEvalCrop(EvalKittiCropLightStereoRknn256x320_noc, CreateLightStereoRknn256x320ForCrop,
                 "/workspace/test_data/KITTI15/kitti15_train200_noc.txt", 320, 240,
                 BOTTOM_LEFT);

// Middlebury 2014 trainingQ（15 个场景，约 718x496）：左右图直接 resize 到 320x240，
// 送入 256x320 模型；EPE 同时在 320x240 和原始分辨率下统计（all / nocc）。
RegisterEvalMiddleburyResize(EvalMiddleburyResizeLightStereoRknn256x320,
                             CreateLightStereoRknn256x320ForCrop,
                             "/workspace/test_data/Middlebury/MiddEval3/trainingQ", 320, 240);

#endif

EVAL_MAIN()
