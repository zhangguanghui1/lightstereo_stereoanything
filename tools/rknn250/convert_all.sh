#!/bin/bash
# 用 rknn-toolkit2 2.5.0 将 opt onnx 转为 rknn（先修正 ConvTranspose 的 output_padding）
# 用法: PY=/path/to/rknn250/bin/python bash tools/rknn250/convert_all.sh
set -e
PY=${PY:-python3}
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
OUT=$ROOT/models/rknn250; TMP=$(mktemp -d)
mkdir -p "$OUT"
for r in 256_512 576_960; do
  "$PY" -I "$ROOT/tools/rknn250/fix_convtranspose.py" "$ROOT/models/lightstereo_s_sceneflow_general_opt_$r.onnx" "$TMP/fixed_$r.onnx"
  "$PY" -I "$ROOT/tools/rknn250/convert_onnx2rknn.py" "$TMP/fixed_$r.onnx" "$OUT/lightstereo_s_sceneflow_general_opt_$r.rknn" 2
done
rm -rf "$TMP"
