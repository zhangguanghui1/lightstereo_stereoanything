import sys
from rknn.api import RKNN
onnx_path, out_path = sys.argv[1], sys.argv[2]
rknn = RKNN(verbose=False)
rknn.config(mean_values=[[123.675, 116.28, 103.53], [123.675, 116.28, 103.53]],
            std_values=[[58.395, 57.12, 57.375], [58.395, 57.12, 57.375]],
            target_platform="rk3588", optimization_level=int(sys.argv[3]) if len(sys.argv)>3 else 2)
assert rknn.load_onnx(model=onnx_path) == 0
assert rknn.build(do_quantization=False) == 0
assert rknn.export_rknn(out_path) == 0
rknn.release()
print("done", out_path)
