# Export LightStereo (opt: pad+stack correlation volume) to fixed-size onnx
# usage: python export_lightstereo.py <openstereo_root> <cfg.yaml> <weights> <H> <W> <out.onnx>
import sys, torch, torch.nn as nn
root, cfg, weights, H, W, out = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]), sys.argv[6]
sys.path.insert(0, root)
from easydict import EasyDict
from stereo.utils.common_utils import config_loader
from stereo.modeling.models.lightstereo.lightstereo import LightStereo
cfgs = EasyDict(config_loader(cfg))
model = LightStereo(cfgs.MODEL)
ck = torch.load(weights, map_location='cpu')
sd = ck.get('model_state', ck.get('state_dict', ck))
sd = {k.replace('module.', '', 1): v for k, v in sd.items()}
missing, unexpected = model.load_state_dict(sd, strict=False)
print('missing', len(missing), missing[:5], 'unexpected', len(unexpected), unexpected[:5])
assert not missing, 'weights not fully loaded'
model.eval()
class Wrap(nn.Module):
    def __init__(s, m): super().__init__(); s.m = m
    def forward(s, l, r): return s.m({'left': l, 'right': r})['disp_pred']
x = torch.randn(1, 3, H, W)
torch.onnx.export(Wrap(model), (x, x), out, opset_version=12, do_constant_folding=True,
                  input_names=['left_img', 'right_img'], output_names=['disp_pred'])
import onnx, onnxsim
m, ok = onnxsim.simplify(onnx.load(out)); assert ok; onnx.save(m, out)
print('exported', out)
