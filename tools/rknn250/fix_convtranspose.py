# Rewrite ConvTranspose output_padding into asymmetric pads (equivalent math), for rknn-toolkit2 2.5.0
import sys, onnx, numpy as np, onnxruntime as ort
src, dst = sys.argv[1], sys.argv[2]
m = onnx.load(src); cnt = 0
for n in m.graph.node:
    if n.op_type != 'ConvTranspose': continue
    at = {a.name: a for a in n.attribute}
    if 'output_padding' not in at: continue
    op = list(at['output_padding'].ints)
    if not any(op): continue
    pads = list(at['pads'].ints); k = len(op)
    for i in range(k):
        assert pads[k+i] >= op[i], (n.name, pads, op)
        pads[k+i] -= op[i]
    at['pads'].ints[:] = pads
    n.attribute.remove(at['output_padding']); cnt += 1
onnx.save(m, dst); print('patched', cnt, 'ConvTranspose nodes')
H, W = [d.dim_value for d in m.graph.input[0].type.tensor_type.shape.dim][2:]
rng = np.random.default_rng(0)
feed = {i.name: rng.random((1,3,H,W), dtype=np.float32) for i in m.graph.input}
a = ort.InferenceSession(src, providers=['CPUExecutionProvider']).run(None, feed)[0]
b = ort.InferenceSession(dst, providers=['CPUExecutionProvider']).run(None, feed)[0]
print('shape', a.shape, b.shape, 'max abs diff', float(np.abs(a-b).max()))
