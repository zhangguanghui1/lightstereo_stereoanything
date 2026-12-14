# Host reference for Middlebury resize eval with onnxruntime FP32 (same protocol as
# stereo/stereo_lightstereo/eval/middlebury_resize_eval.hpp).
# usage: python eval_middlebury_resize_onnx.py <onnx> <H> <W> <MiddEval3/trainingQ> <dst_w> <dst_h> [vis_dir]
import sys, os, numpy as np, cv2, onnxruntime as ort
onnx_path, H, W, root, DW, DH = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4], int(sys.argv[5]), int(sys.argv[6])
vis_dir = sys.argv[7] if len(sys.argv) > 7 else None

def read_pfm(p):
    with open(p, 'rb') as f:
        f.readline(); w, h = map(int, f.readline().split()); s = float(f.readline())
        d = np.fromfile(f, '<f4' if s < 0 else '>f4').reshape(h, w)
    return np.flipud(d).copy()

so = ort.SessionOptions(); so.intra_op_num_threads = 16
sess = ort.InferenceSession(onnx_path, so, providers=['CPUExecutionProvider'])
mean = np.array([123.675, 116.28, 103.53], np.float32); std = np.array([58.395, 57.12, 57.375], np.float32)

def prep(img):  # same as C++ ResizePad(TOP_RIGHT, EDGE)
    h, w = img.shape[:2]; s = min(H / h, W / w); fh, fw = int(h * s), int(w * s)
    r = cv2.resize(img, (fw, fh)) if (fh, fw) != (h, w) else img
    r = cv2.copyMakeBorder(r, H - fh, 0, 0, W - fw, cv2.BORDER_REPLICATE)
    r = (cv2.cvtColor(r, cv2.COLOR_BGR2RGB).astype(np.float32) - mean) / std
    return r.transpose(2, 0, 1)[None], s, fh, fw

class Acc:
    def __init__(s): s.e = 0.0; s.b = np.zeros(4); s.n = 0
    def add(s, p, g, m):
        e = np.abs(p - g)[m]; s.e += e.sum(); s.b += [(e > t).sum() for t in (0.5, 1, 2, 4)]; s.n += m.sum()
        return e.mean() if e.size else float('nan')
    def __str__(s):
        b = 100 * s.b / s.n
        return f'EPE {s.e/s.n:.4f}, bad0.5 {b[0]:.2f}%, bad1 {b[1]:.2f}%, bad2 {b[2]:.2f}%, bad4 {b[3]:.2f}%, valid px {s.n}'

acc = {k: Acc() for k in ('small_all', 'small_nocc', 'full_all', 'full_nocc')}
for sc in sorted(d for d in os.listdir(root) if os.path.exists(os.path.join(root, d, 'disp0GT.pfm'))):
    p = lambda f: os.path.join(root, sc, f)
    L, R = cv2.imread(p('im0.png')), cv2.imread(p('im1.png'))
    gt = read_pfm(p('disp0GT.pfm')); nocc = cv2.imread(p('mask0nocc.png'), 0)
    h0, w0 = L.shape[:2]; sx = DW / w0
    Ls, Rs = cv2.resize(L, (DW, DH), interpolation=cv2.INTER_AREA), cv2.resize(R, (DW, DH), interpolation=cv2.INTER_AREA)
    xl, s, fh, fw = prep(Ls); xr, *_ = prep(Rs)
    d = sess.run(None, {i.name: v for i, v in zip(sess.get_inputs(), [xl, xr])})[0][0, 0] / s
    d = d[H - fh:, :fw]
    if d.shape != (DH, DW): d = cv2.resize(d, (DW, DH))
    valid = np.isfinite(gt) & (gt > 0); g = np.where(valid, gt, 0).astype(np.float32)
    nn = lambda a: cv2.resize(a, (DW, DH), interpolation=cv2.INTER_NEAREST)
    gs, vs, ns = nn(g) * sx, nn(valid.astype(np.uint8)) > 0, nn(nocc)
    dfull = cv2.resize(d, (w0, h0), interpolation=cv2.INTER_LINEAR) / sx
    e1 = acc['small_all'].add(d, gs, vs); e2 = acc['small_nocc'].add(d, gs, vs & (ns == 255))
    e3 = acc['full_all'].add(dfull, g, valid); acc['full_nocc'].add(dfull, g, valid & (nocc == 255))
    print(f'{sc:12s} ({w0}x{h0}): EPE@{DW}x{DH} all {e1:.3f} / nocc {e2:.3f}, EPE@full all {e3:.3f}')
    if vis_dir:
        os.makedirs(vis_dir, exist_ok=True)
        vmax = max(float(gs[vs].max()), 1.0)
        col = lambda x: cv2.applyColorMap(np.clip(x / vmax * 255, 0, 255).astype(np.uint8), cv2.COLORMAP_JET)
        gv = col(gs); gv[~vs] = 0
        err = np.clip(np.abs(d - gs) / 4 * 255, 0, 255).astype(np.uint8); err[~vs] = 0
        cv2.imwrite(os.path.join(vis_dir, f'{sc}.png'), np.hstack([Ls, col(d), gv, cv2.cvtColor(err, cv2.COLOR_GRAY2BGR)]))
print(f'\nORT FP32 Middlebury resize {DW}x{DH} (model {H}x{W}):')
for k, v in acc.items(): print(f'  [{k:10s}] {v}')
