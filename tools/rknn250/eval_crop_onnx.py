# Host reference crop eval with onnxruntime FP32, same preprocessing as C++ RKNN path.
# usage: python eval_crop_onnx.py <onnx> <H> <W> <list.txt> <crop_w> <crop_h> <top-left|bottom-left> [vis_out.png]
import sys, os, numpy as np, cv2, onnxruntime as ort
onnx_path, H, W, list_txt, CW, CH, anchor = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4], int(sys.argv[5]), int(sys.argv[6]), sys.argv[7]
vis = sys.argv[8] if len(sys.argv) > 8 else None
root = os.path.dirname(os.path.abspath(list_txt))
def read_gt(p):
    if p.endswith('.png'):
        return cv2.imread(p, cv2.IMREAD_ANYDEPTH).astype(np.float32) / 256.0
    with open(p, 'rb') as f:
        f.readline(); w, h = map(int, f.readline().split()); s = float(f.readline())
        d = np.fromfile(f, '<f4' if s < 0 else '>f4').reshape(h, w)
    return np.flipud(d).copy()
so = ort.SessionOptions(); so.intra_op_num_threads = 16
sess = ort.InferenceSession(onnx_path, so, providers=['CPUExecutionProvider'])
mean = np.array([123.675, 116.28, 103.53], np.float32); std = np.array([58.395, 57.12, 57.375], np.float32)
def crop(a):
    y = a.shape[0] - CH if anchor == 'bottom-left' else 0
    return a[y:y + CH, :CW]
def prep(img):
    h, w = img.shape[:2]; s = min(H / h, W / w); fh, fw = int(h * s), int(w * s)
    r = cv2.resize(img, (fw, fh)) if (fh, fw) != (h, w) else img
    r = cv2.copyMakeBorder(r, H - fh, 0, 0, W - fw, cv2.BORDER_REPLICATE)
    r = (cv2.cvtColor(r, cv2.COLOR_BGR2RGB).astype(np.float32) - mean) / std
    return r.transpose(2, 0, 1)[None], s
items = [l.split() for l in open(list_txt) if l.strip()]
tot = b1 = b3 = d1k = cnt = 0
for k, (l, r, g) in enumerate(items):
    L = crop(cv2.imread(os.path.join(root, l))); R = crop(cv2.imread(os.path.join(root, r))); gt = crop(read_gt(os.path.join(root, g)))
    xl, s = prep(L); xr, _ = prep(R)
    d = sess.run(None, {'left_img': xl, 'right_img': xr})[0][0, 0] / s
    ch, cw = int(CH * s), int(CW * s); d = d[H - ch:, :cw]
    if d.shape != gt.shape: d = cv2.resize(d, (CW, CH))
    m = (gt > 0) & (gt < 192); e = np.abs(d - gt)[m]
    tot += e.sum(); b1 += (e > 1).sum(); b3 += (e > 3).sum(); d1k += ((e > 3) & (e > 0.05 * gt[m])).sum(); cnt += m.sum()
    if vis and k == 0:
        vmax = max(float(gt[m].max()), 1.0)
        col = lambda x: cv2.applyColorMap(np.clip(x / vmax * 255, 0, 255).astype(np.uint8), cv2.COLORMAP_JET)
        g_vis = col(gt); g_vis[gt <= 0] = 0
        cv2.imwrite(vis, np.hstack([L, col(d), g_vis]))
print(f'ORT FP32 crop {CW}x{CH} {anchor} (model {H}x{W}) {os.path.basename(list_txt)} {len(items)} frames: '
      f'EPE {tot/cnt:.4f}, bad1 {100*b1/cnt:.3f}%, bad3 {100*b3/cnt:.3f}%, D1-KITTI {100*d1k/cnt:.3f}%, valid px {cnt}')
