# Host reference: crop top-left CWxCH from left/right/gt, run ORT FP32 with same preprocessing as C++ (TOP_RIGHT edge pad), EPE on crop
import sys, os, numpy as np, cv2, onnxruntime as ort
onnx_path, H, W, list_txt, CW, CH = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4], int(sys.argv[5]), int(sys.argv[6])
root = os.path.dirname(list_txt)
def read_pfm(p):
    with open(p, 'rb') as f:
        f.readline(); w, h = map(int, f.readline().split()); s = float(f.readline())
        d = np.fromfile(f, '<f4' if s < 0 else '>f4').reshape(h, w)
    return np.flipud(d)
so = ort.SessionOptions(); so.intra_op_num_threads = 16
sess = ort.InferenceSession(onnx_path, so, providers=['CPUExecutionProvider'])
mean = np.array([123.675, 116.28, 103.53], np.float32); std = np.array([58.395, 57.12, 57.375], np.float32)
def prep(img):
    h, w = img.shape[:2]; s = min(H / h, W / w); fh, fw = int(h * s), int(w * s)
    r = cv2.resize(img, (fw, fh)) if (fh, fw) != (h, w) else img
    r = cv2.copyMakeBorder(r, H - fh, 0, 0, W - fw, cv2.BORDER_REPLICATE)
    r = (cv2.cvtColor(r, cv2.COLOR_BGR2RGB).astype(np.float32) - mean) / std
    return r.transpose(2, 0, 1)[None], s
items = [l.split() for l in open(list_txt) if l.strip()]
tot = b1 = b3 = cnt = 0
for l, r, g in items:
    L = cv2.imread(os.path.join(root, l))[:CH, :CW]; R = cv2.imread(os.path.join(root, r))[:CH, :CW]
    gt = read_pfm(os.path.join(root, g))[:CH, :CW]
    xl, s = prep(L); xr, _ = prep(R)
    d = sess.run(None, {'left_img': xl, 'right_img': xr})[0][0, 0] / s
    ch, cw = int(CH * s), int(CW * s)
    d = d[H - ch:, :cw]
    if d.shape != gt.shape: d = cv2.resize(d, (CW, CH))
    m = (gt > 0) & (gt < 192); e = np.abs(d - gt)[m]
    tot += e.sum(); b1 += (e > 1).sum(); b3 += (e > 3).sum(); cnt += m.sum()
print(f'ORT FP32 crop {CW}x{CH} (model {H}x{W}) on {len(items)} frames: EPE {tot/cnt:.5f}, D1 {100*b1/cnt:.3f}%, D3 {100*b3/cnt:.3f}%')
