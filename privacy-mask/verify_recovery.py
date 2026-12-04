"""
不可逆性验证：检查脱敏区域是否仍可被还原/辨认。
阶段 1 先做结构性检查（熵、边缘能量、块均匀度），OCR 作为可选增强。

用法：
  python verify_recovery.py --original data/images/a.jpg \
      --redacted result/images/a_mosaic.jpg --report report.json
"""
import argparse
import json
import cv2
import numpy as np


def regional_metrics(img, box=None):
    if box is not None:
        x1, y1, x2, y2 = [int(v) for v in box]
        img = img[y1:y2, x1:x2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    entropy = float(np.mean([
        _shannon(gray[i:i + 16, j:j + 16])
        for i in range(0, gray.shape[0], 16)
        for j in range(0, gray.shape[1], 16)
        if gray[i:i + 16, j:j + 16].size > 0
    ]))
    edges = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    return {'entropy': entropy, 'edge_energy': edges}


def _shannon(block):
    hist = cv2.calcHist([block], [0], None, [256], [0, 256]).ravel()
    p = hist / (hist.sum() + 1e-9)
    p = p[p > 0]
    return float(-np.sum(p * np.log2(p)))


def block_uniformity(img, block=12):
    """像素化后同块内像素应高度一致；值越接近 1 越不可逆。"""
    h, w = img.shape[:2]
    scores = []
    for i in range(0, h - block, block):
        for j in range(0, w - block, block):
            cell = img[i:i + block, j:j + block].astype(np.float32)
            scores.append(float(cell.std()))
    return float(np.mean(scores)) if scores else 0.0


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--original', required=True)
    p.add_argument('--redacted', required=True)
    p.add_argument('--box', nargs=4, type=int, default=None,
                   help='x1 y1 x2 y2 脱敏区域；不给则整图')
    p.add_argument('--report', default='verify_report.json')
    a = p.parse_args()

    orig = cv2.imread(a.original)
    red = cv2.imread(a.redacted)
    if orig is None or red is None:
        raise SystemExit('cannot read images')

    report = {
        'original': regional_metrics(orig, a.box),
        'redacted': regional_metrics(red, a.box),
        'redacted_block_std': block_uniformity(
            red[a.box[1]:a.box[3], a.box[0]:a.box[2]] if a.box else red
        ),
    }
    om, rm = report['original'], report['redacted']
    report['entropy_drop'] = om['entropy'] - rm['entropy']
    report['edge_drop_ratio'] = (
        (om['edge_energy'] - rm['edge_energy']) / (om['edge_energy'] + 1e-9)
    )
    report['verdict'] = 'PASS' if (
        report['entropy_drop'] > 1.0 and report['edge_drop_ratio'] > 0.3
    ) else 'REVIEW'
    with open(a.report, 'w', encoding='utf-8') as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
