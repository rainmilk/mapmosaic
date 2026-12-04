"""
非交互批处理入口 —— 单模型 YOLO26m-seg + 自适应像素化
替代原仓库 map_mosaic.py 的 input() 阻塞式交互，适合 GPU 服务器无人值守。

用法：
  python infer_batch.py --source data/videos --save_dir result/videos \
      --weights weights/yolo26m-seg-plate-face.pt --device 0
  python infer_batch.py --source data/images/x.jpg --save_dir result/images  # 单图
"""
import argparse
import os
import sys
import cv2
from ultralytics import YOLO

from config.config import Constant
from tools.mosaic_utils import redact_frame, mask_from_seg_result, adaptive_block_size, pixelate_with_mask
from tools.db import DataCenter

VIDEO_EXTS = (Constant.AVI, Constant.MP4, Constant.FLV)
IMAGE_EXTS = (Constant.JPG, Constant.JPEG, Constant.JPE, Constant.PNG,
              Constant.TIF, Constant.TIFF, Constant.BMP)


def parse_args():
    p = argparse.ArgumentParser('mapmosaic YOLO26 single-model inference')
    p.add_argument('--weights', default=Constant.DEFAULT_WEIGHTS)
    p.add_argument('--source', required=True, help='图片/视频文件，或目录（批量）')
    p.add_argument('--save_dir', required=True)
    p.add_argument('--device', default='0', help='0 / 0,1 / cpu')
    p.add_argument('--imgsz', type=int, default=Constant.DEFAULT_IMGSZ)
    p.add_argument('--conf', type=float, default=Constant.DEFAULT_CONF)
    p.add_argument('--iou', type=float, default=Constant.DEFAULT_IOU)
    p.add_argument('--mode', default=Constant.SEG_MASK,
                   choices=[Constant.SEG_MASK, Constant.MOSAIC, Constant.NORMAL_MOSAIC])
    p.add_argument('--db', default='data/records/inference.db')
    p.add_argument('--model_ver', default='yolo26m-seg-plate-face-v1')
    p.add_argument('--smoke', action='store_true',
                   help='用官方 COCO 权重跑通流程（不打真实标签，仅验证管线）')
    return p.parse_args()


def collect_files(source):
    if os.path.isfile(source):
        return [source]
    files = []
    for name in sorted(os.listdir(source)):
        if name.lower().endswith(VIDEO_EXTS + IMAGE_EXTS):
            files.append(os.path.join(source, name))
    return files


def extract_detections(result):
    """从 result 提取 (cls_name, box, conf, mask_area)，写入数据中心。"""
    out = []
    boxes = getattr(result, 'boxes', None)
    if boxes is None:
        return out
    names = result.names if hasattr(result, 'names') else {}
    for i in range(len(boxes)):
        xyxy = boxes.xyxy[i].cpu().tolist()
        conf = float(boxes.conf[i].cpu())
        cls_id = int(boxes.cls[i].cpu())
        cls_name = names.get(cls_id, str(cls_id))
        out.append((cls_name, xyxy, conf, 0))
    return out


def process_image(path, save_path, model, cfg, center, video_id):
    frame = cv2.imread(path)
    if frame is None:
        print('[skip] cannot read image:', path)
        return
    results = model.predict(frame, imgsz=cfg.imgsz, conf=cfg.conf, iou=cfg.iou,
                            device=cfg.device, verbose=False)
    result = results[0]
    redacted, mode = redact_frame(frame, result, cfg)
    mask = mask_from_seg_result(result, frame.shape)
    area = int((mask > 0).sum())
    cv2.imwrite(save_path, redacted)
    fid = center.add_frame(video_id, 0, 0, path, save_path,
                           cfg.model_ver, mode)
    for cls, box, conf, _ in extract_detections(result):
        center.add_detection(fid, cls, box, conf, area)
    print('[image] %s -> %s (mode=%s, mask_area=%d)' % (path, save_path, mode, area))


def process_video(path, save_path, model, cfg, center, video_id):
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        print('[skip] cannot open video:', path)
        return
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fourcc = cv2.VideoWriter_fourcc(*Constant.FOURCC_MP4V)
    writer = cv2.VideoWriter(save_path, fourcc, fps, (width, height))

    frame_no = 0
    batch = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        batch.append((frame, frame_no))
        if len(batch) >= Constant.DEFAULT_BATCH:
            flush_batch(batch, writer, model, cfg, center, video_id, path, fps)
            batch = []
        frame_no += 1
    if batch:
        flush_batch(batch, writer, model, cfg, center, video_id, path, fps)
    cap.release()
    writer.release()
    print('[video] %s -> %s (frames=%d)' % (path, save_path, frame_no))


def flush_batch(batch, writer, model, cfg, center, video_id, source_path, fps):
    frames = [b[0] for b in batch]
    results = model.predict(frames, imgsz=cfg.imgsz, conf=cfg.conf, iou=cfg.iou,
                            device=cfg.device, verbose=False)
    for (frame, frame_no), result in zip(batch, results):
        redacted, mode = redact_frame(frame, result, cfg)
        writer.write(redacted)
        mask = mask_from_seg_result(result, frame.shape)
        area = int((mask > 0).sum())
        fid = center.add_frame(video_id, frame_no, int(frame_no / fps * 1000),
                               source_path, '', cfg.model_ver, mode)
        for cls, box, conf, _ in extract_detections(result):
            center.add_detection(fid, cls, box, conf, area)


def main():
    cfg = parse_args()
    weights = Constant.SMOKE_WEIGHTS if cfg.smoke else cfg.weights
    if not os.path.exists(weights):
        print('[error] weights not found: %s' % weights)
        print('  - smoke test: python infer_batch.py --smoke (会自动下载官方权重)')
        print('  - 真实推理: 先完成阶段 3 训练，产出 %s' % Constant.DEFAULT_WEIGHTS)
        sys.exit(2)
    os.makedirs(cfg.save_dir, exist_ok=True)
    model = YOLO(weights)
    center = DataCenter(cfg.db)
    center.register_model(cfg.model_ver, weights, active=True)

    files = collect_files(cfg.source)
    if not files:
        print('[error] no media files found in:', cfg.source)
        sys.exit(1)
    for index, path in enumerate(files):
        name = os.path.splitext(os.path.basename(path))[0]
        video_id = '%s_%03d' % (name, index)
        if path.lower().endswith(VIDEO_EXTS):
            save_path = os.path.join(cfg.save_dir, name + Constant.VIDEO_DEFAULT_ADD_CONSTANT + '.mp4')
            process_video(path, save_path, model, cfg, center, video_id)
        else:
            save_path = os.path.join(cfg.save_dir, name + Constant.IMAGE_DEFAULT_ADD_CONSTANT + '.jpg')
            process_image(path, save_path, model, cfg, center, video_id)
    print('[stats]', center.stats())
    center.close()


if __name__ == '__main__':
    main()
