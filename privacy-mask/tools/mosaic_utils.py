"""
自适应马赛克工具 —— 基于 mapmosaic/tools/mosaic_utils.py 重写
修复的 7 个缺陷：
  1. detect_img_size_update 用 img_w 推导 img_h 的笔误
  2. do_normal_mosaic_for_img 用 np.random.normal 导致 uint8 溢出 + 视频闪烁
  3. boxes 坐标未 clamp，越界会切片异常 / 写越界
  4. 无 mask 膨胀，框边缘残留原图轮廓（隐私泄露）
  5. neighbor=9 固定，未按目标尺寸自适应
  6. 无 seg mask 支持（单模型 YOLO26m-seg 需要 mask 级打码）
  7. reversed(Results.boxes) 对 ultralytics 对象不稳定
"""
import cv2
import numpy as np
from config.config import Constant


def detect_img_size_update(img_size):
    """修复缺陷 1：原实现 img_h = (img_w // 32 + 1) * 32（笔误）。"""
    img_w, img_h = img_size
    stride = Constant.DETECT_MAX_STRIDE
    if img_w % stride != 0:
        img_w = (img_w // stride + 1) * stride
    if img_h % stride != 0:
        img_h = (img_h // stride + 1) * stride
    return [img_w, img_h]


def clamp_box(box, width, height):
    """修复缺陷 3：坐标 clamp 到图像内；无效框返回 None。"""
    x1, y1, x2, y2 = [int(v) for v in box]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(width, x2), min(height, y2)
    if x2 <= x1 or y2 <= y1:
        return None
    return (x1, y1, x2, y2)


def adaptive_block_size(box, ratio=None, minimum=None):
    """修复缺陷 5：块大小随目标短边自适应。"""
    ratio = ratio or Constant.MOSAIC_BLOCK_RATIO
    minimum = minimum or Constant.MOSAIC_BLOCK_MIN
    x1, y1, x2, y2 = box
    short_side = min(x2 - x1, y2 - y1)
    return max(minimum, int(short_side / ratio))


def pixelate_region(frame, box, ratio=None, minimum=None):
    """修复缺陷 2/3/5：确定性像素化，可复现、无随机、不闪烁。"""
    height, width = frame.shape[:2]
    clamped = clamp_box(box, width, height)
    if clamped is None:
        return frame
    x1, y1, x2, y2 = clamped
    crop = frame[y1:y2, x1:x2].copy()
    block = adaptive_block_size(clamped, ratio, minimum)
    small_w = max(1, crop.shape[1] // block)
    small_h = max(1, crop.shape[0] // block)
    small = cv2.resize(crop, (small_w, small_h), interpolation=cv2.INTER_LINEAR)
    frame[y1:y2, x1:x2] = cv2.resize(
        small, (crop.shape[1], crop.shape[0]), interpolation=cv2.INTER_NEAREST
    )
    return frame


def gaussian_region(frame, box, sigma=None):
    """真高斯模糊（替代原 np.random.normal 噪声）。"""
    height, width = frame.shape[:2]
    clamped = clamp_box(box, width, height)
    if clamped is None:
        return frame
    x1, y1, x2, y2 = clamped
    sigma = sigma or Constant.GAUSSIAN_SIGMA
    crop = frame[y1:y2, x1:x2].copy()
    frame[y1:y2, x1:x2] = cv2.GaussianBlur(crop, (0, 0), sigmaX=sigma)
    return frame


def dilate_box_mask(frame, box, px=None):
    """修复缺陷 4：按框生成膨胀 mask，消除边缘残留。"""
    height, width = frame.shape[:2]
    clamped = clamp_box(box, width, height)
    if clamped is None:
        return None
    x1, y1, x2, y2 = clamped
    px = Constant.MOSAIC_DILATE_PX if px is None else px
    short_side = min(x2 - x1, y2 - y1)
    if short_side < Constant.SMALL_TARGET_PX:
        px = Constant.SMALL_TARGET_DILATE_PX
    mask = np.zeros((height, width), dtype=np.uint8)
    cv2.rectangle(mask, (x1, y1), (x2, y2), 255, -1)
    if px > 0:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * px + 1, 2 * px + 1))
        mask = cv2.dilate(mask, kernel)
    return mask


def mask_from_seg_result(result, frame_shape, dilate_px=None):
    """修复缺陷 6：从 YOLO seg result 合成整帧二值 mask（多目标合并）。

    results[0].masks.data shape = (N, H, W)，需 resize 到原帧尺寸。
    """
    height, width = frame_shape[:2]
    out = np.zeros((height, width), dtype=np.uint8)
    masks = getattr(result, 'masks', None)
    if masks is None or len(masks) == 0:
        return out
    boxes = getattr(result, 'boxes', None)
    confs = boxes.conf.cpu().numpy() if boxes is not None else None
    data = masks.data  # torch.Tensor (N, mh, mw)
    for i, m in enumerate(data):
        if confs is not None and i < len(confs) and float(confs[i]) < Constant.DEFAULT_CONF:
            continue
        mm = (m.cpu().numpy() * 255).astype(np.uint8)
        mm = cv2.resize(mm, (width, height), interpolation=cv2.INTER_NEAREST)
        out = np.maximum(out, mm)
    px = Constant.MOSAIC_DILATE_PX if dilate_px is None else dilate_px
    if px > 0:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * px + 1, 2 * px + 1))
        out = cv2.dilate(out, kernel)
    return out


def pixelate_with_mask(frame, mask, ratio=None, minimum=None):
    """用任意二值 mask（含 seg mask）做自适应像素化。
    mask: uint8 0/255，与 frame 同尺寸。"""
    ys, xs = np.where(mask > 0)
    if len(xs) == 0:
        return frame
    x1, x2 = int(xs.min()), int(xs.max()) + 1
    y1, y2 = int(ys.min()), int(ys.max()) + 1
    block = adaptive_block_size((x1, y1, x2, y2), ratio, minimum)
    small_w = max(1, (x2 - x1) // block)
    small_h = max(1, (y2 - y1) // block)
    # 整帧降采样再放大，保证像素块对齐一致、可复现
    small = cv2.resize(frame, (small_w, small_h), interpolation=cv2.INTER_LINEAR)
    coarse = cv2.resize(small, (frame.shape[1], frame.shape[0]),
                        interpolation=cv2.INTER_NEAREST)
    # 羽化边缘，避免硬边轮廓
    soft = cv2.GaussianBlur(mask, (0, 0), 2).astype(np.float32) / 255.0
    soft = soft[:, :, None]
    return (frame * (1 - soft) + coarse * soft).astype(np.uint8)


def add_mosaic_for_img(frame, bboxes, mosaic_type=None, cfg=None):
    """框级入口，保持与原仓库一致的调用签名 (frame, bboxes, mosaic_type)。
    修复缺陷 7：用索引遍历而非 reversed(Boxes)。"""
    mosaic_type = mosaic_type or Constant.NORMAL_MOSAIC
    for i in range(len(bboxes)):
        d = bboxes[i]
        box = d.xyxy.squeeze() if hasattr(d, 'xyxy') else d
        vals = box.clone().detach().int().tolist() if hasattr(box, 'detach') else [int(v) for v in box]
        mask = dilate_box_mask(frame, vals)
        if mask is None:
            continue
        if mosaic_type == Constant.MOSAIC:
            block = adaptive_block_size(clamp_box(vals, frame.shape[1], frame.shape[0]))
            h, w = frame.shape[:2]
            small = cv2.resize(frame, (max(1, w // block), max(1, h // block)),
                               interpolation=cv2.INTER_LINEAR)
            coarse = cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)
        else:
            coarse = cv2.GaussianBlur(frame, (0, 0), sigmaX=Constant.GAUSSIAN_SIGMA)
        soft = cv2.GaussianBlur(mask, (0, 0), 2).astype(np.float32) / 255.0
        soft = soft[:, :, None]
        frame = (frame * (1 - soft) + coarse * soft).astype(np.uint8)
    return frame


def redact_frame(frame, result, cfg=None):
    """单模型 seg 主入口：优先 mask，无 mask 回退框级高斯。
    返回 (红敏后的帧, 使用的模式)。"""
    mode = Constant.SEG_MASK
    mask = mask_from_seg_result(result, frame.shape)
    if mask.any():
        return pixelate_with_mask(frame, mask), mode
    boxes = getattr(result, 'boxes', None)
    if boxes is None or len(boxes) == 0:
        return frame, 'none'
    return add_mosaic_for_img(frame, boxes, Constant.MOSAIC, cfg), Constant.MOSAIC
