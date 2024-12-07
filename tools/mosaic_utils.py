import numpy as np
import cv2
import torch
from config.config import Constant


def do_normal_mosaic_for_img(img, x1, y1, x2, y2):
    img[y1:y2, x1:x2, 0] = np.random.normal(size=(y2 - y1, x2 - x1))
    img[y1:y2, x1:x2, 1] = np.random.normal(size=(y2 - y1, x2 - x1))
    img[y1:y2, x1:x2, 2] = np.random.normal(size=(y2 - y1, x2 - x1))

    return img


def do_mosaic_for_img(img, x, y, w, h, neighbor=9):
    """
    :param rgb_img
    :param int x :  马赛克左顶点
    :param int y:  马赛克左顶点
    :param int w:  马赛克宽
    :param int h:  马赛克高
    :param int neighbor:  马赛克每一块的宽
    """
    for i in range(0, h, neighbor):
        for j in range(0, w, neighbor):
            rect = [j + x, i + y]
            color = img[i + y][j + x].tolist()  # 关键点1 tolist
            left_up = (rect[0], rect[1])
            x2 = rect[0] + neighbor - 1  # 关键点2 减去一个像素
            y2 = rect[1] + neighbor - 1
            if x2 > x + w:
                x2 = x + w
            if y2 > y + h:
                y2 = y + h
            right_down = (x2, y2)
            cv2.rectangle(img, left_up, right_down, color, -1)  # 替换为为一个颜值值

    return img


def add_mosaic_for_img(frame, bboxes, mosaic_type):
    for d in reversed(bboxes):
        box = d.xyxy.squeeze()

        # img_x1, img_y1, img_x2, img_y2 = torch.tensor(box).int().tolist()
        img_x1, img_y1, img_x2, img_y2 = box.clone().detach().int().tolist()

        if mosaic_type == 'mosaic':
            img_w, img_h = img_x2 - img_x1, img_y2 - img_y1
            frame = do_mosaic_for_img(frame, img_x1, img_y1, img_w, img_h)

        elif mosaic_type == 'normal_mosaic':
            frame = do_normal_mosaic_for_img(frame, img_x1, img_y1, img_x2, img_y2)

    return frame


# must be multiple of max stride 32, if not then update
def detect_img_size_update(img_size):
    img_w, img_h = img_size
    if img_w % Constant.DETECT_MAX_STRIDE != 0:
        img_w = (img_w // Constant.DETECT_MAX_STRIDE + 1) * Constant.DETECT_MAX_STRIDE

    if img_h % Constant.DETECT_MAX_STRIDE != 0:
        img_h = (img_w // Constant.DETECT_MAX_STRIDE + 1) * Constant.DETECT_MAX_STRIDE
    img_size = [img_w, img_h]
    return img_size
