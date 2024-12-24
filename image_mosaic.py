import sys
import os
from tqdm import tqdm

from ultralytics import YOLO
import cv2

from config.config import Constant
from tools.mosaic_utils import add_mosaic_for_img, detect_img_size_update
from tools.file_utils import (img_support_extensions, is_path, check_path, check_input_save_path,
                              get_files_in_directory, get_default_save_path)


def detect_mosaic_images(first_detection_model, second_detection_model, img_files, img_cnt, img_save_dir, cfg):
    print('image path: %s, begin image detection ......' % cfg.source)

    # 打印进度条
    process_bar = tqdm(initial=0, total=len(img_files), ncols=80)

    for i, img_file in enumerate(img_files):
        # print('[%s/%s] detection ...... ' % (i+1, img_cnt))

        img_path = os.path.join(cfg.source, img_file)
        # img_save_path = get_default_save_path(img_path, img_save_dir, Constant.IMAGE_DEFAULT_ADD_CONSTANT)
        img_save_path = os.path.join(img_save_dir, img_file)
        detect_mosaic_single_img(img_path, first_detection_model, second_detection_model, img_save_path, cfg)

        # 更新进度条
        process_bar.update()

    # 关闭进度条
    process_bar.close()


def detect_mosaic_single_img(img_path, first_detection_model, second_detection_model, img_save_path, cfg):
    # 1. 读取图片
    img = cv2.imread(img_path)
    img_size = detect_img_size_update(img.shape[:2])

    # 2.车牌检测
    first_detection_results = first_detection_model.predict(img, imgsz=img_size, conf=cfg.plate_conf, iou=cfg.plate_iou,
                                                            device=cfg.device, verbose=False)
    # 3.人脸检测
    second_detection_results = second_detection_model.predict(img, imgsz=img_size, conf=cfg.face_conf, iou=cfg.face_iou,
                                                              device=cfg.device, verbose=False)
    # 4.进行马赛克
    new_img = img.copy()
    first_pred_boxes = first_detection_results[0].boxes
    second_pred_boxes = second_detection_results[0].boxes

    new_img = add_mosaic_for_img(new_img, first_pred_boxes, cfg.mosaic_type)
    new_img = add_mosaic_for_img(new_img, second_pred_boxes, cfg.mosaic_type)

    # 5.保存处理后的图片
    cv2.imwrite(img_save_path, new_img)


def image_mosaic_service(cfg):
    # 1. 创建检测模型
    plate_model = YOLO(cfg.plate_weights)
    face_model = YOLO(cfg.face_weights)

    # 2. 准备检测
    detect_flg = True
    while detect_flg:
        # (1) 接收控制台输入处理图片路径: 单张图片或者批量路径
        user_input_source = (
            input('\n请输入 【待处理图片的路径】(windows系统以\\分割, linux系统以/分割, 若输入为图片目录, 则默认批量处理目录下的所有图片)>')).strip()

        while not is_path(user_input_source):
            print("输入的不是有效路径！")
            user_input_source = (input(r'请重新输入>')).strip()

        cfg.source = user_input_source

        # 判断处理的为单张图片 / 批量
        file_or_path = check_path(user_input_source)

        # (2) 处理单张图片
        if file_or_path == Constant.FILE:
            # 接收控制台输入处理后图片的保存路径: 若为目录, 则后缀名默认为原图片_mosaic(后缀与原始图片一致)
            user_input_save_path = (
                input('\n请输入 【保存路径】(windows系统以\\分割, linux系统以/分割, 保存图片格式支持 %s, 默认保存名称与原图片相同)>' %
                      img_support_extensions)).strip()

            # 判断输入的保存路径是否正确
            save_path_flg = check_input_save_path(user_input_save_path, img_support_extensions)

            while not save_path_flg:
                print("输入错误, 目录不存在或文件后缀错误, 目前只支持以下图片格式: %s!" % img_support_extensions)
                user_input_save_path = input(r'请重新输入>').strip()
                save_path_flg = check_input_save_path(user_input_save_path, img_support_extensions)

            # 若输入为目录, 则图片保存名称与原图片相同
            if check_path(user_input_save_path) == Constant.DIR:
                user_input_save_path = get_default_save_path(cfg.source, user_input_save_path, '')
            cfg.save_path = user_input_save_path

            # 处理图片: 检测+打马赛克
            detect_mosaic_single_img(cfg.source, plate_model, face_model, cfg.save_path, cfg)

            print('图片处理完成, 已保存至目录: %s' % cfg.save_path)

        # (3) 批量处理目录下的所有图片
        elif file_or_path == Constant.DIR:
            # 校验目录下是否存在图片文件
            img_files = get_files_in_directory(cfg.source, img_support_extensions)

            if len(img_files) > 0:
                # 接收控制台输入处理后图片的保存路径: 批量处理此处只可以输入目录
                user_input_save_path = (input('\n请输入 【保存目录】 (windows系统以\\分割, linux系统以/分割)>')).strip()
                check_save_path = check_path(user_input_save_path)
                while check_save_path != Constant.DIR:
                    print("错误, 文件目录输入错误或者文件目录不存在！")
                    user_input_save_path = input(r'请重新输入>').strip()
                    check_save_path = check_path(user_input_save_path)
                cfg.save_path = user_input_save_path

                # 批量处理图片: 检测+打马赛克
                files_cnt = len(img_files)
                detect_mosaic_images(plate_model, face_model, img_files, files_cnt, cfg.save_path, cfg)
                print('图片处理完成, 已保存至目录: %s' % cfg.save_path)

            else:
                print('%s 目录下不存在图片文件, 请确认路径是否正确！' % cfg.source)

        # (4) 是否继续检测
        continue_detect_flg = input('\n是否继续检测图片 (y/n)>').strip()

        while continue_detect_flg not in [Constant.Y, Constant.Y_LOWER, Constant.N, Constant.N_LOWER]:
            continue_detect_flg = input('输入错误, 是否继续检测图片(y/n)>').strip()

        detect_flg = True if continue_detect_flg in [Constant.Y, Constant.Y_LOWER] else False

    input("\n检测完成! 按任意键退出...")

    # 关闭程序
    sys.exit()
