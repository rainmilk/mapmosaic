import sys
import os
from tqdm import tqdm

from ultralytics import YOLO
import cv2

from config.config import Constant
from tools.mosaic_utils import add_mosaic_for_img, detect_img_size_update
from tools.file_utils import (video_support_extensions, check_path, check_input_save_path, check_source_correct,
                              get_files_in_directory, get_default_save_path, check_single_path)
from VideoFrames import VideoFrames


def video_detection(video_capture, frames_factory, video_writer, first_detection_model, second_detection_model,
                    img_size, video_path, video_num, video_cnt, cfg):
    print('[%s/%s] video path: %s, begin video detection ......' % (video_num, video_cnt, video_path))
    print('batch_size : ', cfg.batch)
    print('batch_cnt : ', frames_factory.last_batch + 1)
    currentframe = 0
    batch_frames = []

    # 打印进度条
    process_bar = tqdm(initial=frames_factory.batch_number, total=frames_factory.last_batch+1, ncols=80)

    while True:
        # reading from frame
        ret, frame = video_capture.read()

        if ret:
            batch_frames.append(frame)

            if len(batch_frames) == cfg.batch:
                frames_factory.add_frames(batch_frames)
                frame_size = detect_img_size_update(img_size)

                detect_mosaic_batch_frames(frames_factory, video_writer, first_detection_model, second_detection_model,
                                           frame_size, cfg, process_bar)

                batch_frames = []
            currentframe += 1
            # print(currentframe)

        else:
            if len(batch_frames) > 0:
                frames_factory.add_frames(batch_frames)
            break

        frames_factory.cleanup_done_frames()

        if len(frames_factory.frames) - 1 == frames_factory.last_batch:
            break
    process_bar.update(1)
    process_bar.close()
    print('detection finished!')


def detect_mosaic_batch_frames(frames_factory, video_writer, first_detection_model, second_detection_model, frame_size,
                               cfg, process_bar):

    # 未处理的多个batch
    while frames_factory.batch_number <= frames_factory.last_batch and len(frames_factory.frames) > frames_factory.batch_number:
        # print('detecting [%d/%d] batch frames' % (frames_factory.batch_number + 1, frames_factory.last_batch + 1))
        batch = frames_factory.batch_number
        current_frames = frames_factory.frames[batch]

        # 车牌检测
        first_detection_results = first_detection_model.predict(current_frames, imgsz=frame_size, conf=cfg.plate_conf,
                                                                iou=cfg.plate_iou,
                                                                device=cfg.device, verbose=False)
        # 人脸检测
        second_detection_results = second_detection_model.predict(current_frames, imgsz=frame_size, conf=cfg.face_conf,
                                                                  iou=cfg.face_iou,
                                                                  device=cfg.device, verbose=False)

        for i in range(len(current_frames)):
            frame = current_frames[i]
            # 进行马赛克
            new_frame = frame.copy()
            first_pred_boxes = first_detection_results[i].boxes
            second_pred_boxes = second_detection_results[i].boxes

            new_frame = add_mosaic_for_img(new_frame, first_pred_boxes, cfg.mosaic_type)
            new_frame = add_mosaic_for_img(new_frame, second_pred_boxes, cfg.mosaic_type)

            # 写入处理后的图像
            video_writer.write(new_frame)

        # 更新进度条
        process_bar.update(1)
        # frame工厂更新为next_batch
        frames_factory.get_next_batch()


def video_detect_and_mosaic(original_frames_factory, plate_model, face_model, video_path, video_num, video_count,
                            save_path, cfg):
    # 1. 创建视频处理器
    try:
        cam = cv2.VideoCapture(video_path)
    except:
        print('%s 视频解析失败, 地址与后缀有误或不支持此视频格式！' % video_path)
        return

    fps = cam.get(cv2.CAP_PROP_FPS)
    size = (int(cam.get(cv2.CAP_PROP_FRAME_WIDTH)),
            int(cam.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    total_frames = int(cam.get(7))

    # 2. 创建新视频: 根据后缀名选择对应的编码器
    file_name, file_suffix = os.path.split(save_path)[1].split(".")
    fourcc = Constant.FOURCC_MP42  # 默认为avi, XVID也可以
    file_suffix = file_suffix.lower()
    if file_suffix == Constant.MP4:
        fourcc = Constant.FOURCC_MP4V
    elif file_suffix == Constant.FLV:
        fourcc = Constant.FOURCC_FLV1
    new_video = cv2.VideoWriter(save_path, cv2.VideoWriter_fourcc(*fourcc), fps, size)

    # 3. frame的工厂恢复初始状态
    original_frames_factory.to_init()
    original_frames_factory.set_last_batch(total_frames, cfg.batch)

    # 4. 视频检测
    video_detection(cam, original_frames_factory, new_video, plate_model, face_model, size[:2], video_path, video_num,
                    video_count, cfg)
    cam.release()


def video_mosaic_service(cfg):
    # 1. 创建检测模型
    face_model = YOLO(cfg.face_weights)
    plate_model = YOLO(cfg.plate_weights)

    # 2. 获取生成frame的工厂
    original_frames_factory = VideoFrames()

    # 3. 准备检测
    detect_flg = True
    while detect_flg:
        # (1) 接收控制台输入处理视频路径: 单独视频或者批量路径
        user_input_source = (
            input('\n请输入 【待处理视频的路径】 (windows系统以\\分割, linux系统以/分割, 若输入为视频目录, 则默认批量处理目录下的所有视频)>')).strip()

        while not check_source_correct(user_input_source):
            print("输入的不是有效路径！")
            user_input_source = (input(r'请重新输入>')).strip()

        cfg.source = user_input_source

        # 判断处理的为单个视频 / 批量
        file_or_path = check_path(user_input_source)

        # (2) 处理单个视频
        if file_or_path == Constant.FILE and check_single_path(user_input_source, video_support_extensions):
            # 接收控制台输入处理后视频的保存路径: 若为目录, 则后缀名默认为原视频_mosaic.avi
            user_input_save_path = (
                input('\n请输入 【保存路径】 (windows系统以\\分割, linux系统以/分割, 保存视频格式支持 %s, 默认保存名称为 原视频%s)>'
                      % (video_support_extensions,
                         Constant.VIDEO_DEFAULT_ADD_CONSTANT + '.' + Constant.VIDEO_DEFAULT_SAVE_SUFFIX))).strip()

            # 判断输入的保存路径是否正确
            save_path_flg = check_input_save_path(user_input_save_path, video_support_extensions)

            while not save_path_flg:
                print("输入错误, 目录不存在或文件后缀错误, 目前只支持以下视频格式: %s!" % video_support_extensions)
                user_input_save_path = input(r'请重新输入>').strip()
                save_path_flg = check_input_save_path(user_input_save_path, video_support_extensions)

            # 若输入为目录, 则视频保存名称为 原视频_mosaic.avi
            if check_path(user_input_save_path) == Constant.DIR:
                user_input_save_path = get_default_save_path(cfg.source, user_input_save_path,
                                                             Constant.VIDEO_DEFAULT_ADD_CONSTANT,
                                                             Constant.VIDEO_DEFAULT_SAVE_SUFFIX)
            cfg.save_path = user_input_save_path

            # 处理视频: 检测+打马赛克
            video_detect_and_mosaic(original_frames_factory, plate_model, face_model,
                                    cfg.source, 1, 1, cfg.save_path, cfg)

            print('视频处理完成, 已保存至目录: %s' % cfg.save_path)

        # (3) 批量处理目录下的所有视频
        elif file_or_path == Constant.DIR:
            # 校验目录下是否存在视频文件
            video_files = get_files_in_directory(cfg.source, video_support_extensions)

            if len(video_files) > 0:
                # 接收控制台输入处理后视频的保存路径: 批量处理此处只可以输入目录
                user_input_save_path = (input('\n请输入 【保存目录】 (windows系统以\\分割, linux系统以/分割)>')).strip()
                check_save_path = check_path(user_input_save_path)
                while check_save_path != Constant.DIR:
                    print("错误, 文件目录输入错误或者文件目录不存在！")
                    user_input_save_path = input(r'请重新输入>').strip()
                    check_save_path = check_path(user_input_save_path)
                cfg.save_path = user_input_save_path

                # 批量处理视频: 检测+打马赛克
                files_cnt = len(video_files)
                for i, video_file in enumerate(video_files):
                    video_path = os.path.join(cfg.source, video_file)
                    # video_file_name, video_file_suffix = video_file.split('.')
                    # save_path = os.path.join(cfg.save_path, video_file_name + Constant.FILE_SUFFIX)
                    save_path = get_default_save_path(video_path, cfg.save_path, Constant.VIDEO_DEFAULT_ADD_CONSTANT,
                                                      Constant.VIDEO_DEFAULT_SAVE_SUFFIX)
                    video_detect_and_mosaic(original_frames_factory, plate_model, face_model, video_path,
                                            i + 1, files_cnt, save_path, cfg)

                print('视频处理完成, 已保存至目录: %s' % cfg.save_path)

            else:
                print('%s 目录下不存在视频文件, 请确认路径是否正确！' % cfg.source)

        # (4) 是否继续检测
        continue_detect_flg = input('\n是否继续检测视频 (y/n)>').strip()

        while continue_detect_flg not in [Constant.Y, Constant.Y_LOWER, Constant.N, Constant.N_LOWER]:
            continue_detect_flg = input('输入错误, 是否继续检测视频(y/n)>').strip()

        detect_flg = True if continue_detect_flg in [Constant.Y, Constant.Y_LOWER] else False

    input("\n检测完成! 按任意键退出...")

    # 关闭程序
    sys.exit()
