import argparse
import sys

import torch.cuda
from ultralytics import YOLO
import cv2
import os

from config.config import Constant
from tools.mosaic_utils import add_mosaic_for_img
from tools.file_utils import support_extensions, is_path, check_path, check_input_save_path, get_video_files_in_directory
from VideoFrames import VideoFrames



def video_detection(video_capture, frames_factory, video_writer, first_detection_model, second_detection_model,
                    img_size, video_path, video_num, video_cnt, cfg):
    print('[%s/%s] ** %s ** begin video detection ......' % (video_num, video_cnt, video_path))
    print('batch_size : ', cfg.batch)
    print('batch_cnt : ', frames_factory.last_batch + 1)
    currentframe = 0
    batch_frames = []

    while True:
        # reading from frame
        ret, frame = video_capture.read()

        if ret:
            batch_frames.append(frame)

            if len(batch_frames) == opt.batch:
                frames_factory.add_frames(batch_frames)

                # must be multiple of max stride 32, if not then update
                frame_size = img_size
                if img_size % Constant.FRAME_MAX_STRIDE != 0:
                    frame_size = (img_size // Constant.FRAME_MAX_STRIDE + 1) * Constant.FRAME_MAX_STRIDE

                detect_mosaic_batch_frames(frames_factory, video_writer, first_detection_model, second_detection_model,
                                       frame_size, cfg)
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

    print('detection finished!')


def detect_mosaic_batch_frames(frames_factory, video_writer, first_detection_model, second_detection_model, frame_size, cfg):
    # 未处理的多个batch
    while frames_factory.batch_number <= frames_factory.last_batch and len(frames_factory.frames) > frames_factory.batch_number:
        print('detecting [%d/%d] batch frames' % (frames_factory.batch_number + 1, frames_factory.last_batch + 1))
        batch = frames_factory.batch_number
        current_frames = frames_factory.frames[batch]

        for i in range(len(current_frames)):
            frame = current_frames[i]
            # 车牌检测
            first_detection_results = first_detection_model.predict(frame, imgsz=frame_size, conf=cfg.conf, iou=cfg.iou,
                                                                    device=cfg.device, verbose=False)
            # 人脸检测
            second_detection_results = second_detection_model.predict(frame, imgsz=frame_size, conf=cfg.conf, iou=cfg.iou,
                                                                      device=cfg.device, verbose=False)

            # 进行马赛克
            new_frame = frame.copy()
            first_pred_boxes = first_detection_results[0].boxes
            second_pred_boxes = second_detection_results[0].boxes

            new_frame = add_mosaic_for_img(new_frame, first_pred_boxes, opt.mosaic_type)
            new_frame = add_mosaic_for_img(new_frame, second_pred_boxes, opt.mosaic_type)

            # 写入提取的图像
            video_writer.write(new_frame)

        frames_factory.get_next_batch()


def video_detect_and_mosaic(original_frames_factory, video_path, video_num, video_count, save_path, opt):
    # 1. 创建视频处理器
    try:
        cam = cv2.VideoCapture(video_path)
    except:
        print('%s 视频解析失败, 地址与后缀有误或不支持此视频格式！' % video_path)
        return

    fps = cam.get(cv2.CAP_PROP_FPS)
    size = (int(cam.get(cv2.CAP_PROP_FRAME_WIDTH)),
            int(cam.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    totalFrames = int(cam.get(7))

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
    original_frames_factory.set_last_batch(totalFrames, opt.batch)

    # 4. 视频检测
    video_detection(cam, original_frames_factory, new_video, plate_model, face_model, size[0], video_path, video_num, video_count, opt)
    cam.release()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--face_weights', default='weights/yolov8n-face.pt', help='face weights path')
    parser.add_argument('--plate_weights', default='weights/best.pt', help='plate weights path')
    parser.add_argument('--source', default='data/videos/Video008.mp4')
    parser.add_argument('--save_path', default='result/videos/Video008.avi')
    parser.add_argument('--batch', type=int, default=64, help='frame batch')
    parser.add_argument('--mosaic_type', default=Constant.NORMAL_MOSAIC, help='mosaic; normal_mosaic')
    parser.add_argument('--conf', type=float, default=0.5, help='Object confidence threshold for detection')
    parser.add_argument('--iou', type=float, default=0.7, help='Intersection over union (IoU) threshold for NMS')
    parser.add_argument('--device', default='0', help='CUDA device, i.e. 0 or 0,1,2,3 or cpu')

    # 1.获取基本参数
    opt = parser.parse_args()

    # (1) 执行exe程序时，设置模型默认参数
    base_dir = os.path.dirname(os.path.realpath(sys.argv[0]))
    opt.face_weights = os.path.join(base_dir, 'weights/yolov8n-face.pt')
    opt.plate_weights = os.path.join(base_dir, 'weights/best.pt')

    # (2) 动态选择GPU和CPU
    if torch.cuda.is_available():
        num_gpus = torch.cuda.device_count()
        opt.device = torch.cuda.current_device()
        print('检测到gpu, gpu个数: %d, 使用 [gpu:%s] 进行检测......' % (num_gpus, opt.device))
    else:
        opt.device = Constant.DEVICE_CPU
        print('未检测到gpu, 使用 [%s] 进行检测......' % opt.device)

    # (3) 修改马赛克模式
    change_mosaic = input('默认为[高斯马赛克], 是否修改为[常规马赛克] (y/n):')
    while change_mosaic not in [Constant.Y, Constant.Y_LOWER, Constant.N, Constant.N_LOWER]:
        change_mosaic = input('输入错误, 是否修改为[常规马赛克](y/n):')

    if change_mosaic in [Constant.Y, Constant.Y_LOWER]:
        opt.mosaic_type = Constant.MOSAIC

    # 2. 创建检测模型
    face_model = YOLO(opt.face_weights)
    plate_model = YOLO(opt.plate_weights)

    # 3. 获取生成frame的工厂
    original_frames_factory = VideoFrames()

    # 4. 准备检测
    detect_flg = True
    while detect_flg:
        # (1) 接收控制台输入处理视频路径: 单独视频或者批量路径
        user_input_source = (
            input(r'请输入 [待处理视频的路径] (以\分割, 若输入为视频目录, 则默认批量处理目录下的所有视频):'))

        while not is_path(user_input_source):
            print("输入的不是有效路径！")
            user_input_source = (input(r'请重新输入:'))

        opt.source = user_input_source

        # 判断处理的为单个视频 / 批量
        file_or_path = check_path(user_input_source)

        # 处理单个视频
        if file_or_path == Constant.FILE:
            # (2) 接收控制台输入处理后视频的保存路径: 若为目录, 则后缀名默认为原视频_mosaic.avi
            user_input_save_path = (
                input(r'请输入 [保存路径] (以\分割, 保存视频格式支持 %s, 默认保存名称为 原视频%s):' %
                      (support_extensions, Constant.FILE_SUFFIX)))

            # 判断输入的保存路径是否正确
            save_path_flg = check_input_save_path(user_input_save_path)

            while not save_path_flg:
                print("输入错误, 目录不存在或文件后缀错误, 目前只支持以下视频格式: %s!" % support_extensions)
                user_input_save_path = input(r'请重新输入 :')
                save_path_flg = check_input_save_path(user_input_save_path)

            # 若输入为目录, 则视频保存名称为 原视频_mosaic.avi
            if check_path(user_input_save_path) == Constant.DIR:
                _, original_file = os.path.split(opt.source)
                file_name, file_suffix = original_file.split(".")
                save_file = file_name + Constant.FILE_SUFFIX
                user_input_save_path = os.path.join(user_input_save_path, save_file)
            opt.save_path = user_input_save_path

            # (3) 处理视频：检测+打马赛克
            video_detect_and_mosaic(original_frames_factory, opt.source, 1, 1, opt.save_path, opt)

            print('视频处理完成, 已保存至目录: %s' % opt.save_path)

        # 批量处理目录下的所有视频
        elif file_or_path == Constant.DIR:
            # (2) 接收控制台输入处理后视频的保存路径: 批量处理此处只可以输入目录
            user_input_save_path = (input(r'请输入 [保存目录] (以\分割):'))
            check_save_path = check_path(user_input_save_path)
            while check_save_path != Constant.DIR:
                print("错误, 文件目录输入错误或者文件目录不存在！")
                user_input_save_path = input(r'请重新输入:')
                check_save_path = check_path(user_input_save_path)
            opt.save_path = user_input_save_path

            # (3) 批量处理视频: 检测+打马赛克
            video_files = get_video_files_in_directory(opt.source)

            if len(video_files) > 0:
                files_cnt = len(video_files)
                for i, video_file in enumerate(video_files):
                    video_path = os.path.join(opt.source, video_file)
                    video_file_name, video_file_suffix = video_file.split('.')
                    save_path = os.path.join(opt.save_path, video_file_name + Constant.FILE_SUFFIX)
                    video_detect_and_mosaic(original_frames_factory, video_path, i+1, files_cnt, save_path, opt)
                print('视频处理完成, 已保存至目录: %s' % opt.save_path)

            else:
                print('%s 目录下不存在视频文件, 请确认路径是否正确！' % opt.source)

        # 是否继续检测
        continue_detect_flg = input('是否继续检测视频 (y/n):')

        while continue_detect_flg not in [Constant.Y, Constant.Y_LOWER, Constant.N, Constant.N_LOWER]:
            continue_detect_flg = input('输入错误, 是否继续检测视频(y/n):')

        detect_flg = True if continue_detect_flg in [Constant.Y, Constant.Y_LOWER] else False

    input("检测完成! 按任意键退出...")

    # 关闭程序
    sys.exit()
