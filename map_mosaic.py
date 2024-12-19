import argparse
import sys
import os

import torch.cuda

import video_mosaic
import image_mosaic
from config.config import Constant
from tools.file_utils import is_valid_number, get_print_len, is_positive_integer


if __name__ == '__main__':
    # 1.接收命令行设置参数
    parser = argparse.ArgumentParser()

    parser.add_argument('--face_weights', default='weights/yolov8n-face.pt', help='face weights path')
    parser.add_argument('--plate_weights', default='weights/best.pt', help='plate weights path')
    parser.add_argument('--source', default='data/videos/Video008.mp4')
    parser.add_argument('--save_path', default='result/videos/Video008.avi')
    parser.add_argument('--batch', type=int, default=64, help='frame batch for video')
    parser.add_argument('--mosaic_type', default=Constant.NORMAL_MOSAIC, help='mosaic; normal_mosaic')
    parser.add_argument('--plate_conf', type=float, default=0.4, help='Object confidence threshold for plate detection')
    parser.add_argument('--plate_iou', type=float, default=0.45,
                        help='Intersection over union (IoU) threshold for NMS (plate)')
    parser.add_argument('--face_conf', type=float, default=0.5, help='Object confidence threshold for face detection')
    parser.add_argument('--face_iou', type=float, default=0.7,
                        help='Intersection over union (IoU) threshold for NMS (face)')
    parser.add_argument('--print_note_cnt', type=int, default=100, help='print note count')
    parser.add_argument('--device', default='0', help='CUDA device, i.e. 0 or 0,1,2,3 or cpu')

    opt = parser.parse_args()

    # 2.接收控制台输入参数
    # (1) 模型参数默认设置
    base_dir = os.path.dirname(os.path.realpath(sys.argv[0]))
    opt.face_weights = os.path.join(base_dir, 'weights/yolov8n-face.pt')
    opt.plate_weights = os.path.join(base_dir, 'weights/best.pt')

    # (2) 控制台动态选择GPU和CPU
    print_str = '动态选择GPU/CPU'
    first_len, last_len = get_print_len(opt.print_note_cnt, print_str)
    print('*'*first_len, print_str, '*'*last_len)

    if torch.cuda.is_available():
        num_gpus = torch.cuda.device_count()
        opt.device = torch.cuda.current_device()
        print('\n检测到gpu, gpu个数: %d, 使用 gpu:%s 进行检测......' % (num_gpus, opt.device))
    else:
        opt.device = Constant.DEVICE_CPU
        print('\n未检测到gpu, 使用 [%s] 进行检测......' % opt.device)

    # (3) 控制台修改马赛克模式
    print_str = '马赛克模式'
    first_len, last_len = get_print_len(opt.print_note_cnt, print_str)
    print('\n', '*' * first_len, print_str, '*' * last_len)

    change_mosaic = input('\n默认为【高斯马赛克】, 是否修改为【常规马赛克】 (y/n)>').strip()
    while change_mosaic not in [Constant.Y, Constant.Y_LOWER, Constant.N, Constant.N_LOWER]:
        change_mosaic = input('输入错误, 是否修改为常规马赛克(y/n)>').strip()

    if change_mosaic in [Constant.Y, Constant.Y_LOWER]:
        opt.mosaic_type = Constant.MOSAIC
        print('\n设置成功, 马赛克模型已【修改为常规马赛克】!')

    # (4) 控制台修改模型 conf 和 iou
    print_str = '模型 conf 和 iou'
    first_len, last_len = get_print_len(opt.print_note_cnt, print_str)
    print('\n', '*' * first_len, print_str, '*' * last_len)

    print('【车牌检测模型】 conf: %.2f, iou: %.2f \n【人脸检测模型】 conf: %.2f, iou: %.2f' %
          (opt.plate_conf, opt.plate_iou, opt.face_conf, opt.face_iou))
    modify_iou_conf = input('\n是否需要修改模型的 conf 和 iou (y/n)>').strip()
    while modify_iou_conf not in [Constant.Y, Constant.Y_LOWER, Constant.N, Constant.N_LOWER]:
        modify_iou_conf = input('输入错误, 是否需要修改模型的 conf 和 iou (y/n)>').strip()

    if modify_iou_conf in [Constant.Y, Constant.Y_LOWER]:
        plate_conf_input = input('\n请输入【车牌检测】模型, 修改后的conf (0-1之间的2位小数)>').strip()
        while not is_valid_number(plate_conf_input):
            plate_conf_input = input('输入有误，请重新输入 (0-1之间的2位小数)>').strip()
        opt.plate_conf = float(plate_conf_input)

        plate_iou_input = input('\n请输入【车牌检测】模型, 修改后的iou (0-1之间的2位小数)>').strip()
        while not is_valid_number(plate_iou_input):
            plate_iou_input = input('输入有误，请重新输入 (0-1之间的2位小数)>').strip()
        opt.plate_iou = float(plate_iou_input)

        face_conf_input = input('\n请输入【人脸检测】模型, 修改后的conf (0-1之间的2位小数)>').strip()
        while not is_valid_number(face_conf_input):
            face_conf_input = input('输入有误，请重新输入 (0-1之间的2位小数)>').strip()
        opt.face_conf = float(face_conf_input)

        face_iou_input = input('\n请输入【人脸检测】模型, 修改后的iou (0-1之间的2位小数)>').strip()
        while not is_valid_number(face_iou_input):
            face_iou_input = input('输入有误，请重新输入 (0-1之间的2位小数)>').strip()
        opt.face_iou = float(face_iou_input)
        print('\n修改成功, 【修改后】的车牌检测模型 conf: %.2f, iou: %.2f ; 人脸检测模型 conf: %.2f, iou: %.2f.' %
              (opt.plate_conf, opt.plate_iou, opt.face_conf, opt.face_iou))

    # (5) 控制台选择图片/视频检测
    print_str = '选择检测内容'
    first_len, last_len = get_print_len(opt.print_note_cnt, print_str)
    print('\n', '*' * first_len, print_str, '*' * last_len)

    img_or_video_detect = input('\n请选择进行图片(i)/视频检测(v)>').strip()
    while img_or_video_detect not in [Constant.IMAGE_INPUT, Constant.IMAGE_INPUT_LOWER, Constant.VIDEO_INPUT, Constant.VIDEO_INPUT_LOWER]:
        img_or_video_detect = input('输入有误, 请重新输入(i/v)>').strip()
    if img_or_video_detect in [Constant.IMAGE_INPUT, Constant.IMAGE_INPUT_LOWER]:
        print_str = '图片检测模块'
        first_len, last_len = get_print_len(opt.print_note_cnt, print_str)
        print('\n', '*' * first_len, print_str, '*' * last_len)

        image_mosaic.image_mosaic_service(opt)

    elif img_or_video_detect in [Constant.VIDEO_INPUT, Constant.VIDEO_INPUT_LOWER]:
        print_str = '视频检测模块'
        first_len, last_len = get_print_len(opt.print_note_cnt, print_str)
        print('\n', '*' * first_len, print_str, '*' * last_len)

        # 控制台修改视频处理 batch_size
        change_batch_size = input('\n视频处理默认 【batch_size】 = 64, 是否修改 (y/n)>').strip()
        while change_batch_size not in [Constant.Y, Constant.Y_LOWER, Constant.N, Constant.N_LOWER]:
            change_batch_size = input('输入错误, 是否修改 batch_size (y/n)>').strip()

        if change_batch_size in [Constant.Y, Constant.Y_LOWER]:
            input_batch_size = input('\n请输入修改后的 batch_size = >').strip()
            while not is_positive_integer(input_batch_size):
                input_batch_size = input('输入错误, 请重新输入(正整数)>').strip()

            opt.batch = int(input_batch_size)
            print('\n设置成功, 修改后 batch_size = 【%d】!' % opt.batch)

        video_mosaic.video_mosaic_service(opt)
