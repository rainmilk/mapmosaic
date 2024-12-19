from config.config import Constant
import os
import re


video_support_extensions = [Constant.AVI, Constant.MP4, Constant.FLV]
img_support_extensions = [Constant.JPG, Constant.JPEG, Constant.JPE, Constant.PNG,  Constant.TIF, Constant.TIFF,
                          Constant.BMP]


def is_path(user_input):
    return os.path.exists(user_input)


def check_path(filepath):
    result = Constant.ERROR
    if os.path.isdir(filepath):
        result = Constant.DIR
    elif os.path.isfile(filepath):
        result = Constant.FILE

    return result


def check_input_save_path(save_path, extensions):
    result = False
    if '.' in save_path:
        save_dir, save_file = os.path.split(save_path)
        if save_file.split(".")[-1].lower() in extensions and check_path(save_dir) == Constant.DIR:
            result = True

    elif check_path(save_path) == Constant.DIR:
        result = True

    return result


def check_single_path(file_path, extensions):
    result = False
    if '.' in file_path:
        save_dir, save_file = os.path.split(file_path)
        if save_file.split(".")[-1].lower() in extensions and check_path(save_dir) == Constant.DIR:
            result = True
    return result


def check_source_correct(source_path):
    source_correct = is_path(source_path)
    file_or_path = check_path(source_path)
    if file_or_path == Constant.FILE:
        path_in_support_suffix = check_single_path(source_path, video_support_extensions)
        if not path_in_support_suffix:
            source_correct = False
    return source_correct


def get_files_in_directory(directory, file_extensions):
    files_list = []
    for file in os.listdir(directory):
        if os.path.isfile(os.path.join(directory, file)):
            if any(file.endswith(ext) for ext in file_extensions):
                files_list.append(file)
    return files_list


def get_default_save_path(original_file_path, save_dir, add_content, default_suffix=''):
    _, original_file = os.path.split(original_file_path)
    file_name, file_suffix = original_file.split(".")
    if default_suffix == '':
        default_suffix = file_suffix

    save_file = file_name + add_content + '.' + default_suffix
    save_path = os.path.join(save_dir, save_file)
    return save_path


def is_valid_number(input_str):
    # 正则表达式匹配0-1之间的2位小数
    pattern = r"^0\.\d{2}$|^1\.00$"
    return bool(re.match(pattern, input_str))


def get_print_len(print_cnt, print_str):
    first_len = (print_cnt - len(print_str)) // 2
    last_len = print_cnt - len(print_str) - first_len
    return first_len, last_len


def is_positive_integer(input_str):
    return bool(re.match(r'^[1-9]\d*$', input_str))
