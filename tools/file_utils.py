from config.config import Constant
import os


# todo 可修改
video_extensions = ['.avi', '.mp4', '.flv', '.mov', '.wmv', '.mpg', '.mkv']
support_extensions = [Constant.AVI, Constant.MP4, Constant.FLV]


def is_path(user_input):
    return os.path.exists(user_input)

def check_path(filepath):
    result = ''
    if os.path.isdir(filepath):
        result = Constant.DIR
    elif os.path.isfile(filepath):
        result = Constant.FILE
    else:
        result = Constant.ERROR
    return result


def check_input_save_path(save_path):
    result = False
    if '.' in save_path:
        save_dir, save_file = os.path.split(save_path)
        if save_file.split(".")[-1].lower() in support_extensions and check_path(save_dir) == Constant.DIR:
            result = True

    elif check_path(save_path) == Constant.DIR:
        result = True

    return result


def get_video_files_in_directory(directory):
    files_list = []
    for file in os.listdir(directory):
        if os.path.isfile(os.path.join(directory, file)):
            if any(file.endswith(ext) for ext in video_extensions):
                files_list.append(file)
    return files_list