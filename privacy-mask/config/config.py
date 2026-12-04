class Constant:
    # ---------- device ----------
    DEVICE_CPU = 'cpu'

    # ---------- common ----------
    Y = 'Y'
    Y_LOWER = 'y'
    N = 'N'
    N_LOWER = 'n'

    # ---------- video / image ----------
    AVI = 'avi'
    MP4 = 'mp4'
    FLV = 'flv'
    JPG, JPEG, JPE = 'jpg', 'jpeg', 'jpe'
    PNG, TIF, TIFF, BMP = 'png', 'tif', 'tiff', 'bmp'
    FOURCC_MP42 = 'MP42'
    FOURCC_MP4V = 'mp4v'
    FOURCC_FLV1 = 'FLV1'
    VIDEO_DEFAULT_ADD_CONSTANT = '_mosaic'
    IMAGE_DEFAULT_ADD_CONSTANT = '_mosaic'

    # ---------- mosaic mode ----------
    # 单模型 YOLO26m-seg + 自适应像素化：默认走 SEG_MASK（实例掩码）
    SEG_MASK = 'seg_mask'          # 用 seg 的 mask 打码（贴合轮廓，主方案）
    MOSAIC = 'mosaic'              # 矩形像素化（无 mask 时回退）
    NORMAL_MOSAIC = 'normal_mosaic'  # 真高斯模糊（本工程已修复，非随机噪声）

    # ---------- adaptive pixelation ----------
    # 块大小 = max(MOSAIC_BLOCK_MIN, 目标短边 // MOSAIC_BLOCK_RATIO)
    # 依据：块太小可逆（能读出字符），块太大画面损失过大；ratio=10 为起点，可调。
    # 回滚：改这两个常量即可，不影响其它模块。
    MOSAIC_BLOCK_MIN = 12
    MOSAIC_BLOCK_RATIO = 10
    # 掩码/框边缘膨胀，消除残留轮廓（隐私泄露高发点）
    MOSAIC_DILATE_PX = 4
    GAUSSIAN_SIGMA = 16            # 高斯模糊 sigma（normal_mosaic 用）

    # ---------- detection ----------
    # Recall 优先：漏检 = 隐私泄露。低 conf 提高召回，IoU 保持常规。
    # 依据：脱敏场景宁可多打码，不可漏打。回滚：调回原仓库 0.4/0.45。
    DEFAULT_CONF = 0.15
    DEFAULT_IOU = 0.45
    DEFAULT_IMGSZ = 1280           # 街景小车牌；32 的倍数
    DETECT_MAX_STRIDE = 32
    # 视频批量：原仓库 batch=64 显存峰值高，降到 16
    DEFAULT_BATCH = 16
    # 单模型 seg：plate + face 两类
    CLASSES = ('plate', 'face')
    # 类别 id 映射（训练 data.yaml 中 names 顺序需与此一致）
    CLASS_IDS = {'plate': 0, 'face': 1}
    # 距离门限：小于该短边的目标强制放大膨胀，防小目标残留
    SMALL_TARGET_PX = 24
    SMALL_TARGET_DILATE_PX = 6

    # ---------- single model ----------
    # 阶段 3 训练产出后替换；官方 yolo26m-seg.pt 为 COCO 权重，仅用于跑通流程
    DEFAULT_WEIGHTS = 'weights/yolo26m-seg-plate-face.pt'
    SMOKE_WEIGHTS = 'weights/yolo26m-seg.pt'
