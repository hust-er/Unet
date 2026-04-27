# config.py

import torch
import os

# 数据根目录
BASE_DIR = "NEU_patch_224_train"

# 图像与标签路径
TRAIN_IMG_DIR = os.path.join(BASE_DIR, "images")
TRAIN_MASK_DIR = os.path.join(BASE_DIR, "masks")

TEST_DIR = "NEU_patches_224_test"
TEST_IMG_DIR = os.path.join(TEST_DIR, "images")
TEST_MASK_DIR = os.path.join(TEST_DIR, "masks")

# 分割类型：1 = 二分类
NUM_CLASSES = 1
IN_CHANNELS = 3
INIT_FEATURES = 64

# 训练参数
BATCH_SIZE = 16           #########bs 4 8 12 16     current
NUM_WORKERS = 4
LR = 1e-4            ######## lr5 4 3 2
NUM_EPOCHS = 100
WEIGHT_DECAY = 0   ##### 5 4 3

TRAIN_SEED = 0    ####### 0 1 2    10

INITIALIZATION_SEED = 42

# 设备
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# 模型保存路径
CHECKPOINT_PATH =       "checkpoints_inclusion/u0_bs16_best.pth"
CHECKPOINT_PATH_FINAL = "checkpoints_inclusion/u0_bs16_final.pth"

#plots
PLOT_IOU =  "plots_inclusion/u0_bs16_IoU_curve.png"
PLOT_LOSS = "plots_inclusion/u0_bs16_loss_curve.png"
RECORD =    "plots_inclusion/u0_bs16_training_logs.npz"

RUN_LMC = True

LMC_CKPTS = [
    r"checkpoints_inclusion/u0_bs8_final.pth",
    r"checkpoints_inclusion/u1_bs8_final.pth",
    r"checkpoints_inclusion/u010_bs8_final.pth",
]

LMC_BN_RECALIB_BATCHES = 300

FEA_SIM = [
    r"checkpoints_inclusion/u0_final.pth",
    r"checkpoints_inclusion/u1_final.pth",
    r"checkpoints_inclusion/u010_final.pth",
]

TEST_FEA_DIR = "inclusion_testdata"
TEST_FEA_IMG_DIR = os.path.join(TEST_FEA_DIR, "images")
TEST_FEA_MASK_DIR = os.path.join(TEST_FEA_DIR, "masks")

FEA_SAVE_PATH = "features_inclusion_train"
