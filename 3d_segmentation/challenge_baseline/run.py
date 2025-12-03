import argparse
import glob
import logging
import os
import sys
import numpy as np
import torch
import torch.nn as nn
import monai

from monai.transforms import (
    LoadImaged, EnsureTyped, Orientationd, ScaleIntensityRanged,
    RandAffined, RandCropByPosNegLabeld, RandFlipd, RandGaussianNoised,
    SpatialPadd, Compose, Lambdad
)
from monai.data import CacheDataset, DataLoader, Dataset
from monai.engines import SupervisedTrainer, SupervisedEvaluator
from monai.inferers import SlidingWindowInferer
from monai.handlers import (
    StatsHandler, CheckpointSaver, MeanDice,
    ValidationHandler, from_engine
)

# ============================================================
# 固定随机种子
# ============================================================
monai.utils.misc.MAX_SEED = np.uint32(2**32 - 1)
monai.utils.set_determinism(seed=42)
torch.manual_seed(42)
np.random.seed(42)


# ============================================================
# 1) 数据预处理（直肠癌优化版）
# ============================================================
def get_xforms(mode="train", keys=("image", "label")):

    xforms = [
        LoadImaged(keys, ensure_channel_first=True),
        Lambdad("label", lambda x: (x > 0).astype(np.uint8)),
        Orientationd(keys, axcodes="LPS"),

        # ⚠ 直肠癌专用窗宽（避免 COVID19 风格）
        ScaleIntensityRanged(
            keys[0],
            a_min=-200, a_max=300,
            b_min=0, b_max=1,
            clip=True
        ),
    ]

    if mode == "train":
        xforms.extend([
            SpatialPadd(keys, spatial_size=(128, 128, 64), mode="reflect"),

            RandAffined(
                keys,
                prob=0.15,
                rotate_range=(0.14, 0.14, 0),  # 约 8°
                scale_range=(0.10, 0.10, 0),
                mode=("bilinear", "nearest"),
            ),

            RandCropByPosNegLabeld(
                keys,
                label_key="label",
                spatial_size=(128, 128, 64),
                num_samples=4,
                pos=4,
                neg=1
            ),

            RandGaussianNoised(keys[0], prob=0.15, std=0.01),
            RandFlipd(keys, spatial_axis=[0], prob=0.5),
            RandFlipd(keys, spatial_axis=[1], prob=0.5),
        ])

    xforms.append(EnsureTyped(keys))
    return Compose(xforms)


# ============================================================
# 2) 模型选择（你指定的四个 3D 模型）
# ============================================================
def get_net(model_name="unet"):

    num_classes = 2

    if model_name == "unet":
        return monai.networks.nets.BasicUNet(
            spatial_dims=3,
            in_channels=1,
            out_channels=num_classes,
            features=(32, 32, 64, 128, 256, 32)
        )

    if model_name == "vnet":
        return monai.networks.nets.VNet(
            spatial_dims=3,
            in_channels=1,
            out_channels=num_classes
        )

    if model_name == "unetr":
        return monai.networks.nets.UNETR(
            in_channels=1,
            out_channels=num_classes,
            img_size=(128, 128, 64),
            feature_size=16,
        )

    if model_name == "swinunetr":
        return monai.networks.nets.SwinUNETR(
            img_size=(128, 128, 64),
            in_channels=1,
            out_channels=num_classes,
        )

    raise ValueError(f"Unknown model name: {model_name}")


# ============================================================
# 3) Dice + CrossEntropy
# ============================================================
class DiceCELoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.dice = monai.losses.DiceLoss(to_onehot_y=True, softmax=True)
        self.ce = nn.CrossEntropyLoss()

    def forward(self, y_pred, y_true):
        dice = self.dice(y_pred, y_true)
        ce = self.ce(y_pred, y_true.squeeze(1).long())
        return dice + ce


# ============================================================
# 4) Training pipeline
# ============================================================
def train(data_folder, model_folder, model_name):

    images = sorted(glob.glob(os.path.join(data_folder, "*_ct.nii.gz")))
    labels = sorted(glob.glob(os.path.join(data_folder, "*_seg.nii.gz")))

    logging.info(f"Found {len(images)} samples.")

    n_train = int(0.8 * len(images))
    train_files = [{"image": im, "label": lab} for im, lab in zip(images[:n_train], labels[:n_train])]
    val_files   = [{"image": im, "label": lab} for im, lab in zip(images[n_train:], labels[n_train:])]

    train_ds = CacheDataset(train_files, transform=get_xforms("train"))
    val_ds   = CacheDataset(val_files, transform=get_xforms("val"))

    train_loader = DataLoader(train_ds, batch_size=2, shuffle=True, num_workers=2)
    val_loader   = DataLoader(val_ds, batch_size=1, num_workers=2)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net = get_net(model_name).to(device)

    optimizer = torch.optim.AdamW(net.parameters(), lr=1e-4, weight_decay=1e-5)

    # Sliding window inferer
    inferer = SlidingWindowInferer(
        roi_size=(128, 128, 64),
        sw_batch_size=2,
        overlap=0.5,
    )

    # Evaluator
    evaluator = SupervisedEvaluator(
        device=device,
        val_data_loader=val_loader,
        network=net,
        inferer=inferer,
        postprocessing=Compose([
            monai.transforms.AsDiscreted(
                keys=("pred", "label"),
                argmax=(True, False),
                to_onehot=2
            )
        ]),
        key_val_metric={
            "val_mean_dice": MeanDice(
                include_background=False,
                output_transform=from_engine(["pred", "label"])
            )
        },
        val_handlers=[
            CheckpointSaver(
                save_dir=model_folder,
                save_dict={"net": net},
                save_key_metric=True,
                key_metric_n_saved=3
            )
        ]
    )

    # Trainer
    trainer = SupervisedTrainer(
        device=device,
        max_epochs=300,
        train_data_loader=train_loader,
        network=net,
        optimizer=optimizer,
        loss_function=DiceCELoss(),
        inferer=inferer,
        train_handlers=[
            ValidationHandler(validator=evaluator, interval=1, epoch_level=True),
            StatsHandler(tag_name="train_loss", output_transform=from_engine(["loss"], first=True))
        ]
    )

    trainer.run()


# ============================================================
# 5) Inference pipeline
# ============================================================
def infer(data_folder, model_folder, output_folder, model_name):

    ckpts = sorted(glob.glob(os.path.join(model_folder, "*.pt")))
    ckpt = ckpts[-1]
    print("Using checkpoint:", ckpt)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net = get_net(model_name).to(device)
    net.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
    net.eval()

    images = sorted(glob.glob(os.path.join(data_folder, "*_ct.nii.gz")))
    infer_ds = Dataset([{"image": im} for im in images], transform=get_xforms("val"))
    infer_loader = DataLoader(infer_ds, batch_size=1, num_workers=2)

    inferer = SlidingWindowInferer(roi_size=(128, 128, 64))

    saver = monai.transforms.SaveImage(
        output_dir=output_folder,
        output_ext=".nii.gz",
        separate_folder=False
    )

    with torch.no_grad():
        for batch in infer_loader:
            img = batch["image"].to(device)
            pred = inferer(img, net)
            pred = pred.argmax(dim=1, keepdims=True)
            saver(pred)


# ============================================================
# 6) Argument Parser
# ============================================================
if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["train", "infer"])
    parser.add_argument("--data_folder", type=str, required=True)
    parser.add_argument("--model_folder", type=str, default="runs")
    parser.add_argument("--output_folder", type=str, default="output")
    parser.add_argument("--model", type=str, default="unet",
                        choices=["unet", "vnet", "unetr", "swinunetr"])
    args = parser.parse_args()

    logging.basicConfig(stream=sys.stdout, level=logging.INFO)

    if args.mode == "train":
        train(args.data_folder, args.model_folder, args.model)

    elif args.mode == "infer":
        infer(args.data_folder, args.model_folder, args.output_folder, args.model)
