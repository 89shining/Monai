"""
将nnUNet数据集转为monai格式
monai_data/
  GTVp_000_ct.nii.gz -> imagesTr
  GTVp_000_seg.nii.gz -> labelsTr
"""

import os
import shutil
from glob import glob

def convert_nnUNet_to_monai(
    imagesTr_dir,
    labelsTr_dir,
    out_dir,
    use_symlink=True
):
    """
    将 nnUNet 格式转换为 MONAI run_net.py 需要的 *_ct.nii.gz 和 *_seg.nii.gz 格式。

    imagesTr_dir: nnUNet imagesTr 路径
    labelsTr_dir: nnUNet labelsTr 路径
    out_dir: 输出数据目录
    use_symlink: True 使用软链接，False 复制文件
    """

    os.makedirs(out_dir, exist_ok=True)

    images = sorted(glob(os.path.join(imagesTr_dir, "*.nii.gz")))
    labels = sorted(glob(os.path.join(labelsTr_dir, "*.nii.gz")))

    assert len(images) == len(labels), "图像与标签数量不一致！"

    for img_path, lbl_path in zip(images, labels):
        # 例如 /xxx/imagesTr/GTVp_000_0000.nii.gz → GTVp_000
        base_name = os.path.basename(lbl_path).replace(".nii.gz", "")   # GTVp_000

        # 输出文件路径
        new_img_name = f"{base_name}_ct.nii.gz"
        new_lbl_name = f"{base_name}_seg.nii.gz"

        out_img = os.path.join(out_dir, new_img_name)
        out_lbl = os.path.join(out_dir, new_lbl_name)

        if use_symlink:
            # 软链接（不占空间）
            if not os.path.exists(out_img):
                os.symlink(os.path.abspath(img_path), out_img)
            if not os.path.exists(out_lbl):
                os.symlink(os.path.abspath(lbl_path), out_lbl)
        else:
            # 复制文件
            shutil.copy(img_path, out_img)
            shutil.copy(lbl_path, out_lbl)

        print(f"Created: {new_img_name}  {new_lbl_name}")

    print("\n转换完成！可以直接用于 run_net.py 的训练。")


if __name__ == "__main__":
    imagesTr = "/home/wusi/nnUNet/nnUNetFrame/DATASET/nnUNet_raw/Dataset001_GTVp/imagesTr"
    labelsTr = "/home/wusi/nnUNet/nnUNetFrame/DATASET/nnUNet_raw/Dataset001_GTVp/labelsTr"
    output  = "/home/wusi/Monai/3d_segmentation/challenge_baseline/GTVp/monai_data/train"  # 输出目录

    convert_nnUNet_to_monai(imagesTr, labelsTr, output)
