"""
Linear Probe evaluation using your existing config.config.parser.
Model path and dataset are hard-coded inside the script.
"""

import argparse
import json
from pathlib import Path

import torch
import copy
import numpy as np

from config.config import parser as base_parser
from utils import get_model, get_dataset
from evaluation.linear_prob import run_linear_probe_on_fresh_clone
from evaluation.linear_prob_whole import run_linear_probe_both, plot_LP


# ===================== 在这里改 =====================
MODEL_DIR = "./checkpoints/ssd/[5]_cifar10_resnet18"
MODEL_NAME = "5.pt" #"5_6m1_w.pt" [3, 4, 5]_tinyimagenet_resnet18
unlearn_class = [5]
DATASET = "cifar10" # "tinyimagenet"
ARCH = "resnet18"
DEVICE = "cuda"
# ====================================================

def create_data_loaders(args, train_dataset, val_dataset, test_dataset,
                        retain_dataset, forget_dataset, train_kwargs, test_kwargs):
    """创建所有数据加载器"""
    train_loader = torch.utils.data.DataLoader(train_dataset, **train_kwargs)
    val_loader = torch.utils.data.DataLoader(val_dataset, **train_kwargs) if val_dataset else None
    test_loader = torch.utils.data.DataLoader(test_dataset, **test_kwargs)
    retain_loader = torch.utils.data.DataLoader(retain_dataset, **train_kwargs)
    forget_loader = None if len(forget_dataset) == 0 else torch.utils.data.DataLoader(forget_dataset, **train_kwargs)

    # 子集加载器（用于快速实验）
    sub_index = np.arange(len(train_dataset))
    if args.sub_set_mode:
        np.random.shuffle(sub_index)
        sub_index = sub_index[:args.sub_set_samples]
    sub_dataset = torch.utils.data.Subset(train_dataset, sub_index)
    sub_loader = torch.utils.data.DataLoader(sub_dataset, **train_kwargs)

    return train_loader, val_loader, test_loader, retain_loader, forget_loader, sub_loader, sub_index


def prepare_train_val_split(args, dataset1, dataset2):
    """为 pre_train 模式划分训练集和验证集

    Args:
        args: 命令行参数
        dataset1: 原始训练集
        dataset2: 原始测试集

    Returns:
        train_dataset: 划分后的训练集
        val_dataset: 验证集
        test_dataset: 测试集（原样返回）
    """
    total_len = len(dataset1)
    val_len = int(total_len * args.val_ratio)
    train_len = total_len - val_len

    g = torch.Generator().manual_seed(args.seed)
    all_indices = torch.randperm(total_len, generator=g).tolist()
    train_indices = all_indices[:train_len]
    val_indices = all_indices[train_len:]

    # 处理 CIFAR 格式数据集
    if hasattr(dataset1, "data"):
        train_dataset = copy.deepcopy(dataset1)
        val_dataset = copy.deepcopy(dataset1)
        train_dataset.data = dataset1.data[train_indices]
        val_dataset.data = dataset1.data[val_indices]
        train_dataset.targets = [dataset1.targets[i] for i in train_indices]
        val_dataset.targets = [dataset1.targets[i] for i in val_indices]
    else:
        # 处理 ImageFolder 格式
        train_dataset = copy.deepcopy(dataset1)
        val_dataset = copy.deepcopy(dataset1)
        train_dataset.samples = [dataset1.samples[i] for i in train_indices]
        val_dataset.samples = [dataset1.samples[i] for i in val_indices]

        if hasattr(dataset1, "imgs"):
            train_dataset.imgs = train_dataset.samples
            val_dataset.imgs = val_dataset.samples

        if hasattr(dataset1, "targets"):
            train_dataset.targets = [dataset1.targets[i] for i in train_indices]
            val_dataset.targets = [dataset1.targets[i] for i in val_indices]
        else:
            train_dataset.targets = [s[1] for s in train_dataset.samples]
            val_dataset.targets = [s[1] for s in val_dataset.samples]

    # 测试集保持不变
    test_dataset = dataset2

    return train_dataset, val_dataset, test_dataset

def build_eval_args():
    """
    使用你已有的 parser，只覆盖必要的字段
    """
    args = base_parser.parse_args([])
    args.train_transform = not args.no_train_transform

    # 数据集 & 模型
    args.dataset = DATASET
    args.arch = ARCH
    args.num_classes = {
        "cifar10": 10,
        "cifar100": 100,
        "tinyimagenet": 200,
    }[DATASET]
    args.unlearn_class = unlearn_class

    # 训练无关，但 dataloader 需要
    args.data_path = "./data/"
    args.batch_size = 128
    args.test_batch_size = 256
    args.prob_batch_size = 256
    args.seed = 42
    args.no_cuda = False
    args.gpu_id = 0

    # 遗忘相关（占位，不影响 LP）
    args.unlearn_method = "pre_train"

    # 显式关闭 CMF（保险）
    args.remove_FC = False
    args.CMFClassifier = False

    return args


def build_loaders(args):
    dataset1, dataset2 = get_dataset(args)
    train_dataset, val_dataset, test_dataset = prepare_train_val_split(args, dataset1, dataset2)

    train_kwargs = {
        "batch_size": args.batch_size,
        "shuffle": True,
        "num_workers": 4,
        "pin_memory": True,
    }
    test_kwargs = {
        "batch_size": args.test_batch_size,
        "shuffle": False,
        "num_workers": 4,
        "pin_memory": True,
    }

    from utils import get_retain_forget_partition
    retain_dataset, forget_dataset = get_retain_forget_partition(
        args, train_dataset, args.unlearn_class
    )

    return create_data_loaders(
        args,
        train_dataset,
        val_dataset,
        test_dataset,
        retain_dataset,
        forget_dataset,
        train_kwargs,
        test_kwargs,
    )


def main():
    args = build_eval_args()


    device = torch.device(
        DEVICE if torch.cuda.is_available() else "cpu"
    )

    model_path = Path(MODEL_DIR) / MODEL_NAME
    out_dir = Path(MODEL_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"🚀 Loading model: {model_path}")

    model = get_model(args, device)
    ckpt = torch.load(model_path, map_location=device)
    state_dict = ckpt.get("state_dict", ckpt)
    model.load_state_dict(state_dict, strict=False)
    model.eval()

    print("📦 Building data loaders...")
    train_loader, _, test_loader, _, _, _, _ = build_loaders(args)

    print("🔍 Running linear probe...")

    lp_results = run_linear_probe_on_fresh_clone(
        args=args,
        get_model_fn=get_model,
        device_probe=device,
        src_model=model,
        train_loader=train_loader,
        test_loader=test_loader,
        num_classes=args.num_classes,
        bs_probe=args.prob_batch_size,
    )

    # outs_LP, lp_df = run_linear_probe_both(
    #     args, model, train_loader, test_loader,
    #     device=device,
    #     num_classes=args.num_classes,
    #     bs_probe=args.prob_batch_size
    # )

    out_path = out_dir / f"{Path(MODEL_NAME).stem}_linear_probe.json"
    with open(out_path, "w") as f:
        json.dump(lp_results, f, indent=2)

    # out_path = out_dir / f"{Path(MODEL_NAME).stem}_linear_probe_all.json"
    # with open(out_path, "w") as f:
    #     json.dump(outs_LP, f, indent=2)

if __name__ == "__main__":
    main()
