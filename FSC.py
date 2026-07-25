import torch
import torch.nn as nn
import torch.nn.functional as F
import random
from collections import defaultdict


# ============================================================
# 0. 一次性收集所有层的激活和特征中心
# ============================================================
def collect_all_activations_and_centers(
        model,
        forget_loader,
        retain_loader,
        target_blocks,  # [(block_name, need_bn), ...]  need_bn 由你选择
        forget_classes,
        retain_classes,
        device,
        num_samples=500,
        eps=1e-6
):
    """
    一次性收集所有指定 block 的激活值和特征中心

    Args:
        target_blocks: list of tuples (block_name, need_bn)
                      例如: [("layer1.0", False), ("layer1.1", True), ...]

    Returns:
        conv_scores: dict {block_name: score_tensor}
        bn_transforms: dict {block_name: (bn_layer, projection_matrix)}
        conv_layers: dict {block_name: conv_layer}
    """
    model.eval()

    # 存储激活和 BN 输出
    conv_activations = {}
    bn_activations = {}

    # 存储 hooks
    conv_hooks = []
    bn_hooks = []

    # 存储需要统计的层信息
    conv_layers = {}  # block_name -> conv_layer
    bn_layers = {}  # block_name -> bn_layer (只有 need_bn=True 的)

    bn_transforms = {}

    # =====================================================
    # 1. 注册所有需要的 hooks
    # =====================================================
    for block_name, need_bn in target_blocks:
        target_block = dict(model.named_modules()).get(block_name, None)
        if target_block is None:
            print(f"Warning: Block {block_name} not found, skipping")
            continue

        # 找到最后一个卷积层
        conv_layer = None
        for name, module in target_block.named_modules():
            if isinstance(module, torch.nn.Conv2d):
                conv_layer = module

        if conv_layer is None:
            print(f"Warning: No Conv2d found in {block_name}, skipping")
            continue

        conv_layers[block_name] = conv_layer

        # 注册 conv hook
        def make_conv_hook(name):
            def hook_fn(module, input, output):
                conv_activations[name] = output.detach()

            return hook_fn

        conv_hooks.append(conv_layer.register_forward_hook(make_conv_hook(block_name)))

        # 如果需要 BN
        if need_bn:
            bn_layer = None
            for name, module in target_block.named_modules():
                if isinstance(module, torch.nn.BatchNorm2d):
                    bn_layer = module
                    break

            if bn_layer is not None:
                bn_layers[block_name] = bn_layer

                def make_bn_hook(name):
                    def hook_fn(module, input, output):
                        bn_activations[name] = output.detach()

                    return hook_fn

                bn_hooks.append(bn_layer.register_forward_hook(make_bn_hook(block_name)))

    # =====================================================
    # 2. 收集 conv 输出的均值（用于计算 importance score）
    # =====================================================
    def collect_conv_means(loader, class_set):
        """收集每个 block 的 conv 输出均值（按类）- 优化版"""
        class_means = {}

        # 预处理：将所有类别需要的数据结构初始化
        for cls in class_set:
            class_means[cls] = {}

        # 为每个类别预先初始化累加器
        block_sums = {cls: defaultdict(float) for cls in class_set}
        block_counts = {cls: defaultdict(int) for cls in class_set}

        # 记录每个类别已经采样的数量
        sampled_per_class = {cls: 0 for cls in class_set}
        target_per_class = num_samples // len(class_set)

        # 单次遍历数据集
        with torch.no_grad():
            for inputs, labels in loader:
                inputs = inputs.to(device)
                labels = labels.to(device)

                # 检查是否所有类别都已采样足够
                all_sampled = all(sampled_per_class[cls] >= target_per_class for cls in class_set)
                if all_sampled:
                    break

                # 前向传播一次，所有类别共享
                model(inputs)

                # 处理每个类别
                for cls in class_set:
                    if sampled_per_class[cls] >= target_per_class:
                        continue

                    mask = labels == cls
                    if mask.sum() == 0:
                        continue

                    # 对每个block处理
                    for block_name, acts in conv_activations.items():
                        # 取当前类别的样本
                        cls_acts = acts[mask]
                        if cls_acts.ndim == 4:
                            cls_acts = cls_acts.mean(dim=[2, 3])

                        # 累加
                        block_sums[cls][block_name] += cls_acts.sum(dim=0).cpu()
                        block_counts[cls][block_name] += cls_acts.shape[0]

                    sampled_per_class[cls] += mask.sum().item()

        # 计算均值
        for cls in class_set:
            for block_name in block_sums[cls]:
                if block_counts[cls][block_name] > 0:
                    class_means[cls][block_name] = block_sums[cls][block_name] / block_counts[cls][block_name]
                else:
                    class_means[cls][block_name] = None

        return class_means

    # 收集 forget 和 retain 类的 conv 输出均值
    print("[Collect] Computing conv output means...")
    forget_conv_means = collect_conv_means(forget_loader, forget_classes)
    retain_conv_means = collect_conv_means(retain_loader, retain_classes)

    # =====================================================
    # 3. 收集每个保留类的 BN 特征均值（仅对 need_bn=True 的层）
    # =====================================================
    def collect_bn_class_means(loader, class_list):
        """收集每个 block 的 BN 输出按类均值 - 优化版"""
        class_means = {}

        if not bn_activations:
            return class_means

        # 初始化结果字典
        for cls in class_list:
            class_means[cls] = {}

        # 为每个类别预先初始化累加器
        block_sums = {cls: defaultdict(float) for cls in class_list}
        block_counts = {cls: defaultdict(int) for cls in class_list}

        # 记录每个类别已经采样的数量
        sampled_per_class = {cls: 0 for cls in class_list}
        target_per_class = num_samples // len(class_list)

        # 单次遍历数据集
        with torch.no_grad():
            for inputs, labels in loader:
                inputs = inputs.to(device)
                labels = labels.to(device)

                # 检查是否所有类别都已采样足够
                all_sampled = all(sampled_per_class[cls] >= target_per_class for cls in class_list)
                if all_sampled:
                    break

                # 前向传播一次，所有类别共享
                model(inputs)

                # 处理每个类别
                for cls in class_list:
                    if sampled_per_class[cls] >= target_per_class:
                        continue

                    mask = labels == cls
                    if mask.sum() == 0:
                        continue

                    # 对每个block处理
                    for block_name, acts in bn_activations.items():
                        # 取当前类别的样本
                        cls_acts = acts[mask]
                        if cls_acts.ndim == 4:
                            cls_acts = cls_acts.mean(dim=[2, 3])

                        # 累加
                        block_sums[cls][block_name] += cls_acts.sum(dim=0).cpu()
                        block_counts[cls][block_name] += cls_acts.shape[0]

                    sampled_per_class[cls] += mask.sum().item()

        # 计算均值
        for cls in class_list:
            for block_name in block_sums[cls]:
                if block_counts[cls][block_name] > 0:
                    class_means[cls][block_name] = block_sums[cls][block_name] / block_counts[cls][block_name]
                else:
                    class_means[cls][block_name] = None

        return class_means

    bn_retain_means = {}
    if bn_layers:
        print("[Collect] Computing BN class means...")
        bn_retain_means = collect_bn_class_means(retain_loader, retain_classes)
        bn_forget_means = collect_bn_class_means(forget_loader, forget_classes)

    # 移除 hooks
    for handle in conv_hooks:
        handle.remove()
    for handle in bn_hooks:
        handle.remove()

    # =====================================================
    # 4. 计算每个 block 的 importance score
    # =====================================================
    conv_scores = {}
    for block_name in conv_layers.keys():
        # 计算 forget 和 retain 的平均值
        forget_sum = None
        retain_sum = None
        count_f = 0
        count_r = 0

        for cls in forget_classes:
            mean_vec = forget_conv_means.get(cls, {}).get(block_name)
            if mean_vec is not None:
                if forget_sum is None:
                    forget_sum = mean_vec
                else:
                    forget_sum += mean_vec
                count_f += 1

        for cls in retain_classes:
            mean_vec = retain_conv_means.get(cls, {}).get(block_name)
            if mean_vec is not None:
                if retain_sum is None:
                    retain_sum = mean_vec
                else:
                    retain_sum += mean_vec
                count_r += 1

        if forget_sum is not None and retain_sum is not None:
            mean_forget = forget_sum / max(count_f, 1)
            mean_retain = retain_sum / max(count_r, 1)
            conv_scores[block_name] = mean_forget / (mean_retain + eps)
        else:
            conv_scores[block_name] = torch.zeros(conv_layers[block_name].weight.shape[0], device=device)

        # =====================================================
        # 5. 构建每个需要 BN 变换的层的投影矩阵
        # =====================================================


        for block_name, bn_layer in bn_layers.items():
            d = bn_layer.weight.shape[0]

            all_centers_retain = []
            all_centers_unlearn = []

            for cls in retain_classes:
                mean_vec = bn_retain_means.get(cls, {}).get(block_name)
                if mean_vec is not None:
                    mean_vec_normalized = mean_vec.to(device) / (mean_vec.norm() + eps)
                    all_centers_retain.append(mean_vec_normalized)

            for cls in forget_classes:
                mean_vec = bn_forget_means.get(cls, {}).get(block_name)
                if mean_vec is not None:
                    mean_vec_normalized = mean_vec.to(device) / (mean_vec.norm() + eps)
                    all_centers_unlearn.append(mean_vec_normalized)

            r = len(all_centers_retain)
            f = len(all_centers_unlearn)

            # =====================================================
            # 构建基底矩阵 M（正交矩阵，前 r 列是 B）
            # =====================================================
            B_r = torch.stack(all_centers_retain, dim=1)  # [d, r]
            B_f = torch.stack(all_centers_unlearn, dim=1)

            # QR 分解得到正交矩阵
            Q_r, _ = torch.linalg.qr(B_r, mode='complete')  # [d, d]
            Q_f, _ = torch.linalg.qr(B_f, mode='complete')

            if B_r.shape[1] > Q_r.shape[1]:
                # Q_r = B_r[:,:Q_r[:,:Q_r.shape[1]]]
                Q_r = Q_r
            else:
                Q_r[:,:r] = B_r

            if B_f.shape[1] > Q_f.shape[1]:
                # Q_f = B_f[:,:Q_f[:,:Q_f.shape[1]]]
                Q_f = Q_f
            else:
                Q_f[:,:f] = B_f

            # 替换前 r 列为 B
            # if r > Q.shape[1]:
            #     Q[:, :] = B[:, :Q.shape[1]]  # 第一个卷积仅64个特征，CIFAR100会出错
            # else:
            #     Q[:, :r] = B

            # 求逆
            Q_r_inv = torch.linalg.inv(Q_r)
            Q_f_inv = torch.linalg.inv(Q_f)

            # =====================================================
            # 构建压缩掩码 P（在 Q 的坐标空间中）
            # =====================================================
            # 只有纯遗忘方向需要压缩
            mask_r = torch.ones(d, device=device)
            mask_f = torch.ones(d, device=device)

            mask_r[r:].zero_()
            mask_f[:f].zero_()

            P_r = torch.diag(mask_r)  # [d, d]
            P_f = torch.diag(mask_f)


            # =====================================================
            # 最终变换矩阵（在原始空间中）
            # =====================================================
            # 由于 Q 是正交矩阵，Q^T = Q^{-1}
            # 在坐标空间中的操作：x' = Q^T x
            # 压缩：x'' = P x'
            # 逆变换：x_new = Q x''
            # 所以整体：x_new = Q @ P @ Q^T @ x
            Q_transform = (Q_r @ P_r @ Q_r_inv) @ (Q_f @ P_f @ Q_f_inv)

            bn_transforms[block_name] = (bn_layer, Q_transform)

            print(f"[Collect] Built transform for {block_name}")
            print(f"  - d={d}, independent directions={r}")
            # print(f"  - Pure forget directions (compressed): {compressed_count}")
            # print(f"  - Retained directions: {r - compressed_count}")

    return conv_scores, bn_transforms, conv_layers


# ============================================================
# 1. 基于分类头权重的通道筛选
# ============================================================
def find_forget_channels_by_fc(
        fc_weight,
        forget_classes,
        retain_classes,
        mode="mean",
        eps=1e-6,
        seed=None
):
    if seed is not None:
        torch.manual_seed(seed)
        random.seed(seed)

    d = fc_weight.shape[1]

    if mode == "random":
        return torch.rand(d, device=fc_weight.device)

    w_f = fc_weight[forget_classes].abs().mean(dim=0)
    w_r = fc_weight[retain_classes].abs()

    if mode == "mean":
        denom = w_r.mean(dim=0) + eps
    elif mode == "max":
        denom = w_r.max(dim=0).values + eps
    else:
        raise ValueError(f"Unknown mode: {mode}")

    return w_f / denom


# ============================================================
# 2. 卷积核抑制
# ============================================================
def suppress_conv_channels(
        conv,
        channels,
        score,
        strategy="zero",
        alpha=1,
        suppress_input=False
):
    with torch.no_grad():
        if strategy == "zero":
            conv.weight.data[channels, :] = 0.0
            if suppress_input:
                conv.weight.data[:, channels] = 0.0

        elif strategy == "scale":
            conv.weight.data[channels, :] *= alpha
            if suppress_input:
                conv.weight.data[:, channels] *= alpha

        elif strategy == "random_init":
            conv.weight.data[channels, :] = torch.randn_like(
                conv.weight.data[channels, :]
            ) * alpha
        elif strategy == "replace_with_low_score":
            if not isinstance(score, torch.Tensor):
                raise ValueError("replace_with_low_score requires alpha to be a score tensor")

            num_channels = score.shape[0]
            high_channels = channels
            low_k = len(high_channels)
            low_channels = torch.topk(score, k=low_k, largest=False).indices

            for i, h in enumerate(high_channels):
                l = low_channels[i % len(low_channels)]
                conv.weight.data[h] = conv.weight.data[l].clone()
        elif strategy == "replace_with_mid_score":
            if not isinstance(score, torch.Tensor):
                raise ValueError("replace_with_mid_score requires score to be a score tensor")

            num_channels = score.shape[0]
            high_channels = channels
            sorted_indices = torch.argsort(score)
            mid_start = (num_channels - len(high_channels)) // 2
            mid_end = mid_start + len(high_channels)
            mid_channels = sorted_indices[mid_start:mid_end]

            for i, h in enumerate(high_channels):
                m = mid_channels[i % len(mid_channels)]
                conv.weight.data[h] = conv.weight.data[m].clone()


# ============================================================
# 3. 处理第一层卷积和 BN（单独处理，因为结构不同）
# ============================================================
def process_first_layer(
        model,
        forget_loader,
        retain_loader,
        forget_classes,
        retain_classes,
        device,
        forget_ratio=0.1,
        num_samples=1000,
        eps=1e-6,
        need_bn_transform=True  # 由你选择是否对第一层 BN 做变换
):
    """处理第一层 conv1 和 bn1"""
    if not (hasattr(model, 'conv1') and hasattr(model, 'bn1')):
        return None

    print("\n[CSU] Processing first layer (conv1 and bn1)...")

    conv1 = model.conv1
    bn1 = model.bn1
    d = bn1.weight.shape[0]

    # 注册 hooks
    conv_activation = {}
    bn_activation = {}

    def conv_hook_fn(module, input, output):
        conv_activation['conv1'] = output.detach()

    def bn_hook_fn(module, input, output):
        bn_activation['bn1'] = output.detach()

    conv_handle = conv1.register_forward_hook(conv_hook_fn)
    bn_handle = bn1.register_forward_hook(bn_hook_fn) if need_bn_transform else None

    # 收集 conv 输出均值
    def collect_conv_mean(loader, class_set):
        block_sum = None
        count = 0
        seen = 0

        with torch.no_grad():
            for inputs, labels in loader:
                inputs = inputs.to(device)
                labels = labels.to(device)

                mask = torch.isin(labels, torch.tensor(class_set, device=device))
                if mask.sum() == 0:
                    continue

                inputs = inputs[mask]
                model(inputs)

                acts = conv_activation['conv1']
                if acts.ndim == 4:
                    acts = acts.mean(dim=[2, 3])

                if block_sum is None:
                    block_sum = acts.sum(dim=0).cpu()
                else:
                    block_sum += acts.sum(dim=0).cpu()
                count += acts.shape[0]
                seen += acts.shape[0]

                if seen >= num_samples:
                    break

        if block_sum is None:
            return None
        return block_sum / count

    # 收集 BN 按类均值（如果需要）
    bn_retain_means = {}
    if need_bn_transform:
        def collect_bn_class_means(loader, class_list):
            class_means = {}

            for cls in class_list:
                block_sum = None
                count = 0
                seen = 0

                with torch.no_grad():
                    for inputs, labels in loader:
                        inputs = inputs.to(device)
                        labels = labels.to(device)

                        mask = labels == cls
                        if mask.sum() == 0:
                            continue

                        inputs = inputs[mask]
                        model(inputs)

                        acts = bn_activation['bn1']
                        if acts.ndim == 4:
                            acts = acts.mean(dim=[2, 3])

                        if block_sum is None:
                            block_sum = acts.sum(dim=0).cpu()
                        else:
                            block_sum += acts.sum(dim=0).cpu()
                        count += acts.shape[0]
                        seen += acts.shape[0]

                        if seen >= num_samples // len(class_list):
                            break

                if block_sum is not None:
                    class_means[cls] = block_sum / count
                else:
                    class_means[cls] = None

            return class_means

        bn_retain_means = collect_bn_class_means(retain_loader, retain_classes)

    # 收集数据
    mean_forget = collect_conv_mean(forget_loader, forget_classes)
    mean_retain = collect_conv_mean(retain_loader, retain_classes)

    # 移除 hooks
    conv_handle.remove()
    if bn_handle is not None:
        bn_handle.remove()

    # 计算 importance score
    if mean_forget is not None and mean_retain is not None:
        score = mean_forget / (mean_retain + eps)
    else:
        score = torch.rand(d, device=device)

    # 抑制卷积核
    k = int(forget_ratio * d)
    topk_channels = torch.topk(score, k).indices.tolist()

    suppress_conv_channels(conv1, topk_channels, score, strategy="zero")

    # 构建投影矩阵并转换 BN（如果需要）
    if need_bn_transform:
        basis_list = []
        for cls in retain_classes:
            mean_vec = bn_retain_means.get(cls)
            if mean_vec is not None:
                mean_vec_normalized = mean_vec.to(device) / (mean_vec.norm() + 1e-6)
                basis_list.append(mean_vec_normalized)

        if len(basis_list) > 0:
            B = torch.stack(basis_list, dim=1)
            r = B.shape[1]
            M = torch.zeros(d, d, device=device)
            M[:, :r] = B

            bn_weight_new =  M @ bn1.weight.view(-1, 1)
            bn1.weight.data = bn_weight_new.flatten()

            print(f"[First Layer] Suppressed {k}/{d} channels, BN transformed")
        else:
            print(f"[First Layer] Suppressed {k}/{d} channels, no BN transform")
    else:
        print(f"[First Layer] Suppressed {k}/{d} channels, BN unchanged")

    return score


import torch
import torch.nn as nn
from torch.cuda.amp import autocast, GradScaler


def finetune_on_retain(
        model,
        retain_loader,
        device,
        epochs=5,
        lr=1e-4,
        weight_decay=1e-4
):
    """
    在保留类数据上微调模型，恢复由于通道抑制造成的性能下降
    """
    print("\n[CSU] Starting finetuning on retain classes...")

    model.train()

    # 只微调分类器和最后的几层
    # 可以根据需要调整哪些层参与微调
    params_to_optimize = []

    # 分类器
    params_to_optimize.append({'params': model.fc.parameters(), 'lr': lr})

    # 最后几个 block 的卷积层（可选）
    if hasattr(model, 'layer4'):
        params_to_optimize.append({'params': model.layer4.parameters(), 'lr': lr * 0.5})

    if hasattr(model, 'layer3'):
        params_to_optimize.append({'params': model.layer3.parameters(), 'lr': lr * 0.3})

    # 其他层用小学习率或冻结
    for name, param in model.named_parameters():
        if 'fc' not in name and 'layer4' not in name and 'layer3' not in name:
            param.requires_grad = False

    optimizer = torch.optim.Adam(params_to_optimize, lr=lr, weight_decay=weight_decay)
    criterion = torch.nn.CrossEntropyLoss()

    model.train()

    for epoch in range(epochs):
        total_loss = 0
        num_batches = 0

        for inputs, labels in retain_loader:
            inputs = inputs.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            num_batches += 1

        avg_loss = total_loss / num_batches
        print(f"  [Finetune] Epoch {epoch + 1}/{epochs}, Loss: {avg_loss:.4f}")

    # 恢复所有参数的梯度
    for param in model.parameters():
        param.requires_grad = True

    model.eval()
    print("[CSU] Finetuning completed.")
    return model


def validate(model, val_loader, criterion, device):
    """简单的验证函数"""
    model.eval()
    total_loss = 0
    with torch.no_grad():
        for inputs, labels in val_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            total_loss += loss.item()
    model.train()
    return total_loss / len(val_loader)


# ============================================================
# 4. 主入口
# ============================================================
def ChannelSuppressionUnlearning(
        args,
        model,
        retain_loader,
        forget_loader,
        device,
        forget_ratio=0.2,
        use_activation_for_deep=True,
):
    forget_ratio_first_layer = args.forget_ratio_first_layer
    forget_ratio_conv1 = args.forget_ratio_conv1
    forget_ratio_conv2 = args.forget_ratio_conv2
    finetune_epochs = args.finetune_epochs
    finetune_lr = args.finetune_lr

    model.eval()

    classes = args.unlearn_class
    if isinstance(classes, int):
        classes = [classes]

    K = model.fc.weight.shape[0]
    d = model.fc.weight.shape[1]
    retain_classes = [c for c in range(K) if c not in classes]


    print(f"[CSU] Forget classes: {classes}")
    print(f"[CSU] Retain classes: {len(retain_classes)} classes")

    # ============================================================
    # 0. 处理第一层卷积 (conv1) 和 BN (bn1)
    # ============================================================
    # 你可以修改 need_bn_transform=True/False 来选择是否对第一层 BN 做变换
    # process_first_layer(
    #     model, forget_loader, retain_loader,
    #     classes, retain_classes, device,
    #     forget_ratio=forget_ratio_first_layer,
    #     need_bn_transform=False  # 代码有错误，不要用
    # )

    # ============================================================
    # 构建需要处理的 block 列表（由你选择哪些需要 BN 变换）
    # ============================================================
    target_blocks = []

    # layer1
    if hasattr(model, 'layer1') and len(model.layer1) >= 2:
    #     target_blocks.append(("layer1.0", False))
        target_blocks.append(("layer1.1", True))
    #
    #
    # # layer2
    if hasattr(model, 'layer2') and len(model.layer2) >= 2:
    #     target_blocks.append(("layer2.0", False))
        target_blocks.append(("layer2.1", True))

    # layer3
    if hasattr(model, 'layer3') and len(model.layer3) >= 2:
        target_blocks.append(("layer3.0", True))
        target_blocks.append(("layer3.1", True))

    # layer4
    if hasattr(model, 'layer4'):
        target_blocks.append(("layer4.0", True))
        if len(model.layer4) > 1:
            target_blocks.append(("layer4.1", True))

    # ============================================================
    # 一次性收集所有激活和特征中心
    # ============================================================
    print("\n[CSU] Collecting activations and centers for all layers...")
    conv_scores, bn_transforms, conv_layers = collect_all_activations_and_centers(
        model, forget_loader, retain_loader,
        target_blocks, classes, retain_classes,
        device, num_samples=1000
    )

    # ============================================================
    # FC-based scores
    # ============================================================
    fc_weight = model.fc.weight.data
    fc_scores = find_forget_channels_by_fc(
        fc_weight,
        forget_classes=classes,
        retain_classes=retain_classes,
        mode="mean"
    )
    k_fc = int(forget_ratio_conv2 * d)
    topk_channels_fc = torch.topk(fc_scores, k_fc).indices.tolist()

    # ============================================================
    # 应用卷积抑制（根据收集的 scores）
    # ============================================================
    # layer1.0
    # print("conv_scores:", conv_scores)
    # if "layer1.0" in conv_scores:
    #     block = model.layer1[0]
    #     score = conv_scores["layer1.0"]
    #     k = int(forget_ratio_conv1 * score.shape[0])
    #     topk = torch.topk(score, k).indices.tolist()
    #     if hasattr(block, 'conv3'):
    #         suppress_conv_channels(block.conv3, topk, score, strategy="scale", alpha=0.1)
    #     else:
    #         suppress_conv_channels(block.conv2, topk, score, strategy="scale", alpha=0.1)
    #
    #     if "layer1.0" in bn_transforms:
    #         bn_layer, M = bn_transforms["layer1.0"]
    #         bn_weight_new =  M @ bn_layer.weight.view(-1, 1)
    #         bn_bias_new = M @ bn_layer.bias.view(-1, 1)
    #         bn_layer.weight.data = bn_weight_new.flatten()
    #         bn_layer.bias.data = bn_bias_new.flatten()
    #
    # # layer1.1
    if "layer1.1" in conv_scores:
        block = model.layer1[1]
        score = conv_scores["layer1.1"]
        k = int(forget_ratio_conv1 * score.shape[0])
        topk = torch.topk(score, k).indices.tolist()
    #     if hasattr(block, 'conv3'):
    #         suppress_conv_channels(block.conv3, topk, score, strategy="scale", alpha=0.1)
    #     else:
    #         suppress_conv_channels(block.conv2, topk, score, strategy="scale", alpha=0.1)
    #
        if "layer1.1" in bn_transforms:
            bn_layer, M = bn_transforms["layer1.1"]
            bn_weight_new =   M @ bn_layer.weight.view(-1, 1)
            bn_bias_new = M @ bn_layer.bias.view(-1, 1)
            bn_layer.weight.data = bn_weight_new.flatten()
            bn_layer.bias.data = bn_bias_new.flatten()

    # layer2.0
    # if "layer2.0" in conv_scores:
    #     block = model.layer2[0]
    #     score = conv_scores["layer2.0"]
    #     k = int(forget_ratio_conv1 * score.shape[0])
    #     topk = torch.topk(score, k).indices.tolist()
    #     if hasattr(block, 'conv3'):
    #         suppress_conv_channels(block.conv3, topk, score, strategy="scale", alpha=0.1)
    #     else:
    #         suppress_conv_channels(block.conv2, topk, score, strategy="scale", alpha=0.1)
    #
    #     if "layer2.0" in bn_transforms:
    #         bn_layer, M = bn_transforms["layer2.0"]
    #         bn_weight_new =  M @ bn_layer.weight.view(-1, 1)
    #         bn_bias_new = M @ bn_layer.bias.view(-1, 1)
    #         bn_layer.weight.data = bn_weight_new.flatten()
    #         bn_layer.bias.data = bn_bias_new.flatten()
    #
    # # layer2.1 (需要 BN 变换)
    if "layer2.1" in conv_scores:
        block = model.layer2[1]
        score = conv_scores["layer2.1"]
        k = int(forget_ratio_conv1 * score.shape[0])
        topk = torch.topk(score, k).indices.tolist()
    #     if hasattr(block, 'conv3'):
    #         suppress_conv_channels(block.conv3, topk, score, strategy="scale", alpha=0.1)
    #     else:
    #         suppress_conv_channels(block.conv2, topk, score, strategy="scale", alpha=0.1)
    #
        # 应用 BN 变换（如果你选择了 need_bn=True）
        if "layer2.1" in bn_transforms:
            bn_layer, M = bn_transforms["layer2.1"]
            bn_weight_new =  M @ bn_layer.weight.view(-1, 1)
            bn_bias_new = M @ bn_layer.bias.view(-1, 1)
            bn_layer.weight.data = bn_weight_new.flatten()
            bn_layer.bias.data = bn_bias_new.flatten()
            # print(f"[CSU] Applied BN transform to {block_name}")

    # layer3.0
    if "layer3.0" in conv_scores:
        block = model.layer3[0]
        score = conv_scores["layer3.0"]
        k = int(forget_ratio_conv1 * score.shape[0])
        topk = torch.topk(score, k).indices.tolist()
        if hasattr(block, 'conv3'):
            suppress_conv_channels(block.conv3, topk, score, strategy="scale", alpha=0.1)
        else:
            suppress_conv_channels(block.conv2, topk, score, strategy="scale", alpha=0.1)

        if "layer3.0" in bn_transforms:
            bn_layer, M = bn_transforms["layer3.0"]
            bn_weight_new =  M @ bn_layer.weight.view(-1, 1)
            bn_bias_new = M @ bn_layer.bias.view(-1, 1)
            bn_layer.weight.data = bn_weight_new.flatten()
            bn_layer.bias.data = bn_bias_new.flatten()

    # layer3.1
    if "layer3.1" in conv_scores:
        block = model.layer3[1]
        score = conv_scores["layer3.1"]
        k = int(forget_ratio_conv1 * score.shape[0])
        topk = torch.topk(score, k).indices.tolist()
        if hasattr(block, 'conv3'):
            suppress_conv_channels(block.conv3, topk, score, strategy="scale", alpha=0.1)
        else:
            suppress_conv_channels(block.conv2, topk, score, strategy="scale", alpha=0.1)

        if "layer3.1" in bn_transforms:
            bn_layer, M = bn_transforms["layer3.1"]
            bn_weight_new =  M @ bn_layer.weight.view(-1, 1)
            bn_bias_new = M @ bn_layer.bias.view(-1, 1)
            bn_layer.weight.data = bn_weight_new.flatten()
            bn_layer.bias.data = bn_bias_new.flatten()

    # layer4.0
    if "layer4.0" in conv_scores:
        block = model.layer4[0]
        score = conv_scores["layer4.0"]
        k = int(forget_ratio_conv1 * score.shape[0])
        topk = torch.topk(score, k).indices.tolist()
        if hasattr(block, 'conv3'):
            suppress_conv_channels(block.conv3, topk, score, strategy="scale", alpha=0.1)
        else:
            suppress_conv_channels(block.conv2, topk, score, strategy="scale", alpha=0.1)

        if "layer4.0" in bn_transforms:
            bn_layer, M = bn_transforms["layer4.0"]
            bn_weight_new =  M @ bn_layer.weight.view(-1, 1)
            bn_bias_new = M @ bn_layer.bias.view(-1, 1)
            bn_layer.weight.data = bn_weight_new.flatten()
            bn_layer.bias.data = bn_bias_new.flatten()

    # layer4.1 (使用 FC scores，通常不需要 BN 变换)
    if hasattr(model, 'layer4') and len(model.layer4) > 1:
        block = model.layer4[1]
        if hasattr(block, 'conv3'):
            suppress_conv_channels(block.conv3, topk_channels_fc, fc_scores, strategy="zero")
        else:
            suppress_conv_channels(block.conv2, topk_channels_fc, fc_scores, strategy="zero")

    # ============================================================
    # 最后一层的 BN 变换
    # ============================================================
    M = model.fc.weight.data.clone()  # [K, d]

    # angles = []
    # W = M / (M.norm(dim=1, keepdim=True) + 1e-12)

    # for r in retain_classes:
    #     for f in classes:  # classes = forget_classes
    #
    #         cos_theta = torch.dot(W[r], W[f]).clamp(-1.0, 1.0)
    #
    #         angle = torch.rad2deg(torch.acos(cos_theta))
    #
    #         angles.append({
    #             "retain": r,
    #             "forget": f,
    #             "cos": cos_theta.item(),
    #             "angle_deg": angle.item()
    #         })
    # angles = sorted(angles, key=lambda x: x["angle_deg"])
    #
    # for x in angles[:20]:
    #     print(
    #         f"retain={x['retain']:3d} "
    #         f"forget={x['forget']:3d} "
    #         f"angle={x['angle_deg']:.2f}° "
    #         f"cos={x['cos']:.4f}"
    #     )

    d = M.shape[1]
    # print("d: ", d)

    # 收集所有类中心（保留类 + 遗忘类）
    all_centers_retain = []  # 每个元素是 (vector, is_forget)
    all_centers_unlearn = []

    # 添加保留类中心
    for cls in retain_classes:
        mean_vec = M[cls]
        if mean_vec is not None:
            mean_vec_normalized = mean_vec.to(device) / (mean_vec.norm() + 1e-6)
            all_centers_retain.append(mean_vec_normalized)

    # 添加遗忘类中心
    for cls in classes:
        mean_vec = M[cls]
        if mean_vec is not None:
            mean_vec_normalized = mean_vec.to(device) / (mean_vec.norm() + 1e-6)
            all_centers_unlearn.append(mean_vec_normalized)

    # =====================================================
    # 找出线性无关的原始方向（对所有向量统一判断）
    # =====================================================
    # independent_dirs = []  # 独立方向向量（原始方向）
    # is_pure_forget_dir = []  # 是否纯遗忘方向（需要压缩）
    # # 记录每个独立方向对应的原始类（用于调试）
    # source_info = []  # 'retain' 或 'forget'
    #
    # # 对所有向量进行迭代，按顺序判断线性相关性
    # for idx, (vec, is_forget) in enumerate(all_centers):
    #     if len(independent_dirs) == 0:
    #         # 第一个向量，直接添加
    #         independent_dirs.append(vec)
    #         is_pure_forget_dir.append(is_forget)
    #         source_info.append('forget' if is_forget else 'retain')
    #         continue
    #
    #     # 检查当前向量是否与已有独立向量线性相关
    #     A = torch.stack(independent_dirs, dim=1)  # [d, k]
    #
    #     # 求解最小二乘：A @ coef ≈ vec
    #     try:
    #         # 使用 lstsq 求解
    #         coef = torch.linalg.lstsq(A, vec.unsqueeze(1)).solution
    #         reconstructed = A @ coef
    #         error = torch.norm(vec - reconstructed.squeeze())
    #
    #         if error < 1e-6:
    #             continue
    #     except Exception as e:
    #         # 求解失败，认为是线性无关
    #         pass
    #
    #     # 线性无关，添加为新的独立方向
    #     independent_dirs.append(vec)
    #     is_pure_forget_dir.append(is_forget)
    #     source_info.append('forget' if is_forget else 'retain')


    # =====================================================
    # 构建基底矩阵 M
    # =====================================================
    # r = len(independent_dirs)
    r = len(all_centers_retain)
    f = len(all_centers_unlearn)

    # =====================================================
    # 构建基底矩阵 M（正交矩阵，前 r 列是 B）
    # =====================================================
    B_r = torch.stack(all_centers_retain, dim=1)  # [d, r]
    B_f = torch.stack(all_centers_unlearn, dim=1)
    # print("B.shape", B.shape)
    # print("B: ",B[:, 0:10], B[:, 95:99])
    # print("independent_dirs", independent_dirs[0])

    # QR 分解得到正交矩阵
    Q_r, _ = torch.linalg.qr(B_r, mode='complete')  # [d, d]
    Q_f, _ = torch.linalg.qr(B_f, mode='complete')

    Q_r[:,:r] = B_r
    Q_f[:,:f] = B_f


    # 求逆
    Q_r_inv = torch.linalg.inv(Q_r)
    Q_f_inv = torch.linalg.inv(Q_f)

    mask_r = torch.ones(d, device=device)
    mask_f = torch.ones(d, device=device)
    mask_r[r:].zero_()
    mask_f[:f].zero_()
    # print("mask_r", mask_r)
    # print("mask_f", mask_f)

    P_r = torch.diag(mask_r)  # [d, d]
    P_f = torch.diag(mask_f)

    # =====================================================
    # 最终变换矩阵（在原始空间中）
    # =====================================================
    last_block = model.layer4[-1]
    if hasattr(last_block, "bn3"):
        bn = last_block.bn3
    elif hasattr(last_block, "bn2"):
        bn = last_block.bn2
    else:
        raise AttributeError("找不到 BN 层") #

    bn_weight_new = Q_r @ P_r @ Q_r_inv @ Q_f @ P_f @ Q_f_inv@ bn.weight.view(-1, 1)
    bn_bias_new = Q_r @ P_r @ Q_r_inv @ Q_f @ P_f @ Q_f_inv @ bn.bias.view(-1,1)

    # bn_weight_new = Q_f @ P_f @ Q_f_inv @ bn_weight_new
    # bn_bias_new = Q_f @ P_f @ Q_f_inv @ bn_bias_new


    # bn_weight_new = Q_f @ P_f @ Q_f_inv @ bn.weight.view(-1, 1)
    # bn_bias_new = Q_f @ P_f @ Q_f_inv @ bn.bias.view(-1,1)
    #
    # bn_weight_new = Q_r @ P_r @ Q_r_inv @ bn_weight_new
    # bn_bias_new = Q_r @ P_r @ Q_r_inv @ bn_bias_new
    # print("P", P[6:9,6:9])
    # print("Q", Q[:,:6])
    bn.weight.data =  bn_weight_new.flatten()
    bn.bias.data = bn_bias_new.flatten()

    # error = torch.norm(bn_weight_new.flatten() - bn.weight)
    # print(f"Identity transform error: {error:.6f}")  # 应该接近 0
    # print("bn_weight_new", bn_weight_new)

    # ========== Classifier ==========
    # with torch.no_grad():
    #     for cls in classes:
    #         model.fc.weight.data[cls, :] = -model.fc.weight.data[cls, :]
    # ============================================================
    # 微调模型（在保留类上恢复性能）
    # ============================================================
    if finetune_epochs > 0:
        model = finetune_on_retain(
            model, retain_loader, device,
            epochs=finetune_epochs,
            lr=finetune_lr
        )



    print("[CSU] Done.")
    return model
