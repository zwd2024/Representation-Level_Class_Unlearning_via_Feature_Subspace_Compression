import torch
import torch.nn.functional as F


def CCFRUnlearn(
    args,
    model,
    device,
):
    model.to(device)

    with torch.no_grad():

        if not hasattr(model, "fc"):
            raise ValueError("Model does not have fc layer.")

        fc = model.fc

        if fc.weight is None:
            raise ValueError("fc.weight does not exist.")

        W = fc.weight

        # -----------------------------------------
        # support int or list
        # -----------------------------------------
        classes = args.unlearn_class

        if isinstance(classes, int):
            classes = [classes]

        if not isinstance(classes, (list, tuple)):
            raise ValueError(
                f"unlearn_class should be int/list/tuple, got {type(classes)}"
            )

        method = args.weight_modify_method

        # =========================================
        # process every forgotten class
        # =========================================
        for cls in classes:

            if cls < 0 or cls >= W.shape[0]:
                raise ValueError(
                    f"unlearn_class={cls} exceeds number of classes={W.shape[0]}"
                )

            original_w = W[cls].clone()

            # --------------------------------------------------
            # 1. Random Initialization
            # --------------------------------------------------
            if method == "random":

                new_w = torch.empty_like(original_w)

                torch.nn.init.kaiming_normal_(
                    new_w.unsqueeze(0),
                    mode="fan_in",
                    nonlinearity="linear",
                )

                W[cls].copy_(new_w)

            # --------------------------------------------------
            # 2. Zero Vector
            # --------------------------------------------------
            elif method == "zero":

                W[cls].zero_()

            # --------------------------------------------------
            # 3. Negative Prototype
            # --------------------------------------------------
            elif method == "negative":

                W[cls].copy_(-original_w)

            # --------------------------------------------------
            # 4. Scale
            # --------------------------------------------------
            elif method == "scale":

                W[cls].copy_(
                    args.weight_scale_factor * original_w
                )

            # --------------------------------------------------
            # 5. Large Constant
            # --------------------------------------------------
            elif method == "large":

                W[cls].fill_(args.weight_large_value)

            # --------------------------------------------------
            # 6. Orthogonal Direction
            # --------------------------------------------------
            elif method == "orthogonal":

                rand_vec = torch.randn_like(original_w)

                proj = (
                    torch.dot(rand_vec, original_w)
                    / (torch.norm(original_w) ** 2 + 1e-12)
                ) * original_w

                ortho = rand_vec - proj

                ortho = F.normalize(
                    ortho,
                    dim=0,
                )

                ortho = ortho * torch.norm(original_w)

                W[cls].copy_(ortho)

            # --------------------------------------------------
            # 7. Mean of Other Classes
            # --------------------------------------------------
            elif method == "mean_other":

                mask = torch.arange(
                    W.shape[0],
                    device=W.device,
                ) != cls

                mean_w = W[mask].mean(dim=0)

                W[cls].copy_(mean_w)

            # --------------------------------------------------
            # 8. Gaussian Noise
            # --------------------------------------------------
            elif method == "noise":

                noise = (
                    torch.randn_like(original_w)
                    * args.weight_noise_std
                )

                W[cls].copy_(
                    original_w + noise
                )

            else:

                raise ValueError(
                    f"Unknown weight_modify_method: {method}"
                )

    return model
