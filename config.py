import argparse
from sympy import false

### Unlearn parameters
### CCFR unlearn
parser.add_argument(
    '--weight_modify_method',
    type=str,
    default='NoclassT',
    choices=[
        'random', 'zero', 'negative', 'scale',
        'large', 'orthogonal', 'mean_other', 'noise'
    ]
)

parser.add_argument(
    '--weight_scale_factor',
    type=float,
    default=0.0,
    help='used for scale method'
)

parser.add_argument(
    '--weight_large_value',
    type=float,
    default=100.0,
    help='used for large method'
)

parser.add_argument(
    '--weight_noise_std',
    type=float,
    default=-100.0,
    help='used for noise method'
)

#FSC
# Unlearning hyperparameters
parser.add_argument("--forget_ratio_first_layer", type=float, nargs="+", default=[0.0],
                    help="Forget ratios for the first layer")
parser.add_argument("--forget_ratio_conv1", type=float, nargs="+", default=[0.01, 0.02, 0.05],
                    help="Forget ratios for conv1 layer")
parser.add_argument("--forget_ratio_conv2", type=float, nargs="+", default=[0.01, 0.02, 0.05],
                    help="Forget ratios for conv2 layer")

# Finetuning hyperparameters
parser.add_argument("--finetune_epochs", type=int, nargs="+", default=[3, 4, 5],
                    help="Number of finetuning epochs")
parser.add_argument("--finetune_lr", type=float, nargs="+", default=[0.001, 0.01, 0.1],
                    help="Learning rates for finetuning")
