import torch
import torch.nn as nn

from input_utils.mixup_utils import Mixup
from math import floor


class PhaseShiftAugmenter(nn.Module):
    def __init__(self, args) -> None:
        super().__init__()
        self.args = args
        self.config = args.dataset_config["phase_shift"]
        self.p = 1 if args.train_mode == "predictive" and args.learn_framework == "MTSS" else self.config["prob"]
        self.modalities = args.dataset_config["modality_names"]
        self.locations = args.dataset_config["location_names"]

    def forward(self, org_loc_inputs, labels):
        """
        Frequency masking augmentation with a random frequency band.
        x: [b, c, i, s]
        Return: Same shape as x.
        """
        aug_loc_inputs = {}
        aug_mod_labels = []
        b = None  # batch size

        for loc in self.locations:
            aug_loc_inputs[loc] = {}
            for mod in self.modalities:
                # Retrieve the batch size first
                if b is None:
                    b = org_loc_inputs[loc][mod].shape[0]

                # Randomly decide whether to augment this modality
                if torch.rand(1).item() < self.p:  # 使用 PyTorch 随机数生成器
                    mod_input = org_loc_inputs[loc][mod].clone()

                    # Real --> Complex
                    b, c, i, s = mod_input.shape
                    mod_input = mod_input.reshape([b, c // 2, 2, i, s])  # Split into real and imaginary parts
                    mod_input = mod_input.permute([0, 1, 3, 4, 2]).contiguous()

                    # Extract real and imaginary parts separately
                    real_part = mod_input[..., 0]  # Real part
                    imag_part = mod_input[..., 1]  # Imaginary part

                    # Compute magnitude and angle manually
                    magnitude = torch.sqrt(real_part**2 + imag_part**2)  # Magnitude (|z|)
                    angle = torch.atan2(imag_part, real_part)             # Angle (arg(z))

                    # Perform the random phase shift
                    random_angle = (torch.rand(1).item() - 0.5) * 2 * torch.pi  # Random angle between -π and π
                    new_angles = angle + random_angle

                    # Update real and imaginary parts after phase shift
                    new_reals = magnitude * torch.cos(new_angles)
                    new_imags = magnitude * torch.sin(new_angles)

                    # Stack real and imaginary parts back together
                    aug_mod_input = torch.stack([new_reals, new_imags], dim=-1)

                    # Complex --> Real
                    aug_mod_input = aug_mod_input.permute([0, 1, 4, 2, 3])
                    b, c1, c2, i, s = aug_mod_input.shape
                    aug_mod_input = aug_mod_input.reshape([b, c1 * c2, i, s])

                    # Store the augmented input
                    aug_loc_inputs[loc][mod] = aug_mod_input
                    aug_mod_labels.append(1)
                else:
                    aug_loc_inputs[loc][mod] = org_loc_inputs[loc][mod]
                    aug_mod_labels.append(0)

        # Convert aug_mod_labels to a tensor
        aug_mod_labels = torch.tensor(aug_mod_labels, device=self.args.device).float()
        aug_mod_labels = aug_mod_labels.unsqueeze(0).repeat(b, 1)

        return aug_loc_inputs, aug_mod_labels, labels