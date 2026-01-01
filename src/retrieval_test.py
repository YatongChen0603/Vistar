import os
import warnings

warnings.simplefilter("ignore", UserWarning)

import torch.nn as nn

# utils
from general_utils.time_utils import time_sync
from general_utils.weight_utils import load_model_weight, set_learnable_params_finetune
from train_utils.optimizer import define_splitted_optimizer
from train_utils.lr_scheduler import define_lr_scheduler
from params.test_params import parse_test_params
from input_utils.cross_modal_dataloader import create_dataloader
from train_utils.eval_functions import train_and_eval_CLIP_model
from train_utils.model_selection import init_cross_mod_backbone_models, init_pretrain_framework, init_loss_func


def test(args):
    """The main function for test."""
    # Init data loaders
    if args.cross_dataset == "E2M":
        train_dataloader = create_dataloader("E2MTrain", args, batch_size=args.batch_size, workers=args.workers, use_feature=args.use_feature)
        val_dataloader = create_dataloader("E2MTest", args, batch_size=args.batch_size, workers=args.workers, use_feature=args.use_feature)
    else:
        train_dataloader = create_dataloader("train", args, batch_size=args.batch_size, workers=args.workers, use_feature=args.use_feature)
        val_dataloader = create_dataloader("test", args, batch_size=args.batch_size, workers=0, use_feature=args.use_feature)
    test_dataloader = create_dataloader("test", args, batch_size=args.batch_size, workers=args.workers, use_feature=args.use_feature)
    # Only import augmenter after parse arguments so the device is correct
    from data_augmenter.Augmenter import Augmenter

    # Init the miss modality simulator
    augmenter = Augmenter(args)
    augmenter.to(args.device)
    args.augmenter = augmenter

    # Init the classifier model
    video_backbone, imu_backbone, text_backbone, retrieval_model = init_cross_mod_backbone_models(args)
    # classifier = (video_backbone, imu_backbone, text_backbone)
    default_model = init_pretrain_framework(args, [video_backbone, imu_backbone, text_backbone])
    pretrain_weight = os.path.join(args.weight_folder, f"{args.dataset}_{args.model}_pretrain_best.pt")
    if os.path.exists(pretrain_weight):
        default_model = load_model_weight(default_model, pretrain_weight, load_class_layer=False)
    learnable_params = set_learnable_params_finetune(args, default_model)
    print(f"Learnable parameters: {len(learnable_params)}")
    loss_func, retrieval_loss_func = init_loss_func(args)
    # Set the last linear layer initialized in CLIPModule as learnable
    video_params_lr = video_backbone.optim_config
    text_params_lr = text_backbone.optim_config
    optimizer = define_splitted_optimizer(args, video_params_lr, text_params_lr, imu_backbone.parameters())
    lr_scheduler = define_lr_scheduler(args, optimizer)

    # Train linear layer and eval
    train_and_eval_CLIP_model(
        args, default_model, augmenter, train_dataloader, val_dataloader, loss_func, optimizer, lr_scheduler
    )


def main_test():
    """The main function of training"""
    args = parse_test_params()

    test(args)


if __name__ == "__main__":
    main_test()