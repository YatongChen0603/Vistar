import warnings

warnings.simplefilter("ignore", UserWarning)

import logging
import torch
import torch_npu
from torch_npu.contrib import transfer_to_npu

import torch.optim as optim
import torch.nn as nn
import numpy as np

import sys

np.set_printoptions(threshold=sys.maxsize)
torch.set_printoptions(threshold=sys.maxsize)

# train utils
from train_utils.pretrain_retrieval import pretrain_retrieval
from torch.utils.tensorboard import SummaryWriter
from params.train_params import parse_train_params
from input_utils.cross_modal_dataloader import create_dataloader
from train_utils.model_selection import init_cross_mod_backbone_models, init_loss_func


def train(args):
    """The specific function for training."""
    # Init data loaders
    train_dataloader = create_dataloader("train", args, batch_size=args.batch_size, workers=args.workers)
    val_dataloader = create_dataloader("test", args, batch_size=args.batch_size, workers=args.workers)
    test_dataloader = create_dataloader("test", args, batch_size=args.batch_size, workers=args.workers)
    num_batches = len(train_dataloader)

    logging.info(f"{'='*30}Dataloaders loaded{'='*30}")
    logging.info(f"=\tTrain: {len(train_dataloader)}")
    logging.info(f"=\tVal: {len(val_dataloader)}")
    logging.info(f"=\tTest: {len(test_dataloader)}")
    logging.info(f"{'='*70}")

    # Only import augmenter after parse arguments so the device is correct
    from data_augmenter.Augmenter import Augmenter

    # Init the miss modality simulator
    augmenter = Augmenter(args)
    augmenter.to(args.device)
    args.augmenter = augmenter

    # Init the classifier model
    video_backbone, imu_backbone, text_backbone, retrieval_model = init_cross_mod_backbone_models(args)
    args.classifiers = (video_backbone, imu_backbone, text_backbone)
    logging.info(f"=\tClassifier model loaded")

    # Init the Tensorboard summary writer
    tb_writer = SummaryWriter(args.tensorboard_log)
    logging.info(f"=\tTensorboard loaded")

    # define the loss function
    loss_func, retrieval_loss_func = init_loss_func(args)
    logging.info("=\tLoss function defined")

    pretrain_retrieval(
        args,
        video_backbone, imu_backbone, text_backbone,
        retrieval_model,
        augmenter,
        train_dataloader,
        val_dataloader,
        test_dataloader,
        loss_func,
        retrieval_loss_func,
        tb_writer,
        num_batches,
    )



def main_train():
    """The main function of training"""
    args = parse_train_params()
    train(args)


if __name__ == "__main__":
    main_train()
