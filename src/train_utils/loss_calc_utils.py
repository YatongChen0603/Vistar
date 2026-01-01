import torch
import numpy as np

def calc_pretrain_loss(args, default_model, augmenter, loss_func, video_inputs,  time_loc_inputs, text_inputs, idx):
    """Choose the corrent loss function according to the train mode,"""
    loss = calc_cross_modal_loss(args, default_model, augmenter, loss_func, video_inputs, time_loc_inputs, text_inputs, idx)
    return loss

def calc_cross_modal_loss(args, default_model, augmenter, loss_func, video_features, imu_features, text_features, idx):
    if args.learn_framework == "CLIP":
        # !To device
        for loc in args.dataset_config["video"]["location_names"]:
            for mod in args.dataset_config["video"]["modality_names"]:
                video_features[loc][mod] = video_features[loc][mod].to(args.device)
        for loc in args.dataset_config["text"]["location_names"]:
            for mod in args.dataset_config["text"]["modality_names"]:
                text_features[loc][mod] = text_features[loc][mod].to(args.device)

        # !IMU
        aug_imu_features1 = augmenter.forward("random", imu_features)
        aug_imu_features2 = augmenter.forward("random", imu_features)
        out_video_features, out_imu_features1, out_imu_features2, out_text_features = default_model(video_features, aug_imu_features1, text_features, aug_imu_features2)

        loss = loss_func(out_video_features, out_imu_features1, out_imu_features2, out_text_features, idx)
    else:
        raise NotImplementedError(f"Cross modal framwork {args.learn_framework} yet implemented")

    return loss