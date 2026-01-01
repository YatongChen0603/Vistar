import os
import torch
import logging
import torch.nn as nn
import numpy as np

from tqdm import tqdm

# train utils
from train_utils.eval_functions import CLIP_val_and_logging
from train_utils.optimizer import define_optimizer, define_splitted_optimizer
from train_utils.lr_scheduler import define_lr_scheduler
from train_utils.model_selection import init_pretrain_framework
from train_utils.loss_calc_utils import calc_pretrain_loss
from train_utils.eval_functions import rank_calculation, eval_task_metrics

# utils
from general_utils.time_utils import time_sync
from sklearn.neighbors import KNeighborsClassifier

def pretrain_retrieval(
    args,
    backbone_model_video,
    backbone_model_time,
    backbone_model_text,
    retrieval_model,
    augmenter,
    train_dataloader,
    val_dataloader,
    test_dataloader,
    loss_func,
    retrieval_loss_func,
    tb_writer,
    num_batches,
):
    """
    The supervised training function for tbe backbone network,
    used in train of supervised mode or fine-tune of foundation models.
    """
    # Initialize contrastive model
    default_model = init_pretrain_framework(args, [backbone_model_video, backbone_model_time, backbone_model_text])
    # Define the optimizer and learning rate scheduler
    video_params_lr = backbone_model_video.optim_config
    text_params_lr = backbone_model_text.optim_config
    optimizer = define_splitted_optimizer(args, video_params_lr, text_params_lr, backbone_model_time.parameters())
    lr_scheduler = define_lr_scheduler(args, optimizer)

    # Training loop
    logging.info("---------------------------Start Pretraining Classifier-------------------------------")
    start = time_sync()
    best_val_loss = np.inf
    model_names = args.model
    best_weight = os.path.join(args.weight_folder, f"{args.dataset}_{model_names}_{args.stage}_best.pt")
    latest_weight = os.path.join(args.weight_folder, f"{args.dataset}_{model_names}_{args.stage}_latest.pt")
    #profiler = Profiler(output_path='/home/chenyatong/code/FoundationWei/src/profiler_output')
    for epoch in range(args.dataset_config[args.learn_framework]["pretrain_lr_scheduler"]["train_epochs"]):
        if epoch > 0:
            logging.info("-" * 40 + f"Epoch {epoch}" + "-" * 40)

        # set model to train mode
        default_model.train()

        # training loop
        train_loss_list = []

        # Train rank part
        video2imu_r1_list = []
        video2imu_r5_list = []
        video2imu_r10_list = []
        video2imu_r50_list = []
        video2text_r1_list = []
        video2text_r5_list = []
        video2text_r10_list = []
        video2text_r50_list = []
        imu2text_r1_list = []
        imu2text_r5_list = []
        imu2text_r10_list = []
        imu2text_r50_list = []

        similarity_func = nn.CosineSimilarity(dim=-1)

        current_rank_num = 1
        L = max(1, args.test_batch // args.batch_size)
        vid_feature_list = []
        spec_feature_list = []
        text_feature_list = []

        sample_embeddings = []
        labels = []
        for i, (input_list, label, idx) in tqdm(enumerate(train_dataloader), total=len(train_dataloader)):
            # exit()
            # clear the gradients
            optimizer.zero_grad()
            video_inputs, time_loc_inputs, text_inputs = input_list
            # move to target device, FFT, and augmentations
            loss = calc_pretrain_loss(args, default_model, augmenter, loss_func, video_inputs, time_loc_inputs, text_inputs, 0)

            # back propagation
            loss.backward()

            # update
            optimizer.step()
            train_loss_list.append(loss.item())

            # Train rank part
            for loc in args.dataset_config["video"]["location_names"]:
                for mod in args.dataset_config["video"]["modality_names"]:
                    video_inputs[loc][mod] = video_inputs[loc][mod].to(args.device)
            for loc in args.dataset_config["text"]["location_names"]:
                for mod in args.dataset_config["text"]["modality_names"]:
                    text_inputs[loc][mod] = text_inputs[loc][mod].to(args.device)


            aug_time_inputs = augmenter.forward("no", time_loc_inputs)
            aug_time_inputs2 = augmenter.forward("no", time_loc_inputs)
            vid_features, spec_features, _, text_features = default_model(video_inputs, aug_time_inputs, text_inputs, aug_time_inputs2)
            vid_features = vid_features[1]  # [B, D]
            spec_features = spec_features[1]  # [B, D]
            text_features = text_features[1]    # [B, D]

            # KNN Tasks
            knn_estimator = (KNeighborsClassifier(n_neighbors=args.n_neighbors))
            sample_embeddings.append(spec_features.detach().cpu().numpy())
            labels.append(label.detach().cpu().numpy())

            # Retrieval Tasks
            vid_feature_list.append(vid_features)
            spec_feature_list.append(spec_features)
            text_feature_list.append(text_features)
            if current_rank_num % L == 0 or current_rank_num == len(train_dataloader) or len(vid_feature_list)*args.batch_size >= args.test_batch:
                vid_features = torch.cat(vid_feature_list, dim=0)
                spec_features = torch.cat(spec_feature_list, dim=0)
                text_features = torch.cat(text_feature_list, dim=0)
                # If we have more samples than test_batch, truncate
                if spec_features.shape[0] > args.test_batch:
                    vid_features = vid_features[:args.test_batch]
                    spec_features = spec_features[:args.test_batch]
                    text_features = text_features[:args.test_batch]

                # Only calculate ranks if we have at least 2 samples
                if spec_features.shape[0] > 1:
                    # video2imu
                    video2imu_r1, video2imu_r5, video2imu_r10, video2imu_r50, _ = rank_calculation(similarity_func, vid_features, spec_features)
                    video2imu_r1_list.append(video2imu_r1)
                    video2imu_r5_list.append(video2imu_r5)
                    video2imu_r10_list.append(video2imu_r10)
                    video2imu_r50_list.append(video2imu_r50)

                    video2text_r1, video2text_r5, video2text_r10, video2text_r50, _ = rank_calculation(similarity_func, vid_features, text_features)
                    video2text_r1_list.append(video2text_r1)
                    video2text_r5_list.append(video2text_r5)
                    video2text_r10_list.append(video2text_r10)
                    video2text_r50_list.append(video2text_r50)

                    # imu2text
                    imu2text_r1, imu2text_r5, imu2text_r10, imu2text_r50, _ = rank_calculation(similarity_func, spec_features, text_features)
                    imu2text_r1_list.append(imu2text_r1)
                    imu2text_r5_list.append(imu2text_r5)
                    imu2text_r10_list.append(imu2text_r10)
                    imu2text_r50_list.append(imu2text_r50)

                # Reset the feature lists for the next batch
                vid_feature_list = []
                spec_feature_list = []
                text_feature_list = []
            current_rank_num += 1

            # Write train log
            if i % 40 == 0:
                tb_writer.add_scalar("Train/Train loss", loss.item(), epoch * num_batches + i)

        # knn predictions
        sample_embeddings = np.concatenate(sample_embeddings)
        labels = np.concatenate(labels)
        knn_estimator.fit(sample_embeddings, labels)

        train_video2imu_mean_r1 = np.mean(video2imu_r1_list)
        train_video2imu_mean_r5 = np.mean(video2imu_r5_list)
        train_video2imu_mean_r10 = np.mean(video2imu_r10_list)
        train_video2imu_mean_r50 = np.mean(video2imu_r50_list)
        train_video2imu_matrix = [train_video2imu_mean_r1, train_video2imu_mean_r5, train_video2imu_mean_r10, train_video2imu_mean_r50]

        train_video2text_mean_r1 = np.mean(video2text_r1_list)
        train_video2text_mean_r5 = np.mean(video2text_r5_list)
        train_video2text_mean_r10 = np.mean(video2text_r10_list)
        train_video2text_mean_r50 = np.mean(video2text_r50_list)
        train_video2text_matrix = [train_video2text_mean_r1, train_video2text_mean_r5, train_video2text_mean_r10, train_video2text_mean_r50]

        train_imu2text_mean_r1 = np.mean(imu2text_r1_list)
        train_imu2text_mean_r5 = np.mean(imu2text_r5_list)
        train_imu2text_mean_r10 = np.mean(imu2text_r10_list)
        train_imu2text_mean_r50 = np.mean(imu2text_r50_list)
        train_imu2text_matrix = [train_imu2text_mean_r1, train_imu2text_mean_r5, train_imu2text_mean_r10, train_imu2text_mean_r50]

        logging.info(f"Train video2imu r1: {train_video2imu_matrix[0]: .5f}, train video2imu r5: {train_video2imu_matrix[1]: .5f}, train video2imu r10: {train_video2imu_matrix[2]: .5f}, train video2imu r50: {train_video2imu_matrix[3]: .5f}")
        logging.info(f"Train video2text r1: {train_video2text_matrix[0]: .5f}, train video2text r5: {train_video2text_matrix[1]: .5f}, train video2text r10: {train_video2text_matrix[2]: .5f}, train video2text r50: {train_video2text_matrix[3]: .5f}")
        logging.info(f"Train imu2text r1: {train_imu2text_matrix[0]: .5f}, train imu2text r5: {train_imu2text_matrix[1]: .5f}, train imu2text r10: {train_imu2text_matrix[2]: .5f}, train imu2text r50: {train_imu2text_matrix[3]: .5f}")

        tb_writer.add_scalar("Train/Train video2imu r1", train_video2imu_matrix[0], epoch)
        tb_writer.add_scalar("Train/Train video2imu r5", train_video2imu_matrix[1], epoch)
        tb_writer.add_scalar("Train/Train video2imu r10", train_video2imu_matrix[2], epoch)
        tb_writer.add_scalar("Train/Train video2imu r50", train_video2imu_matrix[3], epoch)
        tb_writer.add_scalar("Train/Train video2text r1", train_video2text_matrix[0], epoch)
        tb_writer.add_scalar("Train/Train video2text r5", train_video2text_matrix[1], epoch)
        tb_writer.add_scalar("Train/Train video2text r10", train_video2text_matrix[2], epoch)
        tb_writer.add_scalar("Train/Train video2text r50", train_video2text_matrix[3], epoch)
        tb_writer.add_scalar("Train/Train imu2text r1", train_imu2text_matrix[0], epoch)
        tb_writer.add_scalar("Train/Train imu2text r5", train_imu2text_matrix[1], epoch)
        tb_writer.add_scalar("Train/Train imu2text r10", train_imu2text_matrix[2], epoch)
        tb_writer.add_scalar("Train/Train imu2text r50", train_imu2text_matrix[3], epoch)

        if epoch % 5 == 0:
            # validation and logging
            train_loss = np.mean(train_loss_list)
            logging.info(f"Train loss: {train_loss: .5f}")

            val_acc, val_loss = CLIP_val_and_logging(
                args,
                epoch,
                tb_writer,
                default_model,
                augmenter,
                val_dataloader,
                test_dataloader,
                loss_func,
                train_loss,
                knn_estimator
            )
            # torch.save(backbone, latest_weight)
            torch.save(default_model.state_dict(), latest_weight)

            # Save the best model according to validation result
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                torch.save(default_model.state_dict(), best_weight)

        # Update the learning rate scheduler
        lr_scheduler.step(epoch)
        #profiler.analyse()

    # flush and close the TB writer
    tb_writer.flush()
    tb_writer.close()

    end = time_sync()
    logging.info("------------------------------------------------------------------------")
    logging.info(f"Total processing time: {(end - start): .3f} s")
