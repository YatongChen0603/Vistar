import torch

import logging
import numpy as np
from tqdm import tqdm
import torch.nn as nn
import torch.nn.functional as F
import random
# utils
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, mean_absolute_error
from models.CLIPModules import CLIP
from sklearn.neighbors import KNeighborsClassifier
from train_utils.knn import extract_sample_features
from train_utils.loss_calc_utils import calc_pretrain_loss
# from train_utils.eval_functions import rank_calculation
from input_utils.cross_modal_dataloader import create_dataloader
import json

def eval_task_metrics(args, labels, predictions, regression=False):
    """Evaluate the downstream task metrics."""
    # different acc and f1-score definitions for single-class and multi-class problems
    if regression:
        mae = mean_absolute_error(labels, predictions)
        return [mae]
    else:
        acc_scores = []
        f1_scores = []

        if args.multi_class:
            for i, class_name in enumerate(args.dataset_config["class_names"]):
                acc = accuracy_score(labels[:, i], predictions[:, i])
                f1 = f1_score(labels[:, i], predictions[:, i], zero_division=1)

                if acc <= 1 and f1 <= 1:
                    acc_scores.append(acc)
                    f1_scores.append(f1)

                mean_acc = np.mean(acc_scores)
                mean_f1 = np.mean(f1_scores)
                conf_matrix = []
        else:
            if args.task in {"distance_classification", "speed_classification"}:
                num_classes = args.dataset_config[args.task]["num_classes"]
                mean_acc = 1 - (np.abs(labels-predictions) / np.maximum(labels, (num_classes - 1) - labels))
                mean_acc = np.nan_to_num(mean_acc, nan=1.0)
                mean_acc = mean_acc.mean()
            else:
                mean_acc = accuracy_score(labels, predictions)
            mean_f1 = f1_score(labels, predictions, average="macro", zero_division=1)
            try:
                conf_matrix = confusion_matrix(labels, predictions)
            except:
                conf_matrix = []

        return mean_acc, mean_f1, conf_matrix


def eval_supervised_model(args, classifier, augmenter, dataloader, loss_func):
    """Evaluate the performance on the given dataloader.

    Args:
        model (_type_): _description_
        dataloader (_type_): _description_
    """
    # set both the classifier and augmenter to eval mode
    classifier.eval()

    # iterate over all batches
    num_batches = len(dataloader)
    classifier_loss_list = []
    all_predictions = []
    all_labels = []
    with torch.no_grad():
        for i, (time_loc_inputs, labels, index) in tqdm(enumerate(dataloader), total=num_batches):
            # move to target device, FFT, and augmentations
            # freq_loc_inputs, labels = augmenter.forward("no", time_loc_inputs[1], labels)
            video_features = {}
            imu_features = {}
            text_features = {}
            if not args.no_video:
                for loc in args.dataset_config["video"]["location_names"]:
                    video_features[loc] = {}
                    for mod in args.dataset_config["video"]["modality_names"]:
                    # print(video_features[loc].keys)
                        video_features[loc][mod] = time_loc_inputs[0][loc][mod].to(args.device)
                        # freq_loc_inputs = time_loc_inputs[0].to(args.device)
            for loc in args.dataset_config["location_names"]:
                imu_features[loc] = {}
                for mod in args.dataset_config["modality_names"]:
                    imu_features[loc][mod] = time_loc_inputs[1][loc][mod].to(args.device)
            if not args.no_text:
                for loc in args.dataset_config["text"]["location_names"]:
                    text_features[loc] = {}
                    for mod in args.dataset_config["text"]["modality_names"]:
                        if not args.short_text:
                            text_features[loc][mod] = time_loc_inputs[2][loc][mod].to(args.device)
                        else:
                            for key in time_loc_inputs[2][loc][mod].keys():
                                text_features[loc][mod][key] = time_loc_inputs[2][loc][mod][key].to(args.device)
            labels = labels.to(args.device)
            aug_freq_loc_inputs, labels = augmenter.forward("fixed", imu_features, labels)
            # forward pass
            logits = classifier(aug_freq_loc_inputs)
            classifier_loss_list.append(loss_func(logits, labels).item())

            if "regression" in args.task:
                predictions = logits.squeeze()
            else:
                if args.multi_class:
                    predictions = (logits > 0.5).float()
                else:
                    predictions = logits.argmax(dim=1, keepdim=False)
                    labels = labels.argmax(dim=1, keepdim=False) if labels.dim() > 1 else labels

            # for future computation of acc or F1 score
            saved_predictions = predictions.cpu().numpy()
            saved_labels = labels.cpu().numpy()
            all_predictions.append(saved_predictions)
            all_labels.append(saved_labels)

    # calculate mean loss
    mean_classifier_loss = np.mean(classifier_loss_list)
    all_predictions = np.concatenate(all_predictions, axis=0)
    all_labels = np.concatenate(all_labels, axis=0)

    # calculate the classification metrics
    metrics = eval_task_metrics(args, all_labels, all_predictions, regression=("regression" in args.task))

    return mean_classifier_loss, metrics


def eval_pretrained_model(args, default_model, estimator, augmenter, dataloader, loss_func):
    """Evaluate the downstream task performance with KNN estimator."""
    default_model.eval()

    sample_embeddings = []
    labels = []
    loss_list = []
    with torch.no_grad():
        for time_loc_inputs, label, index in tqdm(dataloader, total=len(dataloader)):
            """Move idx to target device, save label"""
            # index = index.to(args.device)
            label = label.argmax(dim=1, keepdim=False) if label.dim() > 1 else label
            labels.append(label.cpu().numpy())

            """Eval pretrain loss."""
            loss = calc_pretrain_loss(args, default_model, augmenter, loss_func, time_loc_inputs, 0).item()
            loss_list.append(loss)

            """Eval KNN estimator."""
            aug_freq_loc_inputs = augmenter.forward("no", time_loc_inputs)
            feat = extract_sample_features(args, default_model.backbone, aug_freq_loc_inputs)
            sample_embeddings.append(feat.detach().cpu().numpy())

    # knn predictions
    sample_embeddings = np.concatenate(sample_embeddings)
    labels = np.concatenate(labels)
    predictions = torch.Tensor(estimator.predict(sample_embeddings))
    predictions = predictions.argmax(dim=1, keepdim=False) if predictions.dim() > 1 else predictions

    # compute metrics
    mean_loss = np.mean(loss_list)
    metrics = eval_task_metrics(args, labels, predictions, regression=("regression" in args.task))

    return mean_loss, metrics


def eval_predictive_task(args, default_model, augmenter, dataloader):
    """
    Evaluate the proxy predictive task performance during pretraining.
    """
    default_model.eval()

    # iterate over all batches
    num_batches = len(dataloader)
    all_predictions = []
    all_labels = []
    with torch.no_grad():
        for i, (time_loc_inputs, _, _) in tqdm(enumerate(dataloader), total=num_batches):
            # random augmentation with corresponding labels
            aug_freq_loc_inputs, pretrain_labels = augmenter.forward(
                "random",
                time_loc_inputs,
                return_aug_id=True if args.learn_framework == "MTSS" else False,
                return_aug_mods=True if args.learn_framework in {"ModPred", "ModPredFusion"} else False,
            )

            # forward pass
            pretrain_logits = default_model(aug_freq_loc_inputs)

            # get the predictions from the logits
            pretrain_predictions = (
                (nn.Sigmoid()(pretrain_logits) > 0.5).float()
                if args.learn_framework in {"ModPred", "ModPredFusion"}
                else pretrain_logits.argmax(dim=1, keepdim=False)
            )

            # for future computation of acc or F1 score
            saved_predictions = pretrain_predictions.cpu().numpy()
            saved_labels = pretrain_labels.cpu().numpy()
            all_predictions.append(saved_predictions)
            all_labels.append(saved_labels)

    # calculate mean loss
    all_predictions = np.concatenate(all_predictions, axis=0)
    all_labels = np.concatenate(all_labels, axis=0)

    # calculate the classification metrics
    mean_acc, mean_f1, conf_matrix = eval_task_metrics(args, all_labels, all_predictions)

    return mean_acc, mean_f1, conf_matrix


def eval_generative_model(args, model, estimator, augmenter, data_loader, loss_func):
    """Evaluate the performance with KNN estimator."""
    model.eval()

    loss_list = []
    with torch.no_grad():
        for time_loc_inputs, label, index in tqdm(data_loader, total=len(data_loader)):
            """Eval contrastive loss."""
            aug_freq_loc_inputs_1 = augmenter.forward("random", time_loc_inputs)
            decoded_x, padded_x, masks = model(aug_freq_loc_inputs_1)

            # forward pass
            loss = loss_func(padded_x, decoded_x, masks).item()
            loss_list.append(loss)

    mean_loss = np.mean(loss_list)

    return mean_loss, -1, -1, None


def val_and_logging(
    args,
    epoch,
    tb_writer,
    model,
    augmenter,
    val_loader,
    test_loader,
    loss_func,
    train_loss,
    tensorboard_logging=True,
    estimator=None,
):
    """Validation and logging function.

    Args:
        tb_writer (_type_): _description_
        classifier (_type_): _description_
        miss_simulator (_type_): _description_
        val_dataloader (_type_): _description_
        classifier_dataloader (_type_): _description_
        classifier_loss_func (_type_): _description_
    """
    if args.train_mode in {"contrastive", "predictive", "generative"} and args.stage == "pretrain":
        logging.info(f"Train {args.train_mode} loss: {train_loss: .5f} \n")
    else:
        logging.info(f"Training loss: {train_loss: .5f} \n")

    if args.train_mode == "supervised" or args.stage == "finetune" or args.stage == "supervised":
        """Supervised training or fine-tuning"""
        val_loss, val_metrics = eval_supervised_model(args, model, augmenter, val_loader, loss_func)
        test_loss, test_metrics = eval_supervised_model(args, model, augmenter, test_loader, loss_func)
    else:
        """Predictive pretrain task"""
        if args.train_mode == "predictive":
            val_pretrain_acc, val_pretrain_f1, val_pretrain_conf_matrix = eval_predictive_task(
                args, model, augmenter, val_loader
            )
            logging.info(f"Val pretrain acc: {val_pretrain_acc: .5f}, val pretrain f1: {val_pretrain_f1: .5f}")
            logging.info(f"Val pretrain confusion matrix:\n {val_pretrain_conf_matrix} \n")
            test_pretrain_acc, test_pretrain_f1, test_pretrain_conf_matrix = eval_predictive_task(
                args, model, augmenter, test_loader
            )
            logging.info(f"Test pretrain acc: {test_pretrain_acc: .5f}, test pretrain f1: {test_pretrain_f1: .5f}")
            logging.info(f"Test pretrain confusion matrix:\n {test_pretrain_conf_matrix} \n")

            if tensorboard_logging:
                tb_writer.add_scalar("Evaluation/Pretrain Test accuracy", test_pretrain_acc, epoch)
                tb_writer.add_scalar("Evaluation/Pretrain Test F1 score", test_pretrain_f1, epoch)

        """All self-supervised pre-training tasks"""
        val_loss, val_metrics = eval_pretrained_model(args, model, estimator, augmenter, val_loader, loss_func)
        test_loss, test_metrics = eval_pretrained_model(args, model, estimator, augmenter, test_loader, loss_func)

    if "regression" in args.task:
        logging.info(f"Val loss: {val_loss: .5f}, val mae: {val_metrics[0]: .5f}")
        logging.info(f"Test loss: {test_loss: .5f}, test mae: {test_metrics[0]: .5f}")
    else:
        logging.info(f"Val loss: {val_loss: .5f}")
        logging.info(f"Val acc: {val_metrics[0]: .5f}, val f1: {val_metrics[1]: .5f}")
        logging.info(f"Val confusion matrix:\n {val_metrics[2]} \n")
        logging.info(f"Test loss: {test_loss: .5f}")
        logging.info(f"Test acc: {test_metrics[0]: .5f}, test f1: {test_metrics[1]: .5f}")
        logging.info(f"Test confusion matrix:\n {test_metrics[2]} \n")

    # write tensorboard train log
    if tensorboard_logging:
        tb_writer.add_scalar("Validation/Val loss", val_loss, epoch)
        tb_writer.add_scalar("Evaluation/Test loss", test_loss, epoch)
        if "regression" in args.task:
            tb_writer.add_scalar("Validation/Val mae", val_metrics[0], epoch)
            tb_writer.add_scalar("Evaluation/Test mae", test_metrics[0], epoch)
        else:
            tb_writer.add_scalar("Validation/Val accuracy", val_metrics[0], epoch)
            tb_writer.add_scalar("Validation/Val F1 score", val_metrics[1], epoch)
            tb_writer.add_scalar("Evaluation/Test accuracy", test_metrics[0], epoch)
            tb_writer.add_scalar("Evaluation/Test F1 score", test_metrics[1], epoch)


    return val_metrics[0], val_loss

import numpy as np


import json
import numpy as np
from pathlib import Path

import numpy as np
import json
from typing import List, Dict, Tuple

def rank_calculation_ragsave(args, similarity_func, source_features, target_features, txt_paths):
    """
    计算匹配排名指标，并返回每个样本的Rank-1匹配情况和整体准确率，同时生成包含真实路径和top10匹配路径及相似度的JSON文件
    修改后版本：排除query自身作为候选（对角线元素）

    Args:
        similarity_func: 相似度计算函数
        source_features: 源特征矩阵 [N, D]
        target_features: 目标特征矩阵 [N, D]
        txt_paths: 每个样本对应的真实文本路径列表 [N]

    Returns:
        r1, r5, r10, r50: Rank-1/5/10/50 准确率
        top5_sim_values: 每个样本的前5个相似度值(保留4位小数)
        sample_rank1_results: 每个样本的Rank-1匹配情况列表 (True/False)
        correct_indices: Rank-1正确匹配的样本索引列表
        match_results: 包含真实路径和top10匹配路径及相似度(保留4位小数)的字典
    """
    sim_matrix = similarity_func(source_features.unsqueeze(1),
                                target_features.unsqueeze(0)).detach().cpu().numpy()

    # 将对角线元素设为负无穷，排除自身匹配
    np.fill_diagonal(sim_matrix, -np.inf)

    ranks = np.zeros(source_features.shape[0])
    top5_sim_values = []
    sample_rank1_results = []
    correct_indices = []
    match_results = {}

    for idx in range(source_features.shape[0]):
        indx = np.argsort(sim_matrix[idx])[::-1]  # 降序排列
        rank = np.where(indx == idx)[0][0] if idx in indx else len(indx)
        ranks[idx] = rank

        # 对top5相似度值保留4位小数并转换为Python float
        top5_sims = [round(float(sim), 4) for sim in sim_matrix[idx][indx[:5]]]
        top5_sim_values.append(top5_sims)

        # 记录当前样本的Rank-1匹配结果
        is_correct = (rank < 1)
        sample_rank1_results.append(is_correct)

        if is_correct:
            correct_indices.append(idx)

        # 获取真实路径、top10匹配路径和对应的相似度
        true_path = txt_paths[idx]
        top10_indices = indx[:10]
        top10_paths = [txt_paths[i] for i in top10_indices]
        top10_sims = [round(float(sim_matrix[idx][i]), 4) for i in top10_indices]

        # 合并路径和相似度到一个list中
        match_entry = top10_paths + top10_sims
        match_results[true_path] = match_entry

    # 计算各项指标
    r1 = 100.0 * len(correct_indices) / len(ranks)
    r5 = 100.0 * len(np.where(ranks < 5)[0]) / len(ranks)
    r10 = 100.0 * len(np.where(ranks < 10)[0]) / len(ranks)
    r50 = 100.0 * len(np.where(ranks < 50)[0]) / len(ranks)

    # 将匹配结果保存到JSON文件
    output_json = f"/home/chenyatong/code/ragresults/{args.model}_{args.dataset}_match_results_{args.rag_model}_{args.tag}.json"
    with open(output_json, 'a+') as f:
        json.dump(match_results, f, indent=4)

    print(f"匹配结果已保存到 {output_json}")

    return r1, r5, r10, r50, top5_sim_values


def rank_calculation(similarity_func, source_features, target_features):
    """
    计算匹配排名指标，并返回每个样本的Rank-1匹配情况和整体准确率

    Args:
        similarity_func: 相似度计算函数
        source_features: 源特征矩阵 [N, D]
        target_features: 目标特征矩阵 [N, D]

    Returns:
        r1, r5, r10, r50: Rank-1/5/10/50 准确率
        top5_sim_values: 每个样本的前5个相似度值
        sample_rank1_results: 每个样本的Rank-1匹配情况列表 (True/False)
        correct_indices: Rank-1正确匹配的样本索引列表
        incorrect_matches: 未正确匹配的样本及其Rank-1到Rank-5匹配到的错误样本索引
    """
    sim_matrix = similarity_func(source_features.unsqueeze(1),
                                target_features.unsqueeze(0)).detach().cpu().numpy()

    ranks = np.zeros(source_features.shape[0])
    top5_sim_values = []
    sample_rank1_results = []  # 存储每个样本的Rank-1匹配结果
    correct_indices = []      # 存储Rank-1正确匹配的样本索引
    incorrect_matches = {}    # 存储未正确匹配的样本及其Rank-1到Rank-5匹配到的错误样本索引

    for idx in range(source_features.shape[0]):
        indx = np.argsort(sim_matrix[idx])[::-1]  # 降序排列
        rank = np.where(indx == idx)[0][0]
        ranks[idx] = rank
        top5_sim_values.append(sim_matrix[idx][indx[:5]])

        # 记录当前样本的Rank-1匹配结果
        is_correct = (rank < 1)
        sample_rank1_results.append(is_correct)

        if is_correct:
            correct_indices.append(idx)
        else:
            # 记录未正确匹配的样本及其Rank-1到Rank-50匹配到的错误样本索引
            incorrect_matches[idx] = indx[:50]  # 存储前10个匹配索引

    # 计算各项指标
    r1 = 100.0 * len(correct_indices) / len(ranks)
    r5 = 100.0 * len(np.where(ranks < 5)[0]) / len(ranks)
    r10 = 100.0 * len(np.where(ranks < 10)[0]) / len(ranks)
    r50 = 100.0 * len(np.where(ranks < 50)[0]) / len(ranks)

    # 打印每个样本的Rank-1匹配情况
    # print("\n样本Rank-1匹配详情:")
    # for idx, result in enumerate(sample_rank1_results):
    #     print(f"样本 {idx}: {'匹配成功' if result else '匹配失败'} (Rank: {ranks[idx]+1})")

    # print(f"\n整体Rank-1准确率: {r1:.2f}%")
    # print(f"整体Rank-5准确率: {r5:.2f}%")
    # print(f"整体Rank-10准确率: {r10:.2f}%")
    # print(f"正确匹配的样本索引: {correct_indices}")

    # 打印未正确匹配的样本及其Rank-1到Rank-5匹配到的错误样本
    # print("\n未正确匹配的样本及其Rank-1到Rank-5匹配到的错误样本:")
    # for incorrect_idx, matched_indices in incorrect_matches.items():
    #     print(f"样本 {incorrect_idx} → 匹配到: {matched_indices}")
    # output_path = "/home/chenyatong/code/FoundationWei/src/ego4d_rank50_batch512_results.txt"
    # with open(output_path, 'a+', encoding='utf-8') as f:
    #     f.write("样本Rank-1匹配详情:\n")
    #     for idx, result in enumerate(sample_rank1_results):
    #         f.write(f"样本 {idx}: {'匹配成功' if result else '匹配失败'} (Rank: {ranks[idx]+1})\n")

    #     f.write(f"\n整体Rank-1准确率: {r1:.2f}%\n")
    #     f.write(f"整体Rank-5准确率: {r5:.2f}%\n")
    #     f.write(f"整体Rank-10准确率: {r10:.2f}%\n")
    #     f.write(f"正确匹配的样本索引: {correct_indices}\n")

    #     f.write("\n未正确匹配的样本及其Rank-1到Rank-50匹配到的错误样本:\n")
    #     for incorrect_idx, matched_indices in incorrect_matches.items():
    #         f.write(f"样本 {incorrect_idx} → 匹配到: {matched_indices}\n")

    # print(f"结果已保存至: {output_path}")
    return r1, r5, r10, r50, top5_sim_values

def batch_rank_calculation(similarity_func, source_features, target_features, batch_size=512):
    """
    完全在GPU上分批计算相似度矩阵并计算排名指标

    Args:
        similarity_func: 相似度计算函数 (应返回GPU上的张量)
        source_features: 源特征 (N x D) [应在GPU上]
        target_features: 目标特征 (M x D) [应在GPU上]
        batch_size: 每批处理的大小

    Returns:
        r1, r5, r10 召回率
    """
    device = source_features.device
    num_source = source_features.shape[0]
    num_target = target_features.shape[0]
    ranks = torch.zeros(num_source, device='cpu')  # 只在最后收集结果到CPU

    # 确保输入在GPU上
    source_features = source_features.to(device)
    target_features = target_features.to(device)

    # 分批处理源特征
    for src_start in range(0, num_source, batch_size):
        src_end = min(src_start + batch_size, num_source)
        src_batch = source_features[src_start:src_end]

        # 初始化当前批次的相似度矩阵 (保持在GPU上)
        sim_matrix = torch.zeros((src_batch.shape[0], num_target), device=device)

        # 分批处理目标特征
        for tgt_start in range(0, num_target, batch_size):
            tgt_end = min(tgt_start + batch_size, num_target)
            tgt_batch = target_features[tgt_start:tgt_end]

            # 计算当前批次的相似度 (完全在GPU上)
            batch_sim = similarity_func(
                src_batch.unsqueeze(1),  # (B1, 1, D)
                tgt_batch.unsqueeze(0)   # (1, B2, D)
            )  # 结果形状 (B1, B2)

            sim_matrix[:, tgt_start:tgt_end] = batch_sim

        # 在GPU上计算排名
        _, indices = torch.sort(sim_matrix, dim=1, descending=True)
        current_ranks = torch.where(indices == torch.arange(src_start, src_end, device=device).unsqueeze(1))[1]

        # 只将排名结果移动到CPU
        ranks[src_start:src_end] = current_ranks.cpu()

    # 计算召回率 (在CPU上)
    ranks_np = ranks.numpy()
    r1 = 100.0 * len(np.where(ranks_np < 1)[0]) / len(ranks_np)
    r5 = 100.0 * len(np.where(ranks_np < 5)[0]) / len(ranks_np)
    r10 = 100.0 * len(np.where(ranks_np < 10)[0]) / len(ranks_np)

    return r1, r5, r10

def eval_pretrained_CLIP(args, default_model, augmenter, dataloader, loss_func, knn_estimator):
    """
    For CLIP only
    """

    default_model.eval()

    loss_list = []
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
    imuvideo2text1_r1_list = []
    imuvideo2text1_r5_list = []
    imuvideo2text1_r10_list = []
    imuvideo2text1_r50_list = []
    imuvideo2text3_r1_list = []
    imuvideo2text3_r5_list = []
    imuvideo2text3_r10_list = []
    imuvideo2text3_r50_list = []
    imuvideo2text5_r1_list = []
    imuvideo2text5_r5_list = []
    imuvideo2text5_r10_list = []
    imuvideo2text5_r50_list = []
    imuvideo2text7_r1_list = []
    imuvideo2text7_r5_list = []
    imuvideo2text7_r10_list = []
    imuvideo2text7_r50_list = []
    imuvideo2text9_r1_list = []
    imuvideo2text9_r5_list = []
    imuvideo2text9_r10_list = []
    imuvideo2text9_r50_list = []
    sample_embeddings = []
    labels = []

    similarity_func = nn.CosineSimilarity(dim=-1)
    with torch.no_grad():
        i = 1
        L = max(1, args.test_batch // args.batch_size)
        vid_feature_list = []
        spec_feature_list = []
        text_feature_list = []
        fused_features1_list = []
        fused_features3_list = []
        fused_features5_list = []
        fused_features7_list = []
        fused_features9_list = []
        for inputs, label, index in tqdm(dataloader, total=len(dataloader)):
            """Move idx to target device"""
            video_inputs, time_loc_inputs, text_inputs = inputs
            # index = index.to(args.device)
            """Eval pretrain loss."""
            loss = calc_pretrain_loss(args, default_model, augmenter, loss_func, video_inputs, time_loc_inputs, text_inputs, 0).item()
            loss_list.append(loss)
            """Compute embedding for retrieval"""
            if not args.no_video:
                for loc in args.dataset_config["video"]["location_names"]:
                    for mod in args.dataset_config["video"]["modality_names"]:
                        video_inputs[loc][mod] = video_inputs[loc][mod].to(args.device)
            if not args.no_text:
                for loc in args.dataset_config["text"]["location_names"]:
                    for mod in args.dataset_config["text"]["modality_names"]:
                        if not args.short_text:
                            text_inputs[loc][mod] = text_inputs[loc][mod].to(args.device)
                        else:
                            for key in text_inputs[loc][mod].keys():
                                text_inputs[loc][mod][key] = text_inputs[loc][mod][key].to(args.device)
            if args.model in {"TransformerV4", "Chronos"}:
                aug_time_inputs = augmenter.forward("no", time_loc_inputs)
                aug_time_inputs2 = augmenter.forward("no", time_loc_inputs)
            elif args.model == "UniMTS":
                aug_time_inputs = augmenter.forward("no", time_loc_inputs)
                aug_time_inputs = aug_time_inputs["chest"]["imu"].unsqueeze(-1).to(args.device)
                vid_features, spec_features, _, text_features = default_model(video_inputs, aug_time_inputs, text_inputs)
            elif args.model == "Transformer":
                aug_time_inputs1 = augmenter.forward("no", time_loc_inputs)
                aug_time_inputs2 = augmenter.forward("no", time_loc_inputs)
            elif args.model in {"RNN", "ImageBind", "NLS"}:
                aug_time_inputs = time_loc_inputs["chest"]["imu"].to(args.device)
                vid_features, spec_features, _, text_features = default_model(video_inputs, aug_time_inputs, text_inputs)
            if args.model in {"TransformerV4", "Chronos"}:
                vid_features, spec_features, _, text_features = default_model(video_inputs, aug_time_inputs, text_inputs, aug_time_inputs2)
            elif args.model == "Transformer":
                vid_features, (spec_features, _), _, text_features = default_model(video_inputs, aug_time_inputs1, text_inputs, aug_time_inputs2)
            if args.model in {"TransformerV4", "Transformer", "Chronos"}:
                spec_features = spec_features[1]  # [B, D]
            spec_feature_list.append(spec_features)
            if not args.no_video:
                vid_features = vid_features[1]  # [B, D]
                vid_feature_list.append(vid_features)
                fused_features1 = 0.1*vid_features + 0.9*spec_features
                fused_features1_list.append(fused_features1)
                fused_features3 = 0.3*vid_features + 0.7*spec_features
                fused_features3_list.append(fused_features3)
                fused_features5 = 0.5*vid_features + 0.5*spec_features
                fused_features5_list.append(fused_features5)
                fused_features7 = 0.7*vid_features + 0.3*spec_features
                fused_features7_list.append(fused_features7)
                fused_features9 = 0.9*vid_features + 0.1*spec_features
                fused_features9_list.append(fused_features9)
            if not args.no_text:
                text_features = text_features[1]    # [B, D]
                text_feature_list.append(text_features)

            # KNN
            sample_embeddings.append(spec_features.detach().cpu().numpy())
            labels.append(label.detach().cpu().numpy())


            if not args.full_retrieval:
                if i % L == 0 or i == len(dataloader) or len(spec_feature_list)*args.batch_size >= args.test_batch:
                    if not args.no_video:
                        vid_features = torch.cat(vid_feature_list, dim=0)
                    spec_features = torch.cat(spec_feature_list, dim=0)
                    if not args.no_text:
                        text_features = torch.cat(text_feature_list, dim=0)
                    vid_feature_list = []
                    spec_feature_list = []
                    text_feature_list = []
                    fused_features1_list = []
                    fused_features3_list = []
                    fused_features5_list = []
                    fused_features7_list = []
                    fused_features9_list = []

                    if spec_features.shape[0] > args.test_batch:
                        spec_features = spec_features[:args.test_batch]
                        if not args.no_video:
                            vid_features = vid_features[:args.test_batch]
                            fused_features1 = fused_features1[:args.test_batch]
                            fused_features3 = fused_features3[:args.test_batch]
                            fused_features5 = fused_features5[:args.test_batch]
                            fused_features7 = fused_features7[:args.test_batch]
                            fused_features9 = fused_features9[:args.test_batch]
                        if not args.no_text:
                            text_features = text_features[:args.test_batch]

                    # video2imu
                    if spec_features.shape[0] > 1:
                        if not args.no_video:
                            video2imu_r1, video2imu_r5, video2imu_r10, video2imu_r50, video2imu_top5 = rank_calculation(similarity_func, vid_features, spec_features)
                            video2imu_r1_list.append(video2imu_r1)
                            video2imu_r5_list.append(video2imu_r5)
                            video2imu_r10_list.append(video2imu_r10)
                            video2imu_r50_list.append(video2imu_r50)

                            # 打印video2imu的前5个样本的前5个最大相似度值
                            # print("\nVideo to IMU top5 similarity values:")
                            # logging.info("\nVideo to IMU top5 similarity values:")
                            # for sample_idx in range(min(1, len(video2imu_top5))):  # 只打印前5个样本
                            #     logging.info(f"Sample {sample_idx}: {video2imu_top5[sample_idx]}")
                                # print(f"Sample {sample_idx}: {video2imu_top5[sample_idx]}")
                        if not args.no_text:

                            if not args.no_video:
                                # video2text
                                video2text_r1, video2text_r5, video2text_r10, video2text_r50, video2text_top5 = rank_calculation(similarity_func, vid_features, text_features)
                                video2text_r1_list.append(video2text_r1)
                                video2text_r5_list.append(video2text_r5)
                                video2text_r10_list.append(video2text_r10)
                                video2text_r50_list.append(video2text_r50)
                                # logging.info("\nVideo to Text top5 similarity values:")
                                # # print("\nVideo to Text top5 similarity values:")
                                # for sample_idx in range(min(1, len(video2text_top5))):
                                #     logging.info(f"Sample {sample_idx}: {video2text_top5[sample_idx]}")
                                    # print(f"Sample {sample_idx}: {video2text_top5[sample_idx]}")
                                imuvideo2text1_r1, imuvideo2text1_r5, imuvideo2text1_r10, imuvideo2text1_r50, imuvideo2text1_top5 = rank_calculation(similarity_func, fused_features1, text_features)
                                imuvideo2text1_r1_list.append(imuvideo2text1_r1)
                                imuvideo2text1_r5_list.append(imuvideo2text1_r5)
                                imuvideo2text1_r10_list.append(imuvideo2text1_r10)
                                imuvideo2text1_r50_list.append(imuvideo2text1_r50)

                                imuvideo2text3_r1, imuvideo2text3_r5, imuvideo2text3_r10, imuvideo2text3_r50, imuvideo2text3_top5 = rank_calculation(similarity_func, fused_features3, text_features)
                                imuvideo2text3_r1_list.append(imuvideo2text3_r1)
                                imuvideo2text3_r5_list.append(imuvideo2text3_r5)
                                imuvideo2text3_r10_list.append(imuvideo2text3_r10)
                                imuvideo2text3_r50_list.append(imuvideo2text3_r50)

                                imuvideo2text5_r1, imuvideo2text5_r5, imuvideo2text5_r10, imuvideo2text5_r50, imuvideo2text5_top5 = rank_calculation(similarity_func, fused_features5, text_features)
                                imuvideo2text5_r1_list.append(imuvideo2text5_r1)
                                imuvideo2text5_r5_list.append(imuvideo2text5_r5)
                                imuvideo2text5_r10_list.append(imuvideo2text5_r10)
                                imuvideo2text5_r50_list.append(imuvideo2text5_r50)

                                imuvideo2text7_r1, imuvideo2text7_r5, imuvideo2text7_r10, imuvideo2text7_r50, imuvideo2text7_top5 = rank_calculation(similarity_func, fused_features7, text_features)
                                imuvideo2text7_r1_list.append(imuvideo2text7_r1)
                                imuvideo2text7_r5_list.append(imuvideo2text7_r5)
                                imuvideo2text7_r10_list.append(imuvideo2text7_r10)
                                imuvideo2text7_r50_list.append(imuvideo2text7_r50)

                                imu2video2text9_r1, imu2video2text9_r5, imu2video2text9_r10, imu2video2text9_r50, imu2video2text9_top5 = rank_calculation(similarity_func, fused_features9, text_features)
                                imuvideo2text9_r1_list.append(imu2video2text9_r1)
                                imuvideo2text9_r5_list.append(imu2video2text9_r5)
                                imuvideo2text9_r10_list.append(imu2video2text9_r10)
                                imuvideo2text9_r50_list.append(imu2video2text9_r50)

                            # imu2text
                            imu2text_r1, imu2text_r5, imu2text_r10, imu2text_r50, imu2text_top5 = rank_calculation(similarity_func, spec_features, text_features)
                            imu2text_r1_list.append(imu2text_r1)
                            imu2text_r5_list.append(imu2text_r5)
                            imu2text_r10_list.append(imu2text_r10)
                            imu2text_r50_list.append(imu2text_r50)
                            # logging.info("\nIMU to Text top5 similarity values:")
                            # # print("\nIMU to Text top5 similarity values:")
                            # for sample_idx in range(min(5, len(imu2text_top5))):
                            #     logging.info(f"Sample {sample_idx}: {imu2text_top5[sample_idx]}")
                                # print(f"Sample {sample_idx}: {imu2text_top5[sample_idx]}")
            i += 1
        mean_loss = np.mean(loss_list)

        # knn predictions
        sample_embeddings = np.concatenate(sample_embeddings)
        labels = np.concatenate(labels)

        predictions = torch.Tensor(knn_estimator.predict(sample_embeddings))
        predictions = predictions.argmax(dim=1, keepdim=False) if predictions.dim() > 1 else predictions

        # compute metrics
        mean_loss = np.mean(loss_list)
        cls_metrics = eval_task_metrics(args, labels, predictions, regression=("regression" in args.task))

        if args.full_retrieval:
            if not args.no_video:
                vid_features = torch.cat(vid_feature_list, dim=0)
            spec_features = torch.cat(spec_feature_list, dim=0)
            if not args.no_text:
                text_features = torch.cat(text_feature_list, dim=0)
            vid_feature_list = []
            spec_feature_list = []
            text_feature_list = []
            if not args.no_video:
                # video2imu
                video2imu_r1, video2imu_r5, video2imu_r10 = batch_rank_calculation(similarity_func, vid_features, spec_features)
                video2imu_r1_list.append(video2imu_r1)
                video2imu_r5_list.append(video2imu_r5)
                video2imu_r10_list.append(video2imu_r10)
            if not args.no_text:
                # video2text
                if not args.no_video:
                    video2text_r1, video2text_r5, video2text_r10 = batch_rank_calculation(similarity_func, vid_features, text_features)
                    video2text_r1_list.append(video2text_r1)
                    video2text_r5_list.append(video2text_r5)
                    video2text_r10_list.append(video2text_r10)

                # imu2text
                imu2text_r1, imu2text_r5, imu2text_r10 = batch_rank_calculation(similarity_func, spec_features, text_features)
                imu2text_r1_list.append(imu2text_r1)
                imu2text_r5_list.append(imu2text_r5)
                imu2text_r10_list.append(imu2text_r10)

    video2imu_mean_r1 = np.mean(video2imu_r1_list)
    video2imu_mean_r5 = np.mean(video2imu_r5_list)
    video2imu_mean_r10 = np.mean(video2imu_r10_list)
    video2imu_mean_r50 = np.mean(video2imu_r50_list)
    video2imu_matrix = [video2imu_mean_r1, video2imu_mean_r5, video2imu_mean_r10, video2imu_mean_r50]

    video2text_mean_r1 = np.mean(video2text_r1_list)
    video2text_mean_r5 = np.mean(video2text_r5_list)
    video2text_mean_r10 = np.mean(video2text_r10_list)
    video2text_mean_r50 = np.mean(video2text_r50_list)
    video2text_matrix = [video2text_mean_r1, video2text_mean_r5, video2text_mean_r10, video2text_mean_r50]

    imu2text_mean_r1 = np.mean(imu2text_r1_list)
    imu2text_mean_r5 = np.mean(imu2text_r5_list)
    imu2text_mean_r10 = np.mean(imu2text_r10_list)
    imu2text_mean_r50 = np.mean(imu2text_r50_list)
    imu2text_matrix = [imu2text_mean_r1, imu2text_mean_r5, imu2text_mean_r10, imu2text_mean_r50]

    imuvideo2text1_mean_r1 = np.mean(imuvideo2text1_r1_list)
    imuvideo2text1_mean_r5 = np.mean(imuvideo2text1_r5_list)
    imuvideo2text1_mean_r10 = np.mean(imuvideo2text1_r10_list)
    imuvideo2text1_mean_r50 = np.mean(imuvideo2text1_r50_list)
    imuvideo2text1_matrix = [imuvideo2text1_mean_r1, imuvideo2text1_mean_r5, imuvideo2text1_mean_r10, imuvideo2text1_mean_r50]

    imuvideo2text3_mean_r1 = np.mean(imuvideo2text3_r1_list)
    imuvideo2text3_mean_r5 = np.mean(imuvideo2text3_r5_list)
    imuvideo2text3_mean_r10 = np.mean(imuvideo2text3_r10_list)
    imuvideo2text3_mean_r50 = np.mean(imuvideo2text3_r50_list)
    imuvideo2text3_matrix = [imuvideo2text3_mean_r1, imuvideo2text3_mean_r5, imuvideo2text3_mean_r10, imuvideo2text3_mean_r50]

    imuvideo2text5_mean_r1 = np.mean(imuvideo2text5_r1_list)
    imuvideo2text5_mean_r5 = np.mean(imuvideo2text5_r5_list)
    imuvideo2text5_mean_r10 = np.mean(imuvideo2text5_r10_list)
    imuvideo2text5_mean_r50 = np.mean(imuvideo2text5_r50_list)
    imuvideo2text5_matrix = [imuvideo2text5_mean_r1, imuvideo2text5_mean_r5, imuvideo2text5_mean_r10, imuvideo2text5_mean_r50]

    imuvideo2text7_mean_r1 = np.mean(imuvideo2text7_r1_list)
    imuvideo2text7_mean_r5 = np.mean(imuvideo2text7_r5_list)
    imuvideo2text7_mean_r10 = np.mean(imuvideo2text7_r10_list)
    imuvideo2text7_mean_r50 = np.mean(imuvideo2text7_r50_list)
    imuvideo2text7_matrix = [imuvideo2text7_mean_r1, imuvideo2text7_mean_r5, imuvideo2text7_mean_r10, imuvideo2text7_mean_r50]

    imuvideo2text9_mean_r1 = np.mean(imuvideo2text9_r1_list)
    imuvideo2text9_mean_r5 = np.mean(imuvideo2text9_r5_list)
    imuvideo2text9_mean_r10 = np.mean(imuvideo2text9_r10_list)
    imuvideo2text9_mean_r50 = np.mean(imuvideo2text9_r50_list)
    imuvideo2text9_matrix = [imuvideo2text9_mean_r1, imuvideo2text9_mean_r5, imuvideo2text9_mean_r10, imuvideo2text9_mean_r50]

    return mean_loss, video2imu_matrix, video2text_matrix, imu2text_matrix, imuvideo2text1_matrix, imuvideo2text3_matrix, imuvideo2text5_matrix, imuvideo2text7_matrix, imuvideo2text9_matrix, cls_metrics



def CLIP_val_and_logging(
    args,
    epoch,
    tb_writer,
    model,
    augmenter,
    val_loader,
    test_loader,
    loss_func,
    train_loss,
    knn_estimator,
    tensorboard_logging=True,
):
    """
    For CLIP only, we init another val/test dataloader with bigger batch size for retrieval
    """
    logging.info(f"Training {args.train_mode} loss: {train_loss: .5f} \n")

    # create retrieval dataloader
    #train_retrieval_dataloader = create_dataloader("train", args, batch_size=256, workers=args.workers, use_feature=args.use_feature)
    # val_retrieval_dataloader = create_dataloader("test", args, batch_size=args.test_batch, workers=args.workers, use_feature=args.use_feature)
    #test_retrieval_dataloader = create_dataloader("test", args, batch_size=256, workers=args.workers, use_feature=args.use_feature)

    # train_loss, train_video2imu_matrix, train_video2text_matrix, train_imu2text_matrix = eval_pretrained_CLIP(args, model, augmenter, train_loader, train_retrieval_dataloader, loss_func)
    val_loss, val_video2imu_matrix, val_video2text_matrix, val_imu2text_matrix, val_imuvideo2text1_matrix, val_imuvideo2text3_matrix, val_imuvideo2text5_matrix, val_imuvideo2text7_matrix, val_imuvideo2text9_matrix, val_cls_matrix = eval_pretrained_CLIP(args, model, augmenter, val_loader, loss_func, knn_estimator)
    # test_loss, test_video2imu_matrix, test_video2text_matrix, test_imu2text_matrix = eval_pretrained_CLIP(args, model, augmenter, test_loader, test_retrieval_dataloader, loss_func)

    # logging.info(f"Train loss: {train_loss: .5f}")
    # logging.info(f"Train video2imu r1: {train_video2imu_matrix[0]: .5f}, train video2imu r5: {train_video2imu_matrix[1]: .5f}")
    # logging.info(f"Train video2text r1: {train_video2text_matrix[0]: .5f}, train video2text r5: {train_video2text_matrix[1]: .5f}")
    # logging.info(f"Train imu2text r1: {train_imu2text_matrix[0]: .5f}, train imu2text r5: {train_imu2text_matrix[1]: .5f}")


    logging.info(f"Val loss: {val_loss: .5f}")
    logging.info(f"Val video2imu r1: {val_video2imu_matrix[0]: .5f}, val video2imu r5: {val_video2imu_matrix[1]: .5f}, val video2imu r10: {val_video2imu_matrix[2]: .5f}, val video2imu r50: {val_video2imu_matrix[3]: .5f}")
    logging.info(f"Val video2text r1: {val_video2text_matrix[0]: .5f}, val video2text r5: {val_video2text_matrix[1]: .5f}, val video2text r10: {val_video2text_matrix[2]: .5f}, val video2text r50: {val_video2text_matrix[3]: .5f}")
    logging.info(f"Val imu2text r1: {val_imu2text_matrix[0]: .5f}, val imu2text r5: {val_imu2text_matrix[1]: .5f}, val imu2text r10: {val_imu2text_matrix[2]: .5f}, val imu2text r50: {val_imu2text_matrix[3]: .5f}")
    logging.info(f"Val imuvideo2text1 r1: {val_imuvideo2text1_matrix[0]: .5f}, val imuvideo2text1 r5: {val_imuvideo2text1_matrix[1]: .5f}, val imuvideo2text1 r10: {val_imuvideo2text1_matrix[2]: .5f}, val imuvideo2text1 r50: {val_imuvideo2text1_matrix[3]: .5f}")
    logging.info(f"Val imuvideo2text3 r1: {val_imuvideo2text3_matrix[0]: .5f}, val imuvideo2text3 r5: {val_imuvideo2text3_matrix[1]: .5f}, val imuvideo2text3 r10: {val_imuvideo2text3_matrix[2]: .5f}, val imuvideo2text3 r50: {val_imuvideo2text3_matrix[3]: .5f}")
    logging.info(f"Val imuvideo2text5 r1: {val_imuvideo2text5_matrix[0]: .5f}, val imuvideo2text5 r5: {val_imuvideo2text5_matrix[1]: .5f}, val imuvideo2text5 r10: {val_imuvideo2text5_matrix[2]: .5f}, val imuvideo2text5 r50: {val_imuvideo2text5_matrix[3]: .5f}")
    logging.info(f"Val imuvideo2text7 r1: {val_imuvideo2text7_matrix[0]: .5f}, val imuvideo2text7 r5: {val_imuvideo2text7_matrix[1]: .5f}, val imuvideo2text7 r10: {val_imuvideo2text7_matrix[2]: .5f}, val imuvideo2text7 r50: {val_imuvideo2text7_matrix[3]: .5f}")
    logging.info(f"Val imuvideo2text9 r1: {val_imuvideo2text9_matrix[0]: .5f}, val imuvideo2text9 r5: {val_imuvideo2text9_matrix[1]: .5f}, val imuvideo2text9 r10: {val_imuvideo2text9_matrix[2]: .5f}, val imuvideo2text9 r50: {val_imuvideo2text9_matrix[3]: .5f}")
    logging.info(f"Val acc: {val_cls_matrix[0]: .5f}, val f1: {val_cls_matrix[1]: .5f}")
    logging.info(f"Val confusion matrix:\n {val_cls_matrix[2]} \n")
    # logging.info(f"Test loss: {test_loss: .5f}")
    # logging.info(f"Test r1: {test_metrics[0]: .5f}, test r5: {test_metrics[1]: .5f}")

    # write tensorboard train log
    if tensorboard_logging:
        # tb_writer.add_scalar("Train/Train loss", train_loss, epoch)
        tb_writer.add_scalar("Validation/Val loss", val_loss, epoch)
        # tb_writer.add_scalar("Evaluation/Test loss", test_loss, epoch)
        # tb_writer.add_scalar("Train/Train video2imu r1", train_video2imu_matrix[0], epoch)
        # tb_writer.add_scalar("Train/Train video2imu r5", train_video2imu_matrix[1], epoch)
        # tb_writer.add_scalar("Train/Train video2text r1", train_video2text_matrix[0], epoch)
        # tb_writer.add_scalar("Train/Train video2text r5", train_video2text_matrix[1], epoch)
        # tb_writer.add_scalar("Train/Train imu2text r1", train_imu2text_matrix[0], epoch)
        # tb_writer.add_scalar("Train/Train imu2text r5", train_imu2text_matrix[1], epoch)

        tb_writer.add_scalar("Validation/Val video2imu r1", val_video2imu_matrix[0], epoch)
        tb_writer.add_scalar("Validation/Val video2imu r5", val_video2imu_matrix[1], epoch)
        tb_writer.add_scalar("Validation/Val video2imu r10", val_video2imu_matrix[2], epoch)
        tb_writer.add_scalar("Validation/Val video2imu r50", val_video2imu_matrix[3], epoch)
        tb_writer.add_scalar("Validation/Val video2text r1", val_video2text_matrix[0], epoch)
        tb_writer.add_scalar("Validation/Val video2text r5", val_video2text_matrix[1], epoch)
        tb_writer.add_scalar("Validation/Val video2text r10", val_video2text_matrix[2], epoch)
        tb_writer.add_scalar("Validation/Val video2text r50", val_video2text_matrix[3], epoch)
        tb_writer.add_scalar("Validation/Val imu2text r1", val_imu2text_matrix[0], epoch)
        tb_writer.add_scalar("Validation/Val imu2text r5", val_imu2text_matrix[1], epoch)
        tb_writer.add_scalar("Validation/Val imu2text r10", val_imu2text_matrix[2], epoch)
        tb_writer.add_scalar("Validation/Val imu2text r50", val_imu2text_matrix[3], epoch)
        tb_writer.add_scalar("Validation/Val imuvideo2text1 r1", val_imuvideo2text1_matrix[0], epoch)
        tb_writer.add_scalar("Validation/Val imuvideo2text1 r5", val_imuvideo2text1_matrix[1], epoch)
        tb_writer.add_scalar("Validation/Val imuvideo2text1 r10", val_imuvideo2text1_matrix[2], epoch)
        tb_writer.add_scalar("Validation/Val imuvideo2text1 r50", val_imuvideo2text1_matrix[3], epoch)
        tb_writer.add_scalar("Validation/Val imuvideo2text3 r1", val_imuvideo2text3_matrix[0], epoch)
        tb_writer.add_scalar("Validation/Val imuvideo2text3 r5", val_imuvideo2text3_matrix[1], epoch)
        tb_writer.add_scalar("Validation/Val imuvideo2text3 r10", val_imuvideo2text3_matrix[2], epoch)
        tb_writer.add_scalar("Validation/Val imuvideo2text3 r50", val_imuvideo2text3_matrix[3], epoch)
        tb_writer.add_scalar("Validation/Val imuvideo2text5 r1", val_imuvideo2text5_matrix[0], epoch)
        tb_writer.add_scalar("Validation/Val imuvideo2text5 r5", val_imuvideo2text5_matrix[1], epoch)
        tb_writer.add_scalar("Validation/Val imuvideo2text5 r10", val_imuvideo2text5_matrix[2], epoch)
        tb_writer.add_scalar("Validation/Val imuvideo2text5 r50", val_imuvideo2text5_matrix[3], epoch)
        tb_writer.add_scalar("Validation/Val imuvideo2text7 r1", val_imuvideo2text7_matrix[0], epoch)
        tb_writer.add_scalar("Validation/Val imuvideo2text7 r5", val_imuvideo2text7_matrix[1], epoch)
        tb_writer.add_scalar("Validation/Val imuvideo2text7 r10", val_imuvideo2text7_matrix[2], epoch)
        tb_writer.add_scalar("Validation/Val imuvideo2text7 r50", val_imuvideo2text7_matrix[3], epoch)
        tb_writer.add_scalar("Validation/Val imuvideo2text9 r1", val_imuvideo2text9_matrix[0], epoch)
        tb_writer.add_scalar("Validation/Val imuvideo2text9 r5", val_imuvideo2text9_matrix[1], epoch)
        tb_writer.add_scalar("Validation/Val imuvideo2text9 r10", val_imuvideo2text9_matrix[2], epoch)
        tb_writer.add_scalar("Validation/Val imuvideo2text9 r50", val_imuvideo2text9_matrix[3], epoch)
        tb_writer.add_scalar("Validation/Val accuracy", val_cls_matrix[0], epoch)
        tb_writer.add_scalar("Validation/Val F1 score", val_cls_matrix[1], epoch)
        # tb_writer.add_scalar("Evaluation/Test r1", test_metrics[0], epoch)
        # tb_writer.add_scalar("Evaluation/Test r5", test_metrics[1], epoch)

    return None, val_loss


def train_and_eval_CLIP_model(args, default_model, augmenter, train_dataloader, dataloader, loss_func, optimizer, lr_scheduler):
    """
    Train the final linear layer in CLIP
    For CLIP retrieval test only
    """
    print("---------------------------Start Training Linear Layer-------------------------------")
    if args.cross_dataset == "E2M":
        for epoch in range(10):
            if epoch > 0:
                print("-" * 40 + f"Epoch {epoch}" + "-" * 40)

            # set model to train mode
            default_model.train()

            # training loop
            train_loss_list = []


            for inputs, label_id, imu_paths in tqdm(train_dataloader, total=len(train_dataloader)):
                # clear the gradients
                optimizer.zero_grad()
                """Move idx to target device"""
                video_inputs, time_loc_inputs, text_inputs = inputs
                # output_path = "/home/chenyatong/code/FoundationWei/src/ego4d_rank50_batch512_results.txt"
                # # index = index.to(args.device)
                # with open(output_path, 'a+', encoding='utf-8') as f:
                #     for i in range(0, len(imu_paths)):
                #         f.write(f"样本 {i}: {imu_paths[i]}\n")
                #         f.write(f"标签ID: {label_id[i]}\n")
                    # print(i, imu_paths[i])
                    # print(label_id[i])
                """Eval pretrain loss."""
                loss = calc_pretrain_loss(args, default_model, augmenter, loss_func, video_inputs, time_loc_inputs, text_inputs, 0)
                # back propagation
                loss.backward()

                # update
                optimizer.step()
                train_loss_list.append(loss.item())
            # Print train loss
            print(np.mean(train_loss_list))

            lr_scheduler.step(epoch)


    # After training completed, evaluate retrieval performance and print
    default_model.eval()

    loss_list = []
    video2imu_r1_list = []
    video2imu_r5_list = []
    video2imu_r10_list = []
    video2imu_r50_list = []
    video2text_r1_list = []
    video2text_r5_list = []
    video2text_r10_list = []
    video2text_r50_list = []
    imuvideo2text1_r1_list = []
    imuvideo2text1_r5_list = []
    imuvideo2text1_r10_list = []
    imuvideo2text1_r50_list = []
    imuvideo2text3_r1_list = []
    imuvideo2text3_r5_list = []
    imuvideo2text3_r10_list = []
    imuvideo2text3_r50_list = []
    imuvideo2text5_r1_list = []
    imuvideo2text5_r5_list = []
    imuvideo2text5_r10_list = []
    imuvideo2text5_r50_list = []
    imuvideo2text7_r1_list = []
    imuvideo2text7_r5_list = []
    imuvideo2text7_r10_list = []
    imuvideo2text7_r50_list = []
    imuvideo2text9_r1_list = []
    imuvideo2text9_r5_list = []
    imuvideo2text9_r10_list = []
    imuvideo2text9_r50_list = []
    imu2text_r1_list = []
    imu2text_r5_list = []
    imu2text_r10_list = []
    imu2text_r50_list = []
    text2imu_r1_list = []
    text2imu_r5_list = []
    text2imu_r10_list = []
    text2imu_r50_list = []

    similarity_func = nn.CosineSimilarity(dim=-1)
    with torch.no_grad():
        i = 1
        L = max(1, args.test_batch // args.batch_size)
        vid_feature_list = []
        spec_feature_list = []
        text_feature_list = []
        fused_features1_list = []
        fused_features3_list = []
        fused_features5_list = []
        fused_features7_list = []
        fused_features9_list = []
        for inputs, label_id, imu_paths in tqdm(dataloader, total=len(dataloader)):
            """Move idx to target device"""
            video_inputs, time_loc_inputs, text_inputs = inputs
            # output_path = "/home/chenyatong/code/FoundationWei/src/ego4d_rank50_batch512_results.txt"
            # # index = index.to(args.device)
            # with open(output_path, 'a+', encoding='utf-8') as f:
            #     for i in range(0, len(imu_paths)):
            #         f.write(f"样本 {i}: {imu_paths[i]}\n")
            #         f.write(f"标签ID: {label_id[i]}\n")
                # print(i, imu_paths[i])
                # print(label_id[i])
            """Eval pretrain loss."""
            loss = calc_pretrain_loss(args, default_model, augmenter, loss_func, video_inputs, time_loc_inputs, text_inputs, 0).item()
            loss_list.append(loss)
            """Compute embedding for retrieval"""
            if not args.no_video:
                for loc in args.dataset_config["video"]["location_names"]:
                    for mod in args.dataset_config["video"]["modality_names"]:
                        video_inputs[loc][mod] = video_inputs[loc][mod].to(args.device)
            if not args.no_text:
                for loc in args.dataset_config["text"]["location_names"]:
                    for mod in args.dataset_config["text"]["modality_names"]:
                        if not args.short_text:
                            text_inputs[loc][mod] = text_inputs[loc][mod].to(args.device)
                        else:
                            for key in text_inputs[loc][mod].keys():
                                text_inputs[loc][mod][key] = text_inputs[loc][mod][key].to(args.device)
            if args.model in {"TransformerV4", "Chronos"}:
                aug_time_inputs1 = augmenter.forward("no", time_loc_inputs)
                aug_time_inputs2 = augmenter.forward("no", time_loc_inputs)
            elif args.model == "Transformer":
                aug_time_inputs1 = augmenter.forward("no", time_loc_inputs)
                aug_time_inputs2 = augmenter.forward("no", time_loc_inputs)
            elif args.model in {"RNN", "ImageBind", "NLS"}:
                aug_time_inputs = time_loc_inputs["chest"]["imu"].to(args.device)
                vid_features, spec_features, _, text_features = default_model(video_inputs, aug_time_inputs, text_inputs)
            elif args.model == "UniMTS":
                aug_time_inputs = augmenter.forward("no", time_loc_inputs)
                aug_time_inputs = aug_time_inputs["chest"]["imu"].unsqueeze(-1).to(args.device)
                vid_features, spec_features, _, text_features = default_model(video_inputs, aug_time_inputs, text_inputs)
            if args.model in {"TransformerV4", "Chronos"}:
                vid_features, spec_features, _, text_features = default_model(video_inputs, aug_time_inputs1, text_inputs, aug_time_inputs2)
            elif args.model == "Transformer":
                vid_features, (spec_features, _), _, text_features = default_model(video_inputs, aug_time_inputs1, text_inputs, aug_time_inputs2)
            if args.model in {"TransformerV4", "Chronos", "Transformer"}:
                spec_features = spec_features[1]  # [B, D]
            spec_feature_list.append(spec_features)
            if not args.no_video:
                vid_features = vid_features[1]  # [B, D]
                vid_feature_list.append(vid_features)
                fused_features1 = 0.1*vid_features + 0.9*spec_features
                fused_features1_list.append(fused_features1)
                fused_features3 = 0.3*vid_features + 0.7*spec_features
                fused_features3_list.append(fused_features3)
                fused_features5 = 0.5*vid_features + 0.5*spec_features
                fused_features5_list.append(fused_features5)
                fused_features7 = 0.7*vid_features + 0.3*spec_features
                fused_features7_list.append(fused_features7)
                fused_features9 = 0.9*vid_features + 0.1*spec_features
                fused_features9_list.append(fused_features9)
            if not args.no_text:
                text_features = text_features[1]    # [B, D]
                text_feature_list.append(text_features)
            if not args.full_retrieval:
                if i % L == 0 or i == len(dataloader) or len(spec_feature_list)*args.batch_size >= args.test_batch:
                    if not args.no_video:
                        vid_features = torch.cat(vid_feature_list, dim=0)
                    spec_features = torch.cat(spec_feature_list, dim=0)
                    if not args.no_text:
                        text_features = torch.cat(text_feature_list, dim=0)
                    vid_feature_list = []
                    spec_feature_list = []
                    text_feature_list = []
                    fused_features1_list = []
                    fused_features3_list = []
                    fused_features5_list = []
                    fused_features7_list = []
                    fused_features9_list = []

                    if spec_features.shape[0] > args.test_batch:
                        spec_features = spec_features[:args.test_batch]
                        if not args.no_video:
                            vid_features = vid_features[:args.test_batch]
                            fused_features1 = fused_features1[:args.test_batch]
                            fused_features3 = fused_features3[:args.test_batch]
                            fused_features5 = fused_features5[:args.test_batch]
                            fused_features7 = fused_features7[:args.test_batch]
                            fused_features9 = fused_features9[:args.test_batch]
                        if not args.no_text:
                            text_features = text_features[:args.test_batch]

                    # video2imu
                    if spec_features.shape[0] > 1:
                    # video2imu
                        if not args.no_video:
                            video2imu_r1, video2imu_r5, video2imu_r10, video2imu_r50, video2imu_top5 = rank_calculation(similarity_func, vid_features, spec_features)
                            video2imu_r1_list.append(video2imu_r1)
                            video2imu_r5_list.append(video2imu_r5)
                            video2imu_r10_list.append(video2imu_r10)
                            video2imu_r50_list.append(video2imu_r50)

                        # 打印video2imu的前5个样本的前5个最大相似度值
                        # print("\nVideo to IMU top5 similarity values:")
                        # logging.info("\nVideo to IMU top5 similarity values:")
                        # for sample_idx in range(min(5, len(video2imu_top5))):  # 只打印前5个样本
                        #     logging.info(f"Sample {sample_idx}: {video2imu_top5[sample_idx]}")
                            # print(f"Sample {sample_idx}: {video2imu_top5[sample_idx]}")
                        if not args.no_text:
                            # video2text
                            if not args.no_video:
                                video2text_r1, video2text_r5, video2text_r10, video2text_r50, video2text_top5 = rank_calculation(similarity_func, vid_features, text_features)
                                video2text_r1_list.append(video2text_r1)
                                video2text_r5_list.append(video2text_r5)
                                video2text_r10_list.append(video2text_r10)
                                video2text_r50_list.append(video2text_r50)

                                # (imu+video)2text
                                # fused_features = 0.5*(vid_features + spec_features)
                                imuvideo2text1_r1, imuvideo2text1_r5, imuvideo2text1_r10, imuvideo2text1_r50, imuvideo2text1_top5 = rank_calculation(similarity_func, fused_features1, text_features)
                                imuvideo2text1_r1_list.append(imuvideo2text1_r1)
                                imuvideo2text1_r5_list.append(imuvideo2text1_r5)
                                imuvideo2text1_r10_list.append(imuvideo2text1_r10)
                                imuvideo2text1_r50_list.append(imuvideo2text1_r50)

                                imuvideo2text3_r1, imuvideo2text3_r5, imuvideo2text3_r10, imuvideo2text3_r50, imuvideo2text3_top5 = rank_calculation(similarity_func, fused_features3, text_features)
                                imuvideo2text3_r1_list.append(imuvideo2text3_r1)
                                imuvideo2text3_r5_list.append(imuvideo2text3_r5)
                                imuvideo2text3_r10_list.append(imuvideo2text3_r10)
                                imuvideo2text3_r50_list.append(imuvideo2text3_r50)

                                imuvideo2text5_r1, imuvideo2text5_r5, imuvideo2text5_r10, imuvideo2text5_r50, imuvideo2text5_top5 = rank_calculation(similarity_func, fused_features5, text_features)
                                imuvideo2text5_r1_list.append(imuvideo2text5_r1)
                                imuvideo2text5_r5_list.append(imuvideo2text5_r5)
                                imuvideo2text5_r10_list.append(imuvideo2text5_r10)
                                imuvideo2text5_r50_list.append(imuvideo2text5_r50)

                                imuvideo2text7_r1, imuvideo2text7_r5, imuvideo2text7_r10, imuvideo2text7_r50, imuvideo2text7_top5 = rank_calculation(similarity_func, fused_features7, text_features)
                                imuvideo2text7_r1_list.append(imuvideo2text7_r1)
                                imuvideo2text7_r5_list.append(imuvideo2text7_r5)
                                imuvideo2text7_r10_list.append(imuvideo2text7_r10)
                                imuvideo2text7_r50_list.append(imuvideo2text7_r50)

                                imu2video2text9_r1, imu2video2text9_r5, imu2video2text9_r10, imu2video2text9_r50, imu2video2text9_top5 = rank_calculation(similarity_func, fused_features9, text_features)
                                imuvideo2text9_r1_list.append(imu2video2text9_r1)
                                imuvideo2text9_r5_list.append(imu2video2text9_r5)
                                imuvideo2text9_r10_list.append(imu2video2text9_r10)
                                imuvideo2text9_r50_list.append(imu2video2text9_r50)
                            # logging.info("\nVideo to Text top5 similarity values:")
                            # # print("\nVideo to Text top5 similarity values:")
                            # for sample_idx in range(min(5, len(video2text_top5))):
                            #     logging.info(f"Sample {sample_idx}: {video2text_top5[sample_idx]}")
                                # print(f"Sample {sample_idx}: {video2text_top5[sample_idx]}")

                            # imu2text
                            imu2text_r1, imu2text_r5, imu2text_r10, imu2text_r50, imu2text_top5 = rank_calculation(similarity_func, spec_features, text_features)
                            imu2text_r1_list.append(imu2text_r1)
                            imu2text_r5_list.append(imu2text_r5)
                            imu2text_r10_list.append(imu2text_r10)
                            imu2text_r50_list.append(imu2text_r50)

                            text2imu_r1, text2imu_r5, text2imu_r10, text2imu_r50, text2imu_top5 = rank_calculation(similarity_func, text_features, spec_features)
                            text2imu_r1_list.append(text2imu_r1)
                            text2imu_r5_list.append(text2imu_r5)
                            text2imu_r10_list.append(text2imu_r10)
                            text2imu_r50_list.append(text2imu_r50)
                            # logging.info("\nIMU to Text top5 similarity values:")
                            # # print("\nIMU to Text top5 similarity values:")
                            # for sample_idx in range(min(5, len(imu2text_top5))):
                            #     logging.info(f"Sample {sample_idx}: {imu2text_top5[sample_idx]}")
                                # print(f"Sample {sample_idx}: {imu2text_top5[sample_idx]}")
            i += 1
        mean_loss = np.mean(loss_list)
        if args.full_retrieval:
            if not args.no_video:
                vid_features = torch.cat(vid_feature_list, dim=0)
            spec_features = torch.cat(spec_feature_list, dim=0)
            if not args.no_text:
                text_features = torch.cat(text_feature_list, dim=0)
            vid_feature_list = []
            spec_feature_list = []
            text_feature_list = []

            # video2imu
            if not args.no_video:
                video2imu_r1, video2imu_r5, video2imu_r10 = batch_rank_calculation(similarity_func, vid_features, spec_features)
                video2imu_r1_list.append(video2imu_r1)
                video2imu_r5_list.append(video2imu_r5)
                video2imu_r10_list.append(video2imu_r10)
            if not args.no_text:
                # video2text
                if not args.no_video:
                    video2text_r1, video2text_r5, video2text_r10 = batch_rank_calculation(similarity_func, vid_features, text_features)
                    video2text_r1_list.append(video2text_r1)
                    video2text_r5_list.append(video2text_r5)
                    video2text_r10_list.append(video2text_r10)

                # imu2text
                imu2text_r1, imu2text_r5, imu2text_r10 = batch_rank_calculation(similarity_func, spec_features, text_features)
                imu2text_r1_list.append(imu2text_r1)
                imu2text_r5_list.append(imu2text_r5)
                imu2text_r10_list.append(imu2text_r10)

    video2imu_mean_r1 = np.mean(video2imu_r1_list)
    video2imu_mean_r5 = np.mean(video2imu_r5_list)
    video2imu_mean_r10 = np.mean(video2imu_r10_list)
    video2imu_mean_r50 = np.mean(video2imu_r50_list)
    video2imu_matrix = [video2imu_mean_r1, video2imu_mean_r5, video2imu_mean_r10, video2imu_mean_r50]

    video2text_mean_r1 = np.mean(video2text_r1_list)
    video2text_mean_r5 = np.mean(video2text_r5_list)
    video2text_mean_r10 = np.mean(video2text_r10_list)
    video2text_mean_r50 = np.mean(video2text_r50_list)
    video2text_matrix = [video2text_mean_r1, video2text_mean_r5, video2text_mean_r10, video2text_mean_r50]

    imu2text_mean_r1 = np.mean(imu2text_r1_list)
    imu2text_mean_r5 = np.mean(imu2text_r5_list)
    imu2text_mean_r10 = np.mean(imu2text_r10_list)
    imu2text_mean_r50 = np.mean(imu2text_r50_list)
    imu2text_matrix = [imu2text_mean_r1, imu2text_mean_r5, imu2text_mean_r10, imu2text_mean_r50]

    text2imu_mean_r1 = np.mean(text2imu_r1_list)
    text2imu_mean_r5 = np.mean(text2imu_r5_list)
    text2imu_mean_r10 = np.mean(text2imu_r10_list)
    text2imu_mean_r50 = np.mean(text2imu_r50_list)
    text2imu_matrix = [text2imu_mean_r1, text2imu_mean_r5, text2imu_mean_r10, text2imu_mean_r50]

    imuvideo2text1_mean_r1 = np.mean(imuvideo2text1_r1_list)
    imuvideo2text1_mean_r5 = np.mean(imuvideo2text1_r5_list)
    imuvideo2text1_mean_r10 = np.mean(imuvideo2text1_r10_list)
    imuvideo2text1_mean_r50 = np.mean(imuvideo2text1_r50_list)
    imuvideo2text1_matrix = [imuvideo2text1_mean_r1, imuvideo2text1_mean_r5, imuvideo2text1_mean_r10, imuvideo2text1_mean_r50]

    imuvideo2text3_mean_r1 = np.mean(imuvideo2text3_r1_list)
    imuvideo2text3_mean_r5 = np.mean(imuvideo2text3_r5_list)
    imuvideo2text3_mean_r10 = np.mean(imuvideo2text3_r10_list)
    imuvideo2text3_mean_r50 = np.mean(imuvideo2text3_r50_list)
    imuvideo2text3_matrix = [imuvideo2text3_mean_r1, imuvideo2text3_mean_r5, imuvideo2text3_mean_r10, imuvideo2text3_mean_r50]

    imuvideo2text5_mean_r1 = np.mean(imuvideo2text5_r1_list)
    imuvideo2text5_mean_r5 = np.mean(imuvideo2text5_r5_list)
    imuvideo2text5_mean_r10 = np.mean(imuvideo2text5_r10_list)
    imuvideo2text5_mean_r50 = np.mean(imuvideo2text5_r50_list)
    imuvideo2text5_matrix = [imuvideo2text5_mean_r1, imuvideo2text5_mean_r5, imuvideo2text5_mean_r10, imuvideo2text5_mean_r50]

    imuvideo2text7_mean_r1 = np.mean(imuvideo2text7_r1_list)
    imuvideo2text7_mean_r5 = np.mean(imuvideo2text7_r5_list)
    imuvideo2text7_mean_r10 = np.mean(imuvideo2text7_r10_list)
    imuvideo2text7_mean_r50 = np.mean(imuvideo2text7_r50_list)
    imuvideo2text7_matrix = [imuvideo2text7_mean_r1, imuvideo2text7_mean_r5, imuvideo2text7_mean_r10, imuvideo2text7_mean_r50]

    imuvideo2text9_mean_r1 = np.mean(imuvideo2text9_r1_list)
    imuvideo2text9_mean_r5 = np.mean(imuvideo2text9_r5_list)
    imuvideo2text9_mean_r10 = np.mean(imuvideo2text9_r10_list)
    imuvideo2text9_mean_r50 = np.mean(imuvideo2text9_r50_list)
    imuvideo2text9_matrix = [imuvideo2text9_mean_r1, imuvideo2text9_mean_r5, imuvideo2text9_mean_r10, imuvideo2text9_mean_r50]

    print(f"final video -> imu r1: {video2imu_mean_r1: .5f}, r5: {video2imu_mean_r5: .5f}, r10: {video2imu_mean_r10: .5f}, r50: {video2imu_mean_r50: .5f}")
    print(f"final video -> text r1: {video2text_mean_r1: .5f}, r5: {video2text_mean_r5: .5f}, r10: {video2text_mean_r10: .5f}, r50: {video2text_mean_r50: .5f}")
    print(f"final imu -> text r1: {imu2text_mean_r1: .5f}, r5: {imu2text_mean_r5: .5f}, r10: {imu2text_mean_r10: .5f}, r50: {imu2text_mean_r50: .5f}")
    print(f"final text -> imu r1: {text2imu_mean_r1: .5f}, r5: {text2imu_mean_r5: .5f}, r10: {text2imu_mean_r10: .5f}, r50: {text2imu_mean_r50: .5f}")
    print(f"final (imu+1video) -> text r1: {imuvideo2text1_mean_r1: .5f}, r5: {imuvideo2text1_mean_r5: .5f}, r10: {imuvideo2text1_mean_r10: .5f}, r50: {imuvideo2text1_mean_r50: .5f}")
    print(f"final (imu+3video) -> text r1: {imuvideo2text3_mean_r1: .5f}, r5: {imuvideo2text3_mean_r5: .5f}, r10: {imuvideo2text3_mean_r10: .5f}, r50: {imuvideo2text3_mean_r50: .5f}")
    print(f"final (imu+5video) -> text r1: {imuvideo2text5_mean_r1: .5f}, r5: {imuvideo2text5_mean_r5: .5f}, r10: {imuvideo2text5_mean_r10: .5f}, r50: {imuvideo2text5_mean_r50: .5f}")
    print(f"final (imu+7video) -> text r1: {imuvideo2text7_mean_r1: .5f}, r5: {imuvideo2text7_mean_r5: .5f}, r10: {imuvideo2text7_mean_r10: .5f}, r50: {imuvideo2text7_mean_r50: .5f}")
    print(f"final (imu+9video) -> text r1: {imuvideo2text9_mean_r1: .5f}, r5: {imuvideo2text9_mean_r5: .5f}, r10: {imuvideo2text9_mean_r10: .5f}, r50: {imuvideo2text9_mean_r50: .5f}")

    return




def zeroshot_CLIP_model(args, default_model, augmenter, dataloader, loss_func):
    """
    Train the final linear layer in CLIP
    For CLIP retrieval test only
    """
    print("---------------------------Start Training Linear Layer-------------------------------")

    # After training completed, evaluate retrieval performance and print
    default_model.eval()
    # label_features = torch.load("/home/chenyatong/code/ego4d_data/ego4d_labels.pth", mmap=True, map_location="cpu")
    if args.dataset == "Ego4d":
        label_features = torch.load("/home/chenyatong/code/ego4d_data/ego4d_labels.pth", mmap=True, map_location="cpu")
    elif args.dataset == "MM2021":
        if args.task == "cross_modal_retrieval":
            label_features = torch.load("/home/chenyatong/code/MM2021/mm2021_labels.pth", mmap=True, map_location="cpu")
        elif args.task == "subject_classification":
            label_features = torch.load("/home/chenyatong/code/MM2021/mm2021_users.pth", mmap=True, map_location="cpu")
        elif args.task == "scene_classification":
            label_features = torch.load("/home/chenyatong/code/MM2021/mm2021_scenes.pth", mmap=True, map_location="cpu")
    elif args.dataset == "Egoexo4d":
        label_features = torch.load("/home/chenyatong/code/ego-exo4D/egoexo4d_labels.pth", mmap=True, map_location="cpu")
    label_features = label_features.to(args.device)
    #print(label_features)

    if args.temporal == "temp":
        label_features = default_model.text_backbone.temp_layer["chest"]["temp"](label_features).mean(dim=1)
    elif args.temporal == "cls":
        label_features = default_model.text_backbone.mlp_layer["chest"]["cls"](label_features).mean(dim=1)
    label_normalized = F.normalize(default_model.text_projector(label_features), p=2, dim=1)
    # print(label_normalized)
    # label_normalized = F.normalize(label_features.to(args.device), p=2, dim=1)
    # print("label_features device:", label_features.device)
    # print("temp_layer device:", next(default_model.text_backbone.temp_layer["chest"]["temp"].parameters()).device)
    # print("text_projector device:", next(default_model.text_projector.parameters()).device)
    loss_list = []
    all_predictions = []
    all_labels = []
    with torch.no_grad():
        for inputs, labels, imu_paths in tqdm(dataloader, total=len(dataloader)):
            """Move idx to target device"""
            video_inputs, time_loc_inputs, text_inputs = inputs
            # index = index.to(args.device)
            labels = torch.tensor(labels, dtype=torch.long)
            labels = labels.to(args.device)
            # print(f"labels device: {labels.device}")
            """Compute embedding for retrieval"""
            if not args.no_video:
                for loc in args.dataset_config["video"]["location_names"]:
                    for mod in args.dataset_config["video"]["modality_names"]:
                        video_inputs[loc][mod] = video_inputs[loc][mod].to(args.device)
            if not args.no_text:
                for loc in args.dataset_config["text"]["location_names"]:
                    for mod in args.dataset_config["text"]["modality_names"]:
                        if not args.short_text:
                            text_inputs[loc][mod] = text_inputs[loc][mod].to(args.device)
                        else:
                            for key in text_inputs[loc][mod].keys():
                                text_inputs[loc][mod][key] = text_inputs[loc][mod][key].to(args.device)
            if args.model in {"TransformerV4", "Chronos"}:
                aug_time_inputs = augmenter.forward("no", time_loc_inputs)
                aug_time_inputs2 = augmenter.forward("no", time_loc_inputs)
            elif args.model == "Transformer":
                aug_time_inputs1 = augmenter.forward("no", time_loc_inputs)
                aug_time_inputs2 = augmenter.forward("no", time_loc_inputs)
            elif args.model in {"RNN", "ImageBind", "NLS"}:
                aug_time_inputs = time_loc_inputs["chest"]["imu"].to(args.device)
                vid_features, spec_features, _, text_features = default_model(video_inputs, aug_time_inputs, text_inputs)
            elif args.model == "UniMTS":
                aug_time_inputs = augmenter.forward("no", time_loc_inputs)
                aug_time_inputs = aug_time_inputs["chest"]["imu"].unsqueeze(-1).to(args.device)
                vid_features, spec_features, _, text_features = default_model(video_inputs, aug_time_inputs, text_inputs)
            if args.model in {"TransformerV4", "Chronos"}:
                vid_features, spec_features, _, text_features = default_model(video_inputs, aug_time_inputs, text_inputs, aug_time_inputs2)
            elif args.model == "Transformer":
                vid_features, (spec_features, _), _, text_features = default_model(video_inputs, aug_time_inputs1, text_inputs, aug_time_inputs2)
            if args.model in {"TransformerV4", "Chronos", "Transformer"}:
                spec_features = spec_features[1]  # [B, D]
            if not args.no_video:
                vid_features = vid_features[1]  # [B, D]
            if not args.no_text:
                text_features = text_features[1]    # [B, D]

            # Compute cosine similarity between each sample and label features
            # [B, sample_dim] x [sample_dim, num_classes] => [B, num_classes]
            logits = torch.matmul(spec_features, label_normalized.t())
            # print
            loss = loss_func(logits, labels)
            loss_list.append(loss)

            predictions = logits.argmax(dim=1, keepdim=False)
            # print(predictions)
            # print(labels)
            # for future computation of acc or F1 score
            saved_predictions = predictions.cpu().numpy()
            all_predictions.append(saved_predictions)
            saved_labels = labels.cpu().numpy()
            all_labels.append(saved_labels)
        # calculate mean loss
        #mean_classifier_loss = np.mean(loss_list)
        with torch.no_grad():
            all_predictions = np.concatenate(all_predictions, axis=0)
            #all_predictions_target_mod = np.concatenate(all_predictions_target_mod, axis=0)
            all_labels = np.concatenate(all_labels, axis=0)

            # calculate the classification metrics
            metrics = eval_task_metrics(args, all_labels, all_predictions, regression=("regression" in args.task))

            # logging.info(f"Val loss: {mean_classifier_loss: .5f}")
            logging.info(f"Val acc: {metrics[0]: .5f}, val f1: {metrics[1]: .5f}")
            logging.info(f"Val confusion matrix:\n {metrics[2]} \n")
            print(f"Val acc: {metrics[0]: .5f}, val f1: {metrics[1]: .5f}")
            print(f"Val confusion matrix:\n {metrics[2]} \n")
    return


def fewshot_CLIP_model(args, default_model, augmenter, train_dataloader, dataloader, loss_func, optimizer, lr_scheduler):
    """
    Train the final linear layer in CLIP
    For CLIP retrieval test only
    """
    print("---------------------------Start Training Linear Layer-------------------------------")

    # After training completed, evaluate retrieval performance and print
    # label_features = torch.load("/home/chenyatong/code/ego4d_data/ego4d_labels.pth", mmap=True, map_location="cpu")
    if args.dataset == "Ego4d":
        label_features = torch.load("/home/chenyatong/code/ego4d_data/ego4d_labels.pth", mmap=True, map_location="cpu")
    elif args.dataset == "MM2021":
        if args.task == "cross_modal_retrieval":
            label_features = torch.load("/home/chenyatong/code/MM2021/mm2021_labels.pth", mmap=True, map_location="cpu")
        elif args.task == "subject_classification":
            label_features = torch.load("/home/chenyatong/code/MM2021/mm2021_users.pth", mmap=True, map_location="cpu")
        elif args.task == "scene_classification":
            label_features = torch.load("/home/chenyatong/code/MM2021/mm2021_scenes.pth", mmap=True, map_location="cpu")
    elif args.dataset == "Egoexo4d":
        label_features = torch.load("/home/chenyatong/code/ego-exo4D/egoexo4d_labels.pth", mmap=True, map_location="cpu")
    label_features = label_features.to(args.device)
    #print(label_features)
    if args.temporal == "temp":
        label_features = default_model.text_backbone.temp_layer["chest"]["temp"](label_features).mean(dim=1)
    elif args.temporal == "cls":
        label_features = default_model.text_backbone.mlp_layer["chest"]["cls"](label_features).mean(dim=1)
    label_normalized = F.normalize(default_model.text_projector(label_features), p=2, dim=1).detach()

    # cls_layer = nn.Sequential(
    #         nn.Linear(args.dataset_config[args.learn_framework]["emb_dim"], args.dataset_config[args.learn_framework]["emb_dim"]*2),
    #         nn.ReLU(),
    #         nn.Linear(args.dataset_config[args.learn_framework]["emb_dim"]*2, args.dataset_config[args.learn_framework]["emb_dim"]),  # 输出维度保持一致
    #         nn.LayerNorm(args.dataset_config[args.learn_framework]["emb_dim"]),           # 可选归一化
    #     )
    # cls_layer = cls_layer.to(args.device)
    # print(label_normalized)
    # label_normalized = F.normalize(label_features.to(args.device), p=2, dim=1)
    # print("label_features device:", label_features.device)
    # print("temp_layer device:", next(default_model.text_backbone.temp_layer["chest"]["temp"].parameters()).device)
    # print("text_projector device:", next(default_model.text_projector.parameters()).device)
    for epoch in range(100):
        if epoch > 0:
            print("-" * 40 + f"Epoch {epoch}" + "-" * 40)
        # cls_layer.train()
        default_model.train()
        loss_list = []
        all_predictions = []
        all_labels = []
        for inputs, labels, imu_paths in tqdm(train_dataloader, total=len(train_dataloader)):
            """Move idx to target device"""
            optimizer.zero_grad()
            video_inputs, time_loc_inputs, text_inputs = inputs
            # index = index.to(args.device)
            labels = torch.tensor(labels, dtype=torch.long)
            labels = labels.to(args.device)
            # print(f"labels device: {labels.device}")
            """Compute embedding for retrieval"""
            if not args.no_video:
                for loc in args.dataset_config["video"]["location_names"]:
                    for mod in args.dataset_config["video"]["modality_names"]:
                        video_inputs[loc][mod] = video_inputs[loc][mod].to(args.device)
            if not args.no_text:
                for loc in args.dataset_config["text"]["location_names"]:
                    for mod in args.dataset_config["text"]["modality_names"]:
                        if not args.short_text:
                            text_inputs[loc][mod] = text_inputs[loc][mod].to(args.device)
                        else:
                            for key in text_inputs[loc][mod].keys():
                                text_inputs[loc][mod][key] = text_inputs[loc][mod][key].to(args.device)
            if args.model in {"TransformerV4", "Chronos"}:
                aug_time_inputs = augmenter.forward("no", time_loc_inputs)
                aug_time_inputs2 = augmenter.forward("no", time_loc_inputs)
            elif args.model == "Transformer":
                aug_time_inputs1 = augmenter.forward("no", time_loc_inputs)
                aug_time_inputs2 = augmenter.forward("no", time_loc_inputs)
            elif args.model in {"RNN", "ImageBind", "NLS"}:
                aug_time_inputs = time_loc_inputs["chest"]["imu"].to(args.device)
                vid_features, spec_features, _, text_features = default_model(video_inputs, aug_time_inputs, text_inputs)
            elif args.model == "UniMTS":
                aug_time_inputs = augmenter.forward("no", time_loc_inputs)
                aug_time_inputs = aug_time_inputs["chest"]["imu"].unsqueeze(-1).to(args.device)
                vid_features, spec_features, _, text_features = default_model(video_inputs, aug_time_inputs, text_inputs)
            if args.model in {"TransformerV4", "Chronos"}:
                vid_features, spec_features, _, text_features = default_model(video_inputs, aug_time_inputs, text_inputs, aug_time_inputs2)
            elif args.model == "Transformer":
                vid_features, (spec_features, _), _, text_features = default_model(video_inputs, aug_time_inputs1, text_inputs, aug_time_inputs2)
            if args.model in {"TransformerV4", "Chronos", "Transformer"}:
                spec_features = spec_features[1]  # [B, D]
            if not args.no_video:
                vid_features = vid_features[1]  # [B, D]
            if not args.no_text:
                text_features = text_features[1]    # [B, D]

            # Compute cosine similarity between each sample and label features
            # [B, sample_dim] x [sample_dim, num_classes] => [B, num_classes]
            # spec_features_cls = cls_layer(spec_features)

            logits = torch.matmul(spec_features, label_normalized.t())
            # logits = torch.randn(256, 36).to(args.device)  # [B, num_classes]
            loss = loss_func(logits, labels)
            # print(spec_features.shape)
            # logits = cls_layer(spec_features)
            # print(logits)
            # print
            loss.backward()

            # update
            optimizer.step()
            loss_list.append(loss.item())

            predictions = logits.argmax(dim=1, keepdim=False)
            # print(predictions)
            # print(labels)
            # for future computation of acc or F1 score
            saved_predictions = predictions.cpu().numpy()
            all_predictions.append(saved_predictions)
            saved_labels = labels.cpu().numpy()
            all_labels.append(saved_labels)
        lr_scheduler.step(epoch)
        # calculate mean loss
        #mean_classifier_loss = np.mean(loss_list)
        with torch.no_grad():
            all_predictions = np.concatenate(all_predictions, axis=0)
            #all_predictions_target_mod = np.concatenate(all_predictions_target_mod, axis=0)
            all_labels = np.concatenate(all_labels, axis=0)

            # calculate the classification metrics
            metrics = eval_task_metrics(args, all_labels, all_predictions, regression=("regression" in args.task))

            # logging.info(f"Val loss: {mean_classifier_loss: .5f}")
            logging.info(f"Train acc: {metrics[0]: .5f}, train f1: {metrics[1]: .5f}")
            logging.info(f"Train confusion matrix:\n {metrics[2]} \n")
            print(f"Train acc: {metrics[0]: .5f}, train f1: {metrics[1]: .5f}")
            print(f"Train confusion matrix:\n {metrics[2]} \n")

        if epoch==99:
            default_model.eval()
            # cls_layer.eval()
            loss_list = []
            all_predictions = []
            all_labels = []
            with torch.no_grad():
                for inputs, labels, imu_paths in tqdm(dataloader, total=len(dataloader)):
                    """Move idx to target device"""
                    video_inputs, time_loc_inputs, text_inputs = inputs
                    # index = index.to(args.device)
                    labels = torch.tensor(labels, dtype=torch.long)
                    labels = labels.to(args.device)
                    # print(f"labels device: {labels.device}")
                    """Compute embedding for retrieval"""
                    if not args.no_video:
                        for loc in args.dataset_config["video"]["location_names"]:
                            for mod in args.dataset_config["video"]["modality_names"]:
                                video_inputs[loc][mod] = video_inputs[loc][mod].to(args.device)
                    if not args.no_text:
                        for loc in args.dataset_config["text"]["location_names"]:
                            for mod in args.dataset_config["text"]["modality_names"]:
                                if not args.short_text:
                                    text_inputs[loc][mod] = text_inputs[loc][mod].to(args.device)
                                else:
                                    for key in text_inputs[loc][mod].keys():
                                        text_inputs[loc][mod][key] = text_inputs[loc][mod][key].to(args.device)
                    if args.model in {"TransformerV4", "Chronos"}:
                        aug_time_inputs = augmenter.forward("no", time_loc_inputs)
                        aug_time_inputs2 = augmenter.forward("no", time_loc_inputs)
                    elif args.model == "Transformer":
                        aug_time_inputs1 = augmenter.forward("no", time_loc_inputs)
                        aug_time_inputs2 = augmenter.forward("no", time_loc_inputs)
                    elif args.model in {"RNN", "ImageBind", "NLS"}:
                        aug_time_inputs = time_loc_inputs["chest"]["imu"].to(args.device)
                        vid_features, spec_features, _, text_features = default_model(video_inputs, aug_time_inputs, text_inputs)
                    elif args.model == "UniMTS":
                        aug_time_inputs = augmenter.forward("no", time_loc_inputs)
                        aug_time_inputs = aug_time_inputs["chest"]["imu"].unsqueeze(-1).to(args.device)
                        vid_features, spec_features, _, text_features = default_model(video_inputs, aug_time_inputs, text_inputs)
                    if args.model in {"TransformerV4", "Chronos"}:
                        vid_features, spec_features, _, text_features = default_model(video_inputs, aug_time_inputs, text_inputs, aug_time_inputs2)
                    elif args.model == "Transformer":
                        vid_features, (spec_features, _), _, text_features = default_model(video_inputs, aug_time_inputs1, text_inputs, aug_time_inputs2)
                    if args.model in {"TransformerV4", "Chronos", "Transformer"}:
                        spec_features = spec_features[1]  # [B, D]
                    if not args.no_video:
                        vid_features = vid_features[1]  # [B, D]
                    if not args.no_text:
                        text_features = text_features[1]    # [B, D]

                    # Compute cosine similarity between each sample and label features
                    # [B, sample_dim] x [sample_dim, num_classes] => [B, num_classes]
                    # logits = cls_layer(spec_features)
                    # print(logits)
                    # print
                    logits = torch.matmul(spec_features, label_normalized.t())
                    loss = loss_func(logits, labels)
                    loss_list.append(loss)

                    predictions = logits.argmax(dim=1, keepdim=False)
                    # print(predictions)
                    # print(labels)
                    # for future computation of acc or F1 score
                    saved_predictions = predictions.cpu().numpy()
                    all_predictions.append(saved_predictions)
                    saved_labels = labels.cpu().numpy()
                    all_labels.append(saved_labels)
                # calculate mean loss
                #mean_classifier_loss = np.mean(loss_list)
                all_predictions = np.concatenate(all_predictions, axis=0)
                #all_predictions_target_mod = np.concatenate(all_predictions_target_mod, axis=0)
                all_labels = np.concatenate(all_labels, axis=0)

                # calculate the classification metrics
                metrics = eval_task_metrics(args, all_labels, all_predictions, regression=("regression" in args.task))

                # logging.info(f"Val loss: {mean_classifier_loss: .5f}")
                logging.info(f"Val acc: {metrics[0]: .5f}, val f1: {metrics[1]: .5f}")
                logging.info(f"Val confusion matrix:\n {metrics[2]} \n")
                print(f"Val acc: {metrics[0]: .5f}, val f1: {metrics[1]: .5f}")
                print(f"Val confusion matrix:\n {metrics[2]} \n")

    return

import numpy as np
from sklearn.neighbors import KNeighborsClassifier
from tqdm import tqdm
import torch
import logging
from train_utils.eval_functions import eval_task_metrics  # 假设你已有这个函数


def knn_CLIP_model(args, default_model, augmenter, dataloader, val_dataloader=None):
    """
    使用 KNN 替代原来的 linear 层分类器。
    - 在 val_dataloader 上提取特征作为训练集（或使用训练集）
    - 测试时用 KNN 进行预测
    """
    print("---------------------------Start KNN Classification-------------------------------")
    default_model.eval()

    # Step 1: 提取训练集特征和标签（可以用 val_dataloader 或单独的 train_dataloader）
    if val_dataloader is None:
        raise ValueError("val_dataloader should be provided for extracting training features")

    train_features, train_labels = extract_features_and_labels(args, default_model, augmenter, val_dataloader)

    # Step 2: 构建 KNN 分类器
    k = args.knn_k if hasattr(args, "knn_k") else 5
    knn = KNeighborsClassifier(n_neighbors=k)
    knn.fit(train_features, train_labels)

    # Step 3: 提取测试集特征并进行预测
    test_features, test_labels = extract_features_and_labels(args, default_model, augmenter, dataloader)

    # Step 4: 预测并评估
    predictions = knn.predict(test_features)
    metrics = eval_task_metrics(args, test_labels, predictions, regression=("regression" in args.task))

    # Step 5: 打印结果
    logging.info(f"Test acc: {metrics[0]: .5f}, test f1: {metrics[1]: .5f}")
    logging.info(f"Test confusion matrix:\n {metrics[2]} \n")
    print(f"Test acc: {metrics[0]: .5f}, test f1: {metrics[1]: .5f}")
    print(f"Test confusion matrix:\n {metrics[2]} \n")

    return metrics


def extract_features_and_labels(args, model, augmenter, dataloader):
    """
    提取一个数据集中所有样本的特征和标签
    """
    all_features = []
    all_labels = []

    with torch.no_grad():
        for inputs, labels, _ in tqdm(dataloader, total=len(dataloader)):
            video_inputs, time_loc_inputs, text_inputs = inputs
            labels = torch.tensor(labels, dtype=torch.long).to(args.device)

            # Forward pass to get features (e.g., spec_features)
            if not args.no_video:
                for loc in args.dataset_config["video"]["location_names"]:
                    for mod in args.dataset_config["video"]["modality_names"]:
                        video_inputs[loc][mod] = video_inputs[loc][mod].to(args.device)
            if not args.no_text:
                for loc in args.dataset_config["text"]["location_names"]:
                    for mod in args.dataset_config["text"]["modality_names"]:
                        if not args.short_text:
                            text_inputs[loc][mod] = text_inputs[loc][mod].to(args.device)
                        else:
                            for key in text_inputs[loc][mod].keys():
                                text_inputs[loc][mod][key] = text_inputs[loc][mod][key].to(args.device)

            if args.model in {"TransformerV4", "Chronos"}:
                aug_time_inputs = augmenter.forward("no", time_loc_inputs)
                aug_time_inputs2 = augmenter.forward("no", time_loc_inputs)
                vid_features, spec_features, _, text_features = model(video_inputs, aug_time_inputs, text_inputs, aug_time_inputs2)
            elif args.model == "Transformer":
                aug_time_inputs1 = augmenter.forward("no", time_loc_inputs)
                aug_time_inputs2 = augmenter.forward("no", time_loc_inputs)
                vid_features, (spec_features, _), _, text_features = model(video_inputs, aug_time_inputs1, text_inputs, aug_time_inputs2)
            elif args.model == "UniMTS":
                aug_time_inputs = augmenter.forward("no", time_loc_inputs)
                aug_time_inputs = aug_time_inputs["chest"]["imu"].unsqueeze(-1).to(args.device)
                vid_features, spec_features, _, text_features = model(video_inputs, aug_time_inputs, text_inputs)
            elif args.model in {"RNN", "ImageBind", "NLS"}:
                aug_time_inputs = time_loc_inputs["chest"]["imu"].to(args.device)
                vid_features, spec_features, _, text_features = model(video_inputs, aug_time_inputs, text_inputs)

            if args.model in {"TransformerV4", "Chronos", "Transformer"}:
                spec_features = spec_features[1]  # [B, D]
            if not args.no_video:
                vid_features = vid_features[1]  # [B, D]

            if not args.no_text:
                text_features = text_features[1]

            all_features.append(spec_features.cpu().numpy())
            all_labels.append(labels.cpu().numpy())

    all_features = np.concatenate(all_features, axis=0)
    all_labels = np.concatenate(all_labels, axis=0)

    return all_features, all_labels

def finetune_last_layer_CLIP_model(args, model, augmenter, train_dataloader, val_dataloader, loss_func, optimizer, lr_scheduler):
    """
    微调 CLIP 模型的最后一层分类器
    - 冻结所有主干参数
    - 仅训练最后的分类层
    - 支持多种模态输入
    """
    print("---------------------------Start Fine-tuning Last Layer-------------------------------")
    device = args.device
    model.train()

    # Step 1: 冻结主干参数，只解冻最后一层
    for name, param in model.named_parameters():
        if "class_layer" not in name:
            param.requires_grad = False
        else:
            print(f"Trainable layer: {name}")
            param.requires_grad = True

    best_acc = 0.0
    for epoch in range(100):
        total_loss = 0.0
        all_predictions = []
        all_labels = []

        # Step 2: Train one epoch
        for inputs, labels, _ in tqdm(train_dataloader, desc=f"Epoch {epoch+1}/{100}"):
            video_inputs, time_loc_inputs, text_inputs = inputs
            labels = torch.tensor(labels, dtype=torch.long).to(device)

            # Move to device
            if not args.no_video:
                for loc in args.dataset_config["video"]["location_names"]:
                    for mod in args.dataset_config["video"]["modality_names"]:
                        video_inputs[loc][mod] = video_inputs[loc][mod].to(device)
            if not args.no_text:
                for loc in args.dataset_config["text"]["location_names"]:
                    for mod in args.dataset_config["text"]["modality_names"]:
                        if not args.short_text:
                            text_inputs[loc][mod] = text_inputs[loc][mod].to(device)
                        else:
                            for key in text_inputs[loc][mod].keys():
                                text_inputs[loc][mod][key] = text_inputs[loc][mod][key].to(device)

            optimizer.zero_grad()

            # Forward pass
            if args.model in {"TransformerV4", "Chronos"}:
                aug_time_inputs = augmenter.forward("no", time_loc_inputs)
                aug_time_inputs2 = augmenter.forward("no", time_loc_inputs)
                video_logits, imu_logits, text_logits = model(video_inputs, aug_time_inputs, text_inputs, aug_time_inputs2)
            elif args.model == "UniMTS":
                aug_time_inputs = augmenter.forward("no", time_loc_inputs)
                aug_time_inputs = aug_time_inputs["chest"]["imu"].unsqueeze(-1).to(args.device)
                vid_features, spec_features, _, text_features = model(video_inputs, aug_time_inputs, text_inputs)
            elif args.model in {"RNN", "ImageBind", "NLS"}:
                aug_time_inputs = time_loc_inputs["chest"]["imu"].to(device)
                video_logits, imu_logits, text_logits = model(video_inputs, aug_time_inputs, text_inputs)

            loss = loss_func(imu_logits, labels)

            # Backward
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * args.batch_size

            predictions = imu_logits.argmax(dim=1, keepdim=False)
            all_predictions.append(predictions.cpu().numpy())
            all_labels.append(labels.cpu().numpy())

        # Step 3: 每个 epoch 后更新学习率
        if lr_scheduler is not None:
            lr_scheduler.step(epoch)

        # Step 4: 计算训练指标
        all_predictions = np.concatenate(all_predictions, axis=0)
        all_labels = np.concatenate(all_labels, axis=0)
        train_metrics = eval_task_metrics(args, all_labels, all_predictions, regression=("regression" in args.task))
        avg_loss = total_loss / len(train_dataloader.dataset)

        # Step 5: 验证
        val_metrics = evaluate_model(args, model, augmenter, val_dataloader)

        logging.info(f"Epoch [{epoch+1}/{100}], Loss: {avg_loss:.4f}, "
                     f"Train Acc: {train_metrics[0]:.4f}, Val Acc: {val_metrics[0]:.4f}")
        print(f"Epoch [{epoch+1}/{100}], Loss: {avg_loss:.4f}, "
              f"Train Acc: {train_metrics[0]:.4f}, Val Acc: {val_metrics[0]:.4f}")

        # Step 6: 保存最佳模型
        if val_metrics[0] > best_acc:
            best_acc = val_metrics[0]

    return best_acc


def evaluate_model(args, model, augmenter, dataloader):
    """
    在验证集上评估模型性能
    """
    model.eval()
    all_predictions = []
    all_labels = []

    with torch.no_grad():
        for inputs, labels, _ in tqdm(dataloader, desc="Validation"):
            video_inputs, time_loc_inputs, text_inputs = inputs
            labels = torch.tensor(labels, dtype=torch.long).to(args.device)

            if not args.no_video:
                for loc in args.dataset_config["video"]["location_names"]:
                    for mod in args.dataset_config["video"]["modality_names"]:
                        video_inputs[loc][mod] = video_inputs[loc][mod].to(args.device)
            if not args.no_text:
                for loc in args.dataset_config["text"]["location_names"]:
                    for mod in args.dataset_config["text"]["modality_names"]:
                        if not args.short_text:
                            text_inputs[loc][mod] = text_inputs[loc][mod].to(args.device)
                        else:
                            for key in text_inputs[loc][mod].keys():
                                text_inputs[loc][mod][key] = text_inputs[loc][mod][key].to(args.device)

            if args.model in {"TransformerV4", "Chronos"}:
                aug_time_inputs = augmenter.forward("no", time_loc_inputs)
                aug_time_inputs2 = augmenter.forward("no", time_loc_inputs)
                video_logits, imu_logits, text_logits = model(video_inputs, aug_time_inputs, text_inputs, aug_time_inputs2)
            elif args.model == "UniMTS":
                aug_time_inputs = augmenter.forward("no", time_loc_inputs)
                aug_time_inputs = aug_time_inputs["chest"]["imu"].unsqueeze(-1).to(args.device)
                vid_features, spec_features, _, text_features = model(video_inputs, aug_time_inputs, text_inputs)
            elif args.model in {"RNN", "ImageBind", "NLS"}:
                aug_time_inputs = time_loc_inputs["chest"]["imu"].to(args.device)
                video_logits, imu_logits, text_logits = model(video_inputs, aug_time_inputs, text_inputs)


            predictions = imu_logits.argmax(dim=1, keepdim=False)

            all_predictions.append(predictions.cpu().numpy())
            all_labels.append(labels.cpu().numpy())

    all_predictions = np.concatenate(all_predictions, axis=0)
    all_labels = np.concatenate(all_labels, axis=0)
    metrics = eval_task_metrics(args, all_labels, all_predictions, regression=("regression" in args.task))

    model.train()
    return metrics


def RAG_model(args, default_model, augmenter, test_dataloader, train_dataloader, loss_func):
    """
    Modified RAG model that:
    - Processes all test samples one by one
    - For each test sample, uses ALL train samples for ranking
    - Processes train features in batches to avoid OOM
    """
    print("---------------------------Start Training Linear Layer-------------------------------")

    default_model.eval()

    # Initialize metrics storage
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

    # Pre-compute all train features (processed in batches)
    print("Pre-computing train features...")
    all_train_spec_features = []
    all_train_vid_features = []
    all_train_text_features = []
    all_train_txt_paths = []

    with torch.no_grad():
        for train_inputs, train_label_id, train_txt_paths in tqdm(train_dataloader, desc="Processing train data"):
            train_video_inputs, train_time_loc_inputs, train_text_inputs = train_inputs

            # Move train inputs to device
            if not args.no_video:
                for loc in args.dataset_config["video"]["location_names"]:
                    for mod in args.dataset_config["video"]["modality_names"]:
                        train_video_inputs[loc][mod] = train_video_inputs[loc][mod].to(args.device)
            if not args.no_text:
                for loc in args.dataset_config["text"]["location_names"]:
                    for mod in args.dataset_config["text"]["modality_names"]:
                        if not args.short_text:
                            train_text_inputs[loc][mod] = train_text_inputs[loc][mod].to(args.device)
                        else:
                            for key in train_text_inputs[loc][mod].keys():
                                train_text_inputs[loc][mod][key] = train_text_inputs[loc][mod][key].to(args.device)

            # Get train features
            if args.model in {"RNN", "ImageBind", "NLS"}:
                train_aug_time_inputs = train_time_loc_inputs["chest"]["imu"].to(args.device)
                train_vid_features, train_spec_features, _, train_text_features = default_model(
                    train_video_inputs, train_aug_time_inputs, train_text_inputs)
            elif args.model in {"TransformerV4", "Chronos"}:
                train_aug_time_inputs1 = augmenter.forward("no", train_time_loc_inputs)
                train_aug_time_inputs2 = augmenter.forward("no", train_time_loc_inputs)
                train_vid_features, train_spec_features, _, train_text_features = default_model(
                    train_video_inputs, train_aug_time_inputs1, train_text_inputs, train_aug_time_inputs2)
            elif args.model == "UniMTS":
                aug_time_inputs = augmenter.forward("no", train_time_loc_inputs)
                aug_time_inputs = aug_time_inputs["chest"]["imu"].unsqueeze(-1).to(args.device)
                train_vid_features, train_spec_features, _, train_text_features = default_model(train_video_inputs, aug_time_inputs, train_text_inputs)
            elif args.model == "Transformer":
                train_aug_time_inputs1 = augmenter.forward("no", train_time_loc_inputs)
                train_vid_features, (train_spec_features, _), _, train_text_features = default_model(
                    train_video_inputs, train_aug_time_inputs1, train_text_inputs)
            if args.model in {"TransformerV4", "Chronos", "Transformer"}:
                train_spec_features = train_spec_features[1]  # [batch_size, D]
            if not args.no_video:
                train_vid_features = train_vid_features[1]  # [batch_size, D]
            if not args.no_text:
                train_text_features = train_text_features[1]  # [batch_size, D]

            all_train_spec_features.append(train_spec_features.cpu())
            if not args.no_text:
                all_train_text_features.append(train_text_features.cpu())
                all_train_txt_paths.extend(train_txt_paths)

    # Concatenate all train features
    all_train_spec_features = torch.cat(all_train_spec_features, dim=0).to(args.device)
    if not args.no_text:
        all_train_text_features = torch.cat(all_train_text_features, dim=0).to(args.device)

    # ===== Process each test sample =====
    with torch.no_grad():
        for test_inputs, test_label_id, test_txt_paths in tqdm(test_dataloader, desc="Processing test data"):
            test_video_inputs, test_time_loc_inputs, test_text_inputs = test_inputs

            # Move test inputs to device
            if not args.no_video:
                for loc in args.dataset_config["video"]["location_names"]:
                    for mod in args.dataset_config["video"]["modality_names"]:
                        test_video_inputs[loc][mod] = test_video_inputs[loc][mod].to(args.device)
            if not args.no_text:
                for loc in args.dataset_config["text"]["location_names"]:
                    for mod in args.dataset_config["text"]["modality_names"]:
                        if not args.short_text:
                            test_text_inputs[loc][mod] = test_text_inputs[loc][mod].to(args.device)
                        else:
                            for key in test_text_inputs[loc][mod].keys():
                                test_text_inputs[loc][mod][key] = test_text_inputs[loc][mod][key].to(args.device)

            # Get test features
            if args.model in {"RNN", "ImageBind", "NLS"}:
                test_aug_time_inputs = test_time_loc_inputs["chest"]["imu"].to(args.device)
                test_vid_features, test_spec_features, _, test_text_features = default_model(
                    test_video_inputs, test_aug_time_inputs, test_text_inputs)
            elif args.model in {"TransformerV4", "Chronos"}:
                test_aug_time_inputs1 = augmenter.forward("no", test_time_loc_inputs)
                test_aug_time_inputs2 = augmenter.forward("no", test_time_loc_inputs)
                test_vid_features, test_spec_features, _, test_text_features = default_model(
                    test_video_inputs, test_aug_time_inputs1, test_text_inputs, test_aug_time_inputs2)
            elif args.model == "UniMTS":
                test_aug_time_inputs = augmenter.forward("no", test_time_loc_inputs)
                test_aug_time_inputs = test_aug_time_inputs["chest"]["imu"].unsqueeze(-1).to(args.device)
                test_vid_features, test_spec_features, _, test_text_features = default_model(
                    test_video_inputs, test_aug_time_inputs, test_text_inputs)
            elif args.model == "Transformer":
                test_aug_time_inputs1 = augmenter.forward("no", test_time_loc_inputs)
                test_vid_features, (test_spec_features, _), _, test_text_features = default_model(
                    test_video_inputs, test_aug_time_inputs1, test_text_inputs)
            if args.model in {"TransformerV4", "Chronos", "Transformer"}:
                test_spec_features = test_spec_features[1]  # [1, D]
            if not args.no_video:
                test_vid_features = test_vid_features[1]  # [1, D]
            if not args.no_text:
                test_text_features = test_text_features[1]  # [1, D]

            # Combine test sample with all train samples
            combined_spec = torch.cat([test_spec_features, all_train_spec_features], dim=0)
            if not args.no_text:
                combined_text = torch.cat([test_text_features, all_train_text_features], dim=0)
                # print(all_train_txt_paths)
                combined_txt_paths = list(test_txt_paths) + all_train_txt_paths
            # Test sample is at index 0 (query)
            query_idx = 0

            # video2imu
            if not args.no_text:
                # video2text
                # imu2text
                imu2text_r1, imu2text_r5, imu2text_r10, imu2text_r50, _ = rank_calculation_ragsave(
                    args, similarity_func, combined_spec[query_idx:query_idx+1], combined_text, combined_txt_paths)
                imu2text_r1_list.append(imu2text_r1)
                imu2text_r5_list.append(imu2text_r5)
                imu2text_r10_list.append(imu2text_r10)
                imu2text_r50_list.append(imu2text_r50)

    # ===== Compute final metrics =====
    imu2text_mean_r1 = np.mean(imu2text_r1_list) if imu2text_r1_list else 0
    imu2text_mean_r5 = np.mean(imu2text_r5_list) if imu2text_r5_list else 0
    imu2text_mean_r10 = np.mean(imu2text_r10_list) if imu2text_r10_list else 0
    imu2text_mean_r50 = np.mean(imu2text_r50_list) if imu2text_r50_list else 0
    print(f"final imu -> text r1: {imu2text_mean_r1: .5f}, r5: {imu2text_mean_r5: .5f}, r10: {imu2text_mean_r10: .5f}, r50: {imu2text_mean_r50: .5f}")

    return


def MiRAG_model(args, default_model, augmenter, test_dataloader, train_dataloader, loss_func):
    """
    Modified RAG model with two-stage retrieval:
    1. First stage: Use IMU feature to retrieve top-10 text features
    2. Second stage: Fuse IMU feature with retrieved text features (0.5*imu + 0.5*text)
    3. Use fused feature to retrieve final top-10 text features
    """
    print("---------------------------Start Training Linear Layer-------------------------------")

    default_model.eval()

    # Initialize metrics storage
    imu2text_r1_list = []
    imu2text_r5_list = []
    imu2text_r10_list = []
    imu2text_r50_list = []

    similarity_func = nn.CosineSimilarity(dim=-1)

    # Pre-compute all train features (processed in batches)
    print("Pre-computing train features...")
    all_train_spec_features = []
    all_train_text_features = []
    all_train_txt_paths = []

    with torch.no_grad():
        for train_inputs, train_label_id, train_txt_paths in tqdm(train_dataloader, desc="Processing train data"):
            train_video_inputs, train_time_loc_inputs, train_text_inputs = train_inputs

            # Move train inputs to device
            if not args.no_video:
                for loc in args.dataset_config["video"]["location_names"]:
                    for mod in args.dataset_config["video"]["modality_names"]:
                        train_video_inputs[loc][mod] = train_video_inputs[loc][mod].to(args.device)
            if not args.no_text:
                for loc in args.dataset_config["text"]["location_names"]:
                    for mod in args.dataset_config["text"]["modality_names"]:
                        if not args.short_text:
                            train_text_inputs[loc][mod] = train_text_inputs[loc][mod].to(args.device)
                        else:
                            for key in train_text_inputs[loc][mod].keys():
                                train_text_inputs[loc][mod][key] = train_text_inputs[loc][mod][key].to(args.device)

            # Get train features
            if args.model in {"RNN", "ImageBind", "NLS"}:
                train_aug_time_inputs = train_time_loc_inputs["chest"]["imu"].to(args.device)
                _, train_spec_features, _, train_text_features = default_model(
                    train_video_inputs, train_aug_time_inputs, train_text_inputs)
            elif args.model in {"TransformerV4", "Chronos"}:
                train_aug_time_inputs1 = augmenter.forward("no", train_time_loc_inputs)
                train_aug_time_inputs2 = augmenter.forward("no", train_time_loc_inputs)
                _, train_spec_features, _, train_text_features = default_model(
                    train_video_inputs, train_aug_time_inputs1, train_text_inputs, train_aug_time_inputs2)
            elif args.model == "UniMTS":
                aug_time_inputs = augmenter.forward("no", train_time_loc_inputs)
                aug_time_inputs = aug_time_inputs["chest"]["imu"].unsqueeze(-1).to(args.device)
                _, train_spec_features, _, train_text_features  = default_model(train_video_inputs, aug_time_inputs, train_text_inputs)
            elif args.model == "Transformer":
                train_aug_time_inputs1 = augmenter.forward("no", train_time_loc_inputs)
                _, (train_spec_features, _), _, train_text_features = default_model(
                    train_video_inputs, train_aug_time_inputs1, train_text_inputs)
            if args.model in {"TransformerV4", "Chronos", "Transformer"}:
                train_spec_features = train_spec_features[1]  # [batch_size, D]
            if not args.no_text:
                train_text_features = train_text_features[1]  # [batch_size, D]

            all_train_spec_features.append(train_spec_features.cpu())
            if not args.no_text:
                all_train_text_features.append(train_text_features.cpu())
                all_train_txt_paths.extend(train_txt_paths)

    # Concatenate all train features
    all_train_spec_features = torch.cat(all_train_spec_features, dim=0).to(args.device)
    if not args.no_text:
        all_train_text_features = torch.cat(all_train_text_features, dim=0).to(args.device)

    # ===== Process each test sample =====
    with torch.no_grad():
        for test_inputs, test_label_id, test_txt_paths in tqdm(test_dataloader, desc="Processing test data"):
            test_video_inputs, test_time_loc_inputs, test_text_inputs = test_inputs

            if not args.no_video:
                for loc in args.dataset_config["video"]["location_names"]:
                    for mod in args.dataset_config["video"]["modality_names"]:
                        test_video_inputs[loc][mod] = test_video_inputs[loc][mod].to(args.device)
            # Move test inputs to device
            if not args.no_text:
                for loc in args.dataset_config["text"]["location_names"]:
                    for mod in args.dataset_config["text"]["modality_names"]:
                        if not args.short_text:
                            test_text_inputs[loc][mod] = test_text_inputs[loc][mod].to(args.device)
                        else:
                            for key in test_text_inputs[loc][mod].keys():
                                test_text_inputs[loc][mod][key] = test_text_inputs[loc][mod][key].to(args.device)

            # Get test features
            if args.model in {"RNN", "ImageBind", "NLS"}:
                test_aug_time_inputs = test_time_loc_inputs["chest"]["imu"].to(args.device)
                _, test_spec_features, _, test_text_features = default_model(
                    test_video_inputs, test_aug_time_inputs, test_text_inputs)
            elif args.model in {"TransformerV4", "Chronos"}:
                test_aug_time_inputs1 = augmenter.forward("no", test_time_loc_inputs)
                test_aug_time_inputs2 = augmenter.forward("no", test_time_loc_inputs)
                _, test_spec_features, _, test_text_features = default_model(
                    test_video_inputs, test_aug_time_inputs1, test_text_inputs, test_aug_time_inputs2)
            elif args.model == "UniMTS":
                test_aug_time_inputs = augmenter.forward("no", test_time_loc_inputs)
                test_aug_time_inputs = test_aug_time_inputs["chest"]["imu"].unsqueeze(-1).to(args.device)
                _, test_spec_features, _, test_text_features = default_model(
                    test_video_inputs, test_aug_time_inputs, test_text_inputs)
            elif args.model == "Transformer":
                test_aug_time_inputs1 = augmenter.forward("no", test_time_loc_inputs)
                _, (test_spec_features, _), _, test_text_features = default_model(
                    test_video_inputs, test_aug_time_inputs1, test_text_inputs)
            if args.model in {"TransformerV4", "Chronos", "Transformer"}:
                test_spec_features = test_spec_features[1]  # [1, D]
            if not args.no_text:
                test_text_features = test_text_features[1]  # [1, D]

            # Combine test sample with all train samples
            # Combine test sample with all train samples
            combined_spec = torch.cat([test_spec_features, all_train_spec_features], dim=0)
            if not args.no_text:
                combined_text = torch.cat([test_text_features, all_train_text_features], dim=0)
                combined_txt_paths = list(test_txt_paths) + all_train_txt_paths

            # Test sample is at index 0 (query)
            query_idx = 0

            # First stage: IMU to text retrieval (get top-10 text features)
            sim_matrix_stage1 = similarity_func(
                combined_spec[query_idx:query_idx+1],  # [1, D]
                combined_text  # [N, D]
            ).detach().cpu().numpy()

            # Ensure sim_matrix_stage1 is 2D [1, N]
            if len(sim_matrix_stage1.shape) == 1:
                sim_matrix_stage1 = sim_matrix_stage1.reshape(1, -1)

            # Exclude self-match
            sim_matrix_stage1[0, query_idx] = -np.inf

            # Get top-10 indices from stage 1
            top10_indices_stage1 = np.argsort(sim_matrix_stage1[0])[::-1][:10]

            # Convert indices to a Python list and ensure they're positive
            top10_indices_stage1 = [int(i) for i in top10_indices_stage1]

            # Get the text features - ensure we create a new tensor copy
            top10_text_features = []
            for idx in top10_indices_stage1:
                top10_text_features.append(combined_text[idx].unsqueeze(0))
            top10_text_features = torch.cat(top10_text_features, dim=0)
            # Create fused feature (average of IMU and retrieved text features)
            # Repeat test_spec_features to match the number of text features
            test_spec_repeated = test_spec_features.expand_as(top10_text_features)  # [10, D]
            fused_features = 0.5 * test_spec_repeated + 0.5 * top10_text_features  # [10, D]

            # Second stage: Fused feature to text retrieval
            # Compute similarity between each fused feature and all text features
            sim_matrix_stage2 = []
            for fused_feat in fused_features:
                sim = similarity_func(
                    fused_feat.unsqueeze(0),  # [1, D]
                    combined_text  # [N, D]
                )
                sim_matrix_stage2.append(sim)
            sim_matrix_stage2 = torch.stack(sim_matrix_stage2).cpu().numpy()  # [10, N]

            # For each fused feature, exclude the text feature used to create it
            for i, idx in enumerate(top10_indices_stage1):
                sim_matrix_stage2[i, idx] = -np.inf

            # Get top-10 indices for each fused feature
            all_top10_indices = []
            for i in range(sim_matrix_stage2.shape[0]):
                top10_indices = np.argsort(sim_matrix_stage2[i])[::-1][:10]
                all_top10_indices.append(top10_indices)

            # Combine results from all fused features
            combined_top10_indices = np.unique(np.concatenate(all_top10_indices))

            # Calculate ranks for the original query
            rank = np.where(combined_top10_indices == query_idx)[0]
            rank = rank[0] + 1 if len(rank) > 0 else len(combined_top10_indices) + 1

            # Calculate metrics
            imu2text_r1 = 100.0 if rank <= 1 else 0.0
            imu2text_r5 = 100.0 if rank <= 5 else 0.0
            imu2text_r10 = 100.0 if rank <= 10 else 0.0
            imu2text_r50 = 100.0 if rank <= 50 else 0.0

            imu2text_r1_list.append(imu2text_r1)
            imu2text_r5_list.append(imu2text_r5)
            imu2text_r10_list.append(imu2text_r10)
            imu2text_r50_list.append(imu2text_r50)

            # Save matching results
            match_results = {
                "query_path": test_txt_paths[0],
                "stage1_top10": [combined_txt_paths[i] for i in top10_indices_stage1],
                "stage1_similarities": [round(float(sim_matrix_stage1[0, i]), 4) for i in top10_indices_stage1],
                "stage2_top10": [combined_txt_paths[i] for i in combined_top10_indices[:10]],
                "stage2_similarities": [round(float(np.max(sim_matrix_stage2[:, i])), 4) for i in combined_top10_indices[:10]]
            }

            output_json = f"/home/chenyatong/code/MM2021/{args.dataset}_match_results_{args.rag_model}.json"
            with open(output_json, 'a+') as f:
                json.dump(match_results, f)
                f.write('\n')  # Newline for each record

    # ===== Compute final metrics =====
    imu2text_mean_r1 = np.mean(imu2text_r1_list) if imu2text_r1_list else 0
    imu2text_mean_r5 = np.mean(imu2text_r5_list) if imu2text_r5_list else 0
    imu2text_mean_r10 = np.mean(imu2text_r10_list) if imu2text_r10_list else 0
    imu2text_mean_r50 = np.mean(imu2text_r50_list) if imu2text_r50_list else 0

    print(f"Final IMU -> Text R1: {imu2text_mean_r1:.5f}, R5: {imu2text_mean_r5:.5f}, "
          f"R10: {imu2text_mean_r10:.5f}, R50: {imu2text_mean_r50:.5f}")

    return


def PicRAG_model(args, default_model, augmenter, test_dataloader, train_dataloader, loss_func):
    """
    Modified RAG model that:
    - Processes all test samples one by one
    - For each test sample, uses ALL train samples for ranking
    - Processes train features in batches to avoid OOM
    - Fuses test IMU and text features (0.5*imu + 0.5*text) for matching with train IMU features
    """
    print("---------------------------Start Training Linear Layer-------------------------------")

    default_model.eval()

    # Initialize metrics storage
    fused2imu_r1_list = []
    fused2imu_r5_list = []
    fused2imu_r10_list = []
    fused2imu_r50_list = []

    similarity_func = nn.CosineSimilarity(dim=-1)

    # Pre-compute all train features (processed in batches)
    print("Pre-computing train features...")
    all_train_spec_features = []
    all_train_txt_paths = []

    with torch.no_grad():
        for train_inputs, train_label_id, train_txt_paths in tqdm(train_dataloader, desc="Processing train data"):
            train_video_inputs, train_time_loc_inputs, train_text_inputs = train_inputs

            # Move train inputs to device
            if not args.no_video:
                for loc in args.dataset_config["video"]["location_names"]:
                    for mod in args.dataset_config["video"]["modality_names"]:
                        train_video_inputs[loc][mod] = train_video_inputs[loc][mod].to(args.device)
            if not args.no_text:
                for loc in args.dataset_config["text"]["location_names"]:
                    for mod in args.dataset_config["text"]["modality_names"]:
                        if not args.short_text:
                            train_text_inputs[loc][mod] = train_text_inputs[loc][mod].to(args.device)
                        else:
                            for key in train_text_inputs[loc][mod].keys():
                                train_text_inputs[loc][mod][key] = train_text_inputs[loc][mod][key].to(args.device)

            # Get train features
            if args.model in {"RNN", "ImageBind", "NLS"}:
                train_aug_time_inputs = train_time_loc_inputs["chest"]["imu"].to(args.device)
                _, train_spec_features, _, _ = default_model(
                    train_video_inputs, train_aug_time_inputs, train_text_inputs)
            elif args.model in {"TransformerV4", "Chronos"}:
                train_aug_time_inputs1 = augmenter.forward("no", train_time_loc_inputs)
                train_aug_time_inputs2 = augmenter.forward("no", train_time_loc_inputs)
                _, train_spec_features, _, _ = default_model(
                    train_video_inputs, train_aug_time_inputs1, train_text_inputs, train_aug_time_inputs2)
            elif args.model == "UniMTS":
                aug_time_inputs = augmenter.forward("no", train_time_loc_inputs)
                aug_time_inputs = aug_time_inputs["chest"]["imu"].unsqueeze(-1).to(args.device)
                _, train_spec_features, _, _ = default_model(train_video_inputs, aug_time_inputs, train_text_inputs)
            elif args.model == "Transformer":
                train_aug_time_inputs1 = augmenter.forward("no", train_time_loc_inputs)
                _, (train_spec_features, _), _, _ = default_model(
                    train_video_inputs, train_aug_time_inputs1, train_text_inputs)
            if args.model in {"TransformerV4", "Chronos", "Transformer"}:
                train_spec_features = train_spec_features[1]  # [batch_size, D]
            all_train_spec_features.append(train_spec_features.cpu())
            all_train_txt_paths.extend(train_txt_paths)

    # Concatenate all train features
    all_train_spec_features = torch.cat(all_train_spec_features, dim=0).to(args.device)

    # ===== Process each test sample =====
    with torch.no_grad():
        for test_inputs, test_label_id, test_txt_paths in tqdm(test_dataloader, desc="Processing test data"):
            test_video_inputs, test_time_loc_inputs, test_text_inputs = test_inputs

            # Move test inputs to device
            if not args.no_video:
                for loc in args.dataset_config["video"]["location_names"]:
                    for mod in args.dataset_config["video"]["modality_names"]:
                        test_video_inputs[loc][mod] = test_video_inputs[loc][mod].to(args.device)
            if not args.no_text:
                for loc in args.dataset_config["text"]["location_names"]:
                    for mod in args.dataset_config["text"]["modality_names"]:
                        if not args.short_text:
                            test_text_inputs[loc][mod] = test_text_inputs[loc][mod].to(args.device)
                        else:
                            for key in test_text_inputs[loc][mod].keys():
                                test_text_inputs[loc][mod][key] = test_text_inputs[loc][mod][key].to(args.device)

            # Get test features
            if args.model in {"RNN", "ImageBind", "NLS"}:
                test_aug_time_inputs = test_time_loc_inputs["chest"]["imu"].to(args.device)
                _, test_spec_features, _, test_text_features = default_model(
                    test_video_inputs, test_aug_time_inputs, test_text_inputs)
            elif args.model in {"TransformerV4", "Chronos"}:
                test_aug_time_inputs1 = augmenter.forward("no", test_time_loc_inputs)
                test_aug_time_inputs2 = augmenter.forward("no", test_time_loc_inputs)
                _, test_spec_features, _, test_text_features = default_model(
                    test_video_inputs, test_aug_time_inputs1, test_text_inputs, test_aug_time_inputs2)
            elif args.model == "UniMTS":
                test_aug_time_inputs = augmenter.forward("no", test_time_loc_inputs)
                test_aug_time_inputs = test_aug_time_inputs["chest"]["imu"].unsqueeze(-1).to(args.device)
                _, test_spec_features, _, test_text_features = default_model(
                    test_video_inputs, test_aug_time_inputs, test_text_inputs)
            elif args.model == "Transformer":
                test_aug_time_inputs1 = augmenter.forward("no", test_time_loc_inputs)
                _, (test_spec_features, _), _, test_text_features = default_model(
                    test_video_inputs, test_aug_time_inputs1, test_text_inputs)
            if args.model in {"TransformerV4", "Chronos", "Transformer"}:
                test_spec_features = test_spec_features[1]  # [1, D]
            test_text_features = test_text_features[1]  # [1, D]

            # Fuse test features (0.5*imu + 0.5*text)
            fused_test_features = 0.5 * test_spec_features + 0.5 * test_text_features

            # Combine test sample with all train samples
            combined_spec = torch.cat([fused_test_features, all_train_spec_features], dim=0)
            combined_txt_paths = list(test_txt_paths) + all_train_txt_paths

            # Test sample is at index 0 (query)
            query_idx = 0

            # fused2imu matching
            fused2imu_r1, fused2imu_r5, fused2imu_r10, fused2imu_r50, _ = rank_calculation_ragsave(
                args, similarity_func, combined_spec[query_idx:query_idx+1], all_train_spec_features, combined_txt_paths)

            fused2imu_r1_list.append(fused2imu_r1)
            fused2imu_r5_list.append(fused2imu_r5)
            fused2imu_r10_list.append(fused2imu_r10)
            fused2imu_r50_list.append(fused2imu_r50)

    # ===== Compute final metrics =====
    fused2imu_mean_r1 = np.mean(fused2imu_r1_list) if fused2imu_r1_list else 0
    fused2imu_mean_r5 = np.mean(fused2imu_r5_list) if fused2imu_r5_list else 0
    fused2imu_mean_r10 = np.mean(fused2imu_r10_list) if fused2imu_r10_list else 0
    fused2imu_mean_r50 = np.mean(fused2imu_r50_list) if fused2imu_r50_list else 0
    print(f"final fused -> imu r1: {fused2imu_mean_r1: .5f}, r5: {fused2imu_mean_r5: .5f}, r10: {fused2imu_mean_r10: .5f}, r50: {fused2imu_mean_r50: .5f}")

    return

from sklearn.neighbors import NearestNeighbors


def KNNRAG_model(args, default_model, augmenter, test_dataloader, train_dataloader, loss_func):
    """
    Modified RAG model that uses KNN to find top 10 nearest neighbors for retrieval
    """
    print("---------------------------Start Training Linear Layer-------------------------------")

    default_model.eval()

    # Initialize metrics storage
    imu2text_r1_list = []
    imu2text_r5_list = []
    imu2text_r10_list = []
    imu2text_r50_list = []

    # Pre-compute all train features (processed in batches)
    print("Pre-computing train features...")
    all_train_spec_features = []
    all_train_text_features = []
    all_train_txt_paths = []

    with torch.no_grad():
        for train_inputs, train_label_id, train_txt_paths in tqdm(train_dataloader, desc="Processing train data"):
            train_video_inputs, train_time_loc_inputs, train_text_inputs = train_inputs

            # Move train inputs to device
            if not args.no_video:
                for loc in args.dataset_config["video"]["location_names"]:
                    for mod in args.dataset_config["video"]["modality_names"]:
                        train_video_inputs[loc][mod] = train_video_inputs[loc][mod].to(args.device)
            if not args.no_text:
                for loc in args.dataset_config["text"]["location_names"]:
                    for mod in args.dataset_config["text"]["modality_names"]:
                        if not args.short_text:
                            train_text_inputs[loc][mod] = train_text_inputs[loc][mod].to(args.device)
                        else:
                            for key in train_text_inputs[loc][mod].keys():
                                train_text_inputs[loc][mod][key] = train_text_inputs[loc][mod][key].to(args.device)

            # Get train features
            if args.model in {"RNN", "ImageBind", "NLS"}:
                train_aug_time_inputs = train_time_loc_inputs["chest"]["imu"].to(args.device)
                _, train_spec_features, _, train_text_features = default_model(
                    train_video_inputs, train_aug_time_inputs, train_text_inputs)
            elif args.model in {"TransformerV4", "Chronos"}:
                train_aug_time_inputs1 = augmenter.forward("no", train_time_loc_inputs)
                train_aug_time_inputs2 = augmenter.forward("no", train_time_loc_inputs)
                _, train_spec_features, _, train_text_features = default_model(
                    train_video_inputs, train_aug_time_inputs1, train_text_inputs, train_aug_time_inputs2)
            elif args.model == "UniMTS":
                aug_time_inputs = augmenter.forward("no", train_time_loc_inputs)
                aug_time_inputs = aug_time_inputs["chest"]["imu"].unsqueeze(-1).to(args.device)
                _, train_spec_features, _, train_text_features = default_model(train_video_inputs, aug_time_inputs, train_text_inputs)
            elif args.model == "Transformer":
                train_aug_time_inputs1 = augmenter.forward("no", train_time_loc_inputs)
                _, (train_spec_features, _), _, train_text_features = default_model(
                    train_video_inputs, train_aug_time_inputs1, train_text_inputs)
            if args.model in {"TransformerV4", "Chronos", "Transformer"}:
                train_spec_features = train_spec_features[1]  # [batch_size, D]
            if not args.no_text:
                train_text_features = train_text_features[1]  # [batch_size, D]

            all_train_spec_features.append(train_spec_features.cpu())
            if not args.no_text:
                all_train_text_features.append(train_text_features.cpu())
                all_train_txt_paths.extend(train_txt_paths)

    # Concatenate all train features
    all_train_spec_features = torch.cat(all_train_spec_features, dim=0).to(args.device)
    if not args.no_text:
        all_train_text_features = torch.cat(all_train_text_features, dim=0).to(args.device)

    # Prepare KNN model
    train_features_np = all_train_text_features.cpu().numpy()
    knn = NearestNeighbors(n_neighbors=50, metric='cosine')  # We need up to 50 for R@50
    knn.fit(train_features_np)

    # ===== Process each test sample with KNN =====
    with torch.no_grad():
        for test_inputs, test_label_id, test_txt_paths in tqdm(test_dataloader, desc="Processing test data with KNN"):
            test_video_inputs, test_time_loc_inputs, test_text_inputs = test_inputs

            # Move test inputs to device
            if not args.no_video:
                for loc in args.dataset_config["video"]["location_names"]:
                    for mod in args.dataset_config["video"]["modality_names"]:
                        test_video_inputs[loc][mod] = test_video_inputs[loc][mod].to(args.device)
            if not args.no_text:
                for loc in args.dataset_config["text"]["location_names"]:
                    for mod in args.dataset_config["text"]["modality_names"]:
                        if not args.short_text:
                            test_text_inputs[loc][mod] = test_text_inputs[loc][mod].to(args.device)
                        else:
                            for key in test_text_inputs[loc][mod].keys():
                                test_text_inputs[loc][mod][key] = test_text_inputs[loc][mod][key].to(args.device)

            # Get test features
            if args.model in {"RNN", "ImageBind", "NLS"}:
                test_aug_time_inputs = test_time_loc_inputs["chest"]["imu"].to(args.device)
                _, test_spec_features, _, test_text_features = default_model(
                    test_video_inputs, test_aug_time_inputs, test_text_inputs)
            elif args.model in {"TransformerV4", "Chronos"}:
                test_aug_time_inputs1 = augmenter.forward("no", test_time_loc_inputs)
                test_aug_time_inputs2 = augmenter.forward("no", test_time_loc_inputs)
                _, test_spec_features, _, test_text_features = default_model(
                    test_video_inputs, test_aug_time_inputs1, test_text_inputs, test_aug_time_inputs2)
            elif args.model == "UniMTS":
                test_aug_time_inputs = augmenter.forward("no", test_time_loc_inputs)
                test_aug_time_inputs = test_aug_time_inputs["chest"]["imu"].unsqueeze(-1).to(args.device)
                _, test_spec_features, _, test_text_features = default_model(
                    test_video_inputs, test_aug_time_inputs, test_text_inputs)
            elif args.model == "Transformer":
                test_aug_time_inputs1 = augmenter.forward("no", test_time_loc_inputs)
                _, (test_spec_features, _), _, test_text_features = default_model(
                    test_video_inputs, test_aug_time_inputs1, test_text_inputs)
            if args.model in {"TransformerV4", "Chronos", "Transformer"}:
                test_spec_features = test_spec_features[1]  # [1, D]
            test_text_features = test_text_features[1]  # [1, D]

            # Fuse test features (0.5*imu + 0.5*text)
            test_features_np = test_spec_features.cpu().numpy()

            # Find nearest neighbors
            distances, indices = knn.kneighbors(test_features_np)

            # Calculate metrics
            rank = np.where(indices[0] == 0)[0]
            rank = rank[0] if len(rank) > 0 else len(indices[0])

            imu2text_r1 = 100.0 if rank < 1 else 0
            imu2text_r5 = 100.0 if rank < 5 else 0
            imu2text_r10 = 100.0 if rank < 10 else 0
            imu2text_r50 = 100.0 if rank < 50 else 0

            imu2text_r1_list.append(imu2text_r1)
            imu2text_r5_list.append(imu2text_r5)
            imu2text_r10_list.append(imu2text_r10)
            imu2text_r50_list.append(imu2text_r50)

            # Prepare match results for JSON
            match_results = {}
            true_path = test_txt_paths[0]
            top10_paths = [all_train_txt_paths[i] for i in indices[0][:10]]
            top10_sims = [round(float(1 - dist), 4) for dist in distances[0][:10]]  # Convert distance to similarity

            # Store results (paths + similarities)
            match_entry = top10_paths + top10_sims
            match_results[true_path] = match_entry

            # Save to JSON
            output_json = f"/home/chenyatong/code/MM2021/{args.dataset}_match_results_{args.rag_model}.json"
            with open(output_json, 'a+') as f:
                json.dump(match_results, f, indent=4)

    # ===== Compute final metrics =====
    imu2text_mean_r1 = np.mean(imu2text_r1_list) if imu2text_r1_list else 0
    imu2text_mean_r5 = np.mean(imu2text_r5_list) if imu2text_r5_list else 0
    imu2text_mean_r10 = np.mean(imu2text_r10_list) if imu2text_r10_list else 0
    imu2text_mean_r50 = np.mean(imu2text_r50_list) if imu2text_r50_list else 0

    print(f"final imu -> text r1: {imu2text_mean_r1: .5f}, r5: {imu2text_mean_r5: .5f}, "
          f"r10: {imu2text_mean_r10: .5f}, r50: {imu2text_mean_r50: .5f}")

    return


def CrossRAG_model(args, default_model, augmenter, test_dataloader, train_dataloader, loss_func):
    """
    Modified RAG model that:
    - Randomly selects one IMU and one video feature from test batch
    - Fuses them with 0.5 weight each
    - Retrieves matches from ALL train samples
    - Saves the result paths
    """
    print("---------------------------Start Training Linear Layer-------------------------------")
    with open('/home/chenyatong/code/ego4d_data/scene_classified.json', 'r', encoding='utf-8') as f:
        label_list = json.load(f)
    default_model.eval()
    torch.manual_seed(42)  # For reproducibility

    # Initialize metrics storage and result saver
    fusion_results = []

    similarity_func = nn.CosineSimilarity(dim=-1)

    # Pre-compute all train features (processed in batches)
    print("Pre-computing train features...")
    all_train_spec_features = []
    all_train_vid_features = []
    all_train_text_features = []
    all_train_txt_paths = []

    with torch.no_grad():
        for train_inputs, train_label_id, train_txt_paths in tqdm(train_dataloader, desc="Processing train data"):
            train_video_inputs, train_time_loc_inputs, train_text_inputs = train_inputs

            # Move train inputs to device
            if not args.no_video:
                for loc in args.dataset_config["video"]["location_names"]:
                    for mod in args.dataset_config["video"]["modality_names"]:
                        train_video_inputs[loc][mod] = train_video_inputs[loc][mod].to(args.device)
            if not args.no_text:
                for loc in args.dataset_config["text"]["location_names"]:
                    for mod in args.dataset_config["text"]["modality_names"]:
                        if not args.short_text:
                            train_text_inputs[loc][mod] = train_text_inputs[loc][mod].to(args.device)
                        else:
                            for key in train_text_inputs[loc][mod].keys():
                                train_text_inputs[loc][mod][key] = train_text_inputs[loc][mod][key].to(args.device)

            # Get train features
            if args.model in {"RNN", "ImageBind", "NLS"}:
                train_aug_time_inputs = train_time_loc_inputs["chest"]["imu"].to(args.device)
                train_vid_features, train_spec_features, _, train_text_features = default_model(
                    train_video_inputs, train_aug_time_inputs, train_text_inputs)
            elif args.model in {"TransformerV4", "Chronos"}:
                train_aug_time_inputs1 = augmenter.forward("no", train_time_loc_inputs)
                train_aug_time_inputs2 = augmenter.forward("no", train_time_loc_inputs)
                train_vid_features, train_spec_features, _, train_text_features = default_model(
                    train_video_inputs, train_aug_time_inputs1, train_text_inputs, train_aug_time_inputs2)
            elif args.model == "UniMTS":
                aug_time_inputs = augmenter.forward("no", train_time_loc_inputs)
                aug_time_inputs = aug_time_inputs["chest"]["imu"].unsqueeze(-1).to(args.device)
                train_vid_features, train_spec_features, _, train_text_features = default_model(train_video_inputs, aug_time_inputs, train_text_inputs)
            elif args.model == "Transformer":
                train_aug_time_inputs1 = augmenter.forward("no", train_time_loc_inputs)
                train_vid_features, (train_spec_features, _), _, train_text_features = default_model(
                    train_video_inputs, train_aug_time_inputs1, train_text_inputs)

            if args.model in {"TransformerV4", "Chronos", "Transformer"}:
                train_spec_features = train_spec_features[1]  # [batch_size, D]
            if not args.no_video:
                train_vid_features = train_vid_features[1]  # [batch_size, D]
            if not args.no_text:
                train_text_features = train_text_features[1]  # [batch_size, D]

            all_train_spec_features.append(train_spec_features.cpu())
            if not args.no_video:
                all_train_vid_features.append(train_vid_features.cpu())
            if not args.no_text:
                all_train_text_features.append(train_text_features.cpu())
                all_train_txt_paths.extend(train_txt_paths)

    # Concatenate all train features
    all_train_spec_features = torch.cat(all_train_spec_features, dim=0).to(args.device)
    if not args.no_video:
        all_train_vid_features = torch.cat(all_train_vid_features, dim=0).to(args.device)
    if not args.no_text:
        all_train_text_features = torch.cat(all_train_text_features, dim=0).to(args.device)

    # ===== Process test batch =====
    with torch.no_grad():
        for test_inputs, test_label_id, test_txt_paths in tqdm(test_dataloader, desc="Processing test data"):
            test_video_inputs, test_time_loc_inputs, test_text_inputs = test_inputs

            # Move test inputs to device
            if not args.no_video:
                for loc in args.dataset_config["video"]["location_names"]:
                    for mod in args.dataset_config["video"]["modality_names"]:
                        test_video_inputs[loc][mod] = test_video_inputs[loc][mod].to(args.device)
            if not args.no_text:
                for loc in args.dataset_config["text"]["location_names"]:
                    for mod in args.dataset_config["text"]["modality_names"]:
                        if not args.short_text:
                            test_text_inputs[loc][mod] = test_text_inputs[loc][mod].to(args.device)
                        else:
                            for key in test_text_inputs[loc][mod].keys():
                                test_text_inputs[loc][mod][key] = test_text_inputs[loc][mod][key].to(args.device)

            # Get test features
            if args.model in {"RNN", "ImageBind", "NLS"}:
                test_aug_time_inputs = test_time_loc_inputs["chest"]["imu"].to(args.device)
                test_vid_features, test_spec_features, _, test_text_features = default_model(
                    test_video_inputs, test_aug_time_inputs, test_text_inputs)
            elif args.model in {"TransformerV4", "Chronos"}:
                test_aug_time_inputs1 = augmenter.forward("no", test_time_loc_inputs)
                test_aug_time_inputs2 = augmenter.forward("no", test_time_loc_inputs)
                test_vid_features, test_spec_features, _, test_text_features = default_model(
                    test_video_inputs, test_aug_time_inputs1, test_text_inputs, test_aug_time_inputs2)
            elif args.model == "UniMTS":
                test_aug_time_inputs = augmenter.forward("no", test_time_loc_inputs)
                test_aug_time_inputs = test_aug_time_inputs["chest"]["imu"].unsqueeze(-1).to(args.device)
                test_vid_features, test_spec_features, _, test_text_features = default_model(
                    test_video_inputs, test_aug_time_inputs, test_text_inputs)
            elif args.model == "Transformer":
                test_aug_time_inputs1 = augmenter.forward("no", test_time_loc_inputs)
                test_vid_features, (test_spec_features, _), _, test_text_features = default_model(
                    test_video_inputs, test_aug_time_inputs1, test_text_inputs)

            if args.model in {"TransformerV4", "Chronos", "Transformer"}:
                test_spec_features = test_spec_features[1]  # [batch_size, D]
            if not args.no_video:
                test_vid_features = test_vid_features[1]  # [batch_size, D]
            if not args.no_text:
                test_text_features = test_text_features[1]  # [batch_size, D]

            # Randomly select one IMU and one video feature from test batch
            batch_size = test_spec_features.shape[0]
            random_idx_imu = torch.randint(0, batch_size, (1,)).item()

            selected_imu = test_spec_features[random_idx_imu]  # [D]
            random_idx_video = torch.randint(0, batch_size, (1,)).item()
            selected_video = test_vid_features[random_idx_video]  # [D]

            # Fuse features with 0.5 weight each
            fused_feature = 0.5 * selected_imu + 0.5 * selected_video  # [D]
            fused_feature = fused_feature.unsqueeze(0)  # [1, D]

            # Retrieve matches from all train samples
            if not args.no_text:
                # Calculate similarities with all train text features
                similarities = similarity_func(fused_feature, all_train_text_features)  # [num_train]

                # Get top-k matches (k=50)
                top_k = min(10, len(all_train_txt_paths))
                top_scores, top_indices = torch.topk(similarities, k=top_k)

                # Prepare result entry
                result_entry = {
                    'query': {
                        'imu_path': test_txt_paths[random_idx_imu],
                        'video_path': test_txt_paths[random_idx_video],
                        # 'imu_label': label_list.get(test_txt_paths[random_idx_imu].replace(".pt", ".pth")),
                        # 'video_label': label_list.get(test_txt_paths[random_idx_video].replace(".pt", ".pth")),
                    },
                    'matches': [
                        {
                            'rank': i+1,
                            'path': all_train_txt_paths[idx],
                            'label': label_list.get(all_train_txt_paths[idx].replace(".pt", ".pth")),
                            'score': float(score),
                        }
                        for i, (score, idx) in enumerate(zip(top_scores, top_indices))
                    ],
                }
                fusion_results.append(result_entry)

    # Save all results to file with improved formatting
    output_path = "/home/chenyatong/code/ragresults/egoexo4dtest_cross_modal_retrieval_results.json"
    # Enhanced JSON saving with better formatting
    class NumpyEncoder(json.JSONEncoder):
        def default(self, obj):
            if isinstance(obj, np.ndarray):
                return obj.tolist()
            if isinstance(obj, torch.Tensor):
                return obj.cpu().numpy().tolist()
            return super().default(obj)

    with open(output_path, 'w') as f:
        json.dump(fusion_results, f, cls=NumpyEncoder, indent=2, ensure_ascii=False)

    print(f"\nSaved cross-modal retrieval results to: {output_path}")
    print(f"Total queries processed: {len(fusion_results)}")
    print(f"Top matches per query: {len(fusion_results[0]['matches']) if fusion_results else 0}")

    return fusion_results


