import os
import torch
import logging
import random
import numpy as np

from torch.utils.data import DataLoader
from input_utils.MMDataset import MMDataset
from input_utils.yaml_utils import load_yaml
from torch.utils.data import Sampler, BatchSampler


def create_dataloader(dataloader_option, args, batch_size=64, workers=5):
    """create the dataloader for the given data path.

    Args:
        option (_type_): training, validation, testing dataset
        data_path (_type_): _description_
        workers (_type_): _description_
    """
    # select the index file
    label_ratio = 1
    if dataloader_option == "train":
        if args.train_mode not in {"supervised"} and args.stage == "pretrain":
            """self-supervised training"""
            index_file = args.dataset_config["pretrain_index_file"]
        else:
            """supervised training"""
            index_file = args.dataset_config[args.task]["train_index_file"]
            label_ratio = args.label_ratio
    elif dataloader_option == "val":
        index_file = args.dataset_config[args.task]["val_index_file"]
    else:
        index_file = args.dataset_config[args.task]["test_index_file"]

    dataset = MMDataset(args, index_file)
    batch_size = min(batch_size, len(dataset))

    # define the dataloader with weighted sampler for training
    dataloader = DataLoader(
            dataset, batch_size=batch_size, shuffle=True, num_workers=workers
        )
    return dataloader


class BatchSeqSampler(Sampler):
    def __init__(self, args, batch_size, dataset):
        self.dataset = dataset
        self.args = args
        self.subseq_batch_size = batch_size // args.dataset_config["seq_len"]
        self.subseq_count = len(self.dataset.subseqs)
        self.subseq_indices = list(range(self.subseq_count))

    def __iter__(self):
        """
        Randomly sample a subset of subsequences, and return the list of contained sample indices.
        """
        random.shuffle(self.subseq_indices)

        # trunk data and concat samples of subsequences
        for batch_id in range(0, self.subseq_count, self.subseq_batch_size):
            batch_sample_indices = []
            batch_subseqs = [
                self.dataset.subseqs[subseq_id]
                for subseq_id in self.subseq_indices[batch_id : batch_id + self.subseq_batch_size]
            ]
            for subseq in batch_subseqs:
                batch_sample_indices.extend(self.dataset.subseq_to_sample_idx[subseq])

            yield batch_sample_indices

    def __len__(self):
        return np.ceil(self.subseq_count / self.subseq_batch_size).astype(int)

class VideoClipSampler(Sampler):
    def __init__(self, dataset, batch_size):
        self.dataset = dataset
        self.batch_size = batch_size
        self.video_ids = dataset.unique_video_ids
        self.clip_counts = {vid: len(dataset.video_id_to_samples[vid]) for vid in self.video_ids}
        self.max_clips = max(self.clip_counts.values())  # 应该是20

        # 确保batch_size等于video id的数量
        assert len(self.video_ids) == batch_size, "Batch size must equal number of video IDs"

        # 为每个video id创建样本索引列表
        self.video_sample_indices = {}
        for vid in self.video_ids:
            # 获取该video id对应的所有样本在原始dataset中的索引
            sample_paths = self.dataset.video_id_to_samples[vid]
            indices = [self.dataset.samples.index(path) for path in sample_paths]
            self.video_sample_indices[vid] = indices

    def __iter__(self):
        # 对于每个clip位置(0-19)
        for clip_pos in range(self.max_clips):
            batch_indices = []
            # 对于每个video id
            for vid in self.video_ids:
                # 如果该video id有足够多的clips
                if clip_pos < self.clip_counts[vid]:
                    # 获取该video id在clip_pos位置的样本索引
                    batch_indices.append(self.video_sample_indices[vid][clip_pos])
                else:
                    # 如果没有足够多的clips，可以随机选择一个已有的clip
                    batch_indices.append(np.random.choice(self.video_sample_indices[vid]))

            yield batch_indices

    def __len__(self):
        return self.max_clips  # 返回20，因为有20个clips