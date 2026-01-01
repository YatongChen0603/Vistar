import os
import argparse
import numpy as np

from params.output_paths import set_model_weight_file, set_output_paths, set_model_weight_folder
from params.params_util import *
from input_utils.yaml_utils import load_yaml


def parse_base_args(option="train"):
    """
    Parse the args.
    """
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "-debug",
        type=str,
        default="true",
        help="Whether tbe current execution is for debugging.",
    )
    parser.add_argument(
        "-tag",
        type=str,
        default=None,
        help="The tag of execution, for record only.",
    )

    # dataset config
    parser.add_argument(
        "-dataset",
        type=str,
        default="NIO",
        help="Dataset to evaluate.",
    )
    parser.add_argument(
        "-task",
        type=str,
        default=None,
        help="The downstream task to evaluate.",
    )
    parser.add_argument(
        "-model",
        type=str,
        default="TransformerV3",
        help="The backbone classification model to use.",
    )

    parser.add_argument(
        "-vedio_model",
        type=str,
        default="None",
        help="The backbone classification model to use.",
    )

    parser.add_argument(
        "-text_model",
        type=str,
        default="None",
        help="The backbone classification model to use.",
    )

    # training and inference mode
    parser.add_argument(
        "-learn_framework",
        type=str,
        default="no",
        help="No/Contrastive/Predictive/Reconstructive learning framework to use",
    )
    parser.add_argument(
        "-stage",
        type=str,
        default="pretrain",
        help="The pretrain/finetune, used for foundation model only.",
    )
    parser.add_argument(
        "-rag_model",
        type=str,
        default="SensingRAG",
        help="SensingRAG/MiRAG, used for foundation model only.",
    )

    parser.add_argument(
        "-cross_dataset",
        type=str,
        default="None",
        help="The used mode for model inference (original).",
    )
    parser.add_argument(
        "-label_ratio",
        type=float,
        default=1.0,
        help="Only used in supervised training or finetune stage, specify the ratio of labeled data.",
    )
    parser.add_argument(
        "-finetune_run_id",
        type=int,
        default=None,
        help="For finetuning with label ratio < 1, we run multiple times",
    )
    parser.add_argument(
        "-n_neighbors",
        type=int,
        default=5,
        help="For finetuning with label ratio < 1, we run multiple times",
    )
    parser.add_argument(
        "-fewshot_num",
        type=int,
        default=1,
        help="For finetuning with label ratio < 1, we run multiple times",
    )
    # inference and test options
    parser.add_argument(
        "-inference_mode",
        type=str,
        default="original",
        help="The used mode for model inference (original).",
    )
    parser.add_argument(
        "-test_mode",
        type=str,
        default="finetune",
        help="Whether to finetune the model or evaluate KNN model",
    )

    # used for separate training and inference
    parser.add_argument(
        "-miss_modalities",
        type=str,
        default=None,
        help="Specify the unused modalities separated by ,",
    )

    # weight path
    parser.add_argument(
        "-model_weight",
        type=str,
        default=None,
        help="Specify the model weight path to evaluate.",
    )

    parser.add_argument(
        "-file",
        type=str,
        default=None,
        help="The model dict file, used for retrieval_test only",
    )

    # hardware config
    parser.add_argument(
        "-batch_size",
        type=int,
        default=None,
        help="Specify the batch size for training.",
    )
    parser.add_argument(
        "-test_batch",
        type=int,
        default=None,
        help="Specify the batch size for testing.",
    )
    parser.add_argument(
        "-retrieval_batch_size",
        type=int,
        default=None,
        help="Specify the batch size for retrieval test.",
    )
    parser.add_argument(
        "-gpu",
        type=int,
        default=0,
        help="Specify which GPU to use.",
    )

    # specify whether to show detailed logs
    parser.add_argument(
        "-verbose",
        type=str,
        default="false",
        help="Whether to show detailed logs.",
    )
    parser.add_argument(
        "-count_range",
        type=str,
        default="false",
        help="Whether to count value range.",
    )

    # balanced sampling for the training data
    parser.add_argument(
        "-balanced_sample",
        type=str,
        default="true",
        help="Whether to perform balanced sampling on classes.",
    )

    args = parser.parse_args()

    # set option first
    args.option = option

    return args
