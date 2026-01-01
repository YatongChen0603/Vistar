import os
import torch
import logging

from params.output_paths import find_most_recent_weight
from params.params_util import get_train_mode


def load_model_weight(model, weight_file, load_class_layer=True):
    """Load the trained model weight into the model.

    Args:
        model (_type_): _description_
        weight_file (_type_): _description_
    """
    trained_dict = torch.load(weight_file)
    model_dict = model.state_dict()
    for k, v in trained_dict.items():
        if k in model_dict:
            print(k)
    if load_class_layer:
        load_dict = {k: v for k, v in trained_dict.items() if k in model_dict}
    else:
        load_dict = {k: v for k, v in trained_dict.items() if k in model_dict and "class_layer" not in k}
    model_dict.update(load_dict)
    model.load_state_dict(model_dict)

    return model

def load_cross_modal_model_weight(model1, model2, weight_file, load_class_layer=True):
    """Load the trained model weight into the model.

    Args:
        model (_type_): _description_
        weight_file (_type_): _description_
    """
    trained_dict = torch.load(weight_file)
    model1_dict = model1.state_dict()
    model2_dict = model2.state_dict()
    if load_class_layer:
        load1_dict = {k: v for k, v in trained_dict.items() if k in model1_dict}
        load2_dict = {k: v for k, v in trained_dict.items() if k in model2_dict}
    else:
        load1_dict = {k: v for k, v in trained_dict.items() if k in model1_dict and "class_layer" not in k}
        load2_dict = {k: v for k, v in trained_dict.items() if k in model2_dict and "class_layer" not in k}
    model1_dict.update(load1_dict)
    model1.load_state_dict(model1_dict)
    model2_dict.update(load2_dict)
    model2.load_state_dict(model2_dict)

    return model1, model2


def load_feature_extraction_weight(args, model):
    """
    Only load the feature extraction parameters for fusion-based pretraining.
    NOTE: The feature extract weight is assumed to be pretrained with a contrastive framework.
    """
    config = args.dataset_config[args.learn_framework]

    # find pretrained weight for feature extraction part
    feature_learn_framework = config["feature_learn_framework"]
    newest_id, newest_weight_path = find_most_recent_weight(
        args.debug, args.dataset, args.model, get_train_mode(feature_learn_framework), feature_learn_framework
    )
    if newest_id < 0:
        raise Exception(f"No pretrained weight for feature extraction part found for {feature_learn_framework}.")
    logging.info(f"=\tLoading pretrained weight for feature extraction from: {newest_weight_path}")
    most_recent_weight = os.path.join(newest_weight_path, f"{args.dataset}_{args.model}_pretrain_best.pt")
    trained_dict = torch.load(most_recent_weight)

    # find the modality specific layers
    load_dict = {}
    modalities = args.dataset_config["modality_names"]
    model_dict = model.backbone.state_dict()
    for k, v in trained_dict.items():
        if k in model_dict:
            for mod in modalities:
                if mod in k:
                    load_dict[k] = v

    # load the feature extraction part
    model_dict.update(load_dict)
    model.backbone.load_state_dict(model_dict)

    # no grad for loaded parameters
    # for name, param in model.backbone.named_parameters():
    #     if name in load_dict:
    #         param.requires_grad = False

    return model


def set_learnable_params_finetune(args, classifier):
    """
    Set the learnable parameters for fine-tuning.
    """
    learnable_parameters = []
    if args.cross_dataset != "None":
        # For cross-dataset finetuning, we only train the projector and spectrogram layers
        for name, param in classifier.named_parameters():
            if "projector" in name or "spectrogram" in name:
                param.requires_grad = True
                learnable_parameters.append(param)
            else:
                param.requires_grad = False
        return learnable_parameters
    elif args.stage == "fewshot":
        for name, param in classifier.named_parameters():
            param.requires_grad = True
            learnable_parameters.append(param)

    return learnable_parameters


def freeze_patch_embedding(args, default_model):
    """
    Freeze the patch embedding layaer.
    """
    if "Fusion" not in args.learn_framework:
        if args.learn_framework in {"CLIP"}:
            for name, param in default_model.video_backbone.named_parameters():
                if "patch_embd" in name:
                    param.requires_grad = False
            for name, param in default_model.spectrogram_backbone.named_parameters():
                if "patch_embd" in name:
                    param.requires_grad = False
        else:
            for name, param in default_model.backbone.named_parameters():
                if "patch_embed" in name:
                    param.requires_grad = False

    return default_model
