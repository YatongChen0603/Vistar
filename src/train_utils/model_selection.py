from models.TransformerV4_CMC import TransformerV4_CMC
from models.ViViT import Video_Mlp
from models.Text_Mlp import Text_Mlp
# Cross-Modal Learning utils
from models.CLIPModules import CLIP

# loss functions
from models.loss import (
    CLIPLoss,
    RetrievalLoss
)

def init_cross_mod_backbone_models(args):
    """Automatically select the model according to args."""
    # ! Video
    video_backbone = Video_Mlp(args)
    # !IMU
    imu_backbone = TransformerV4_CMC(args)
    # !Text
    text_backbone = Text_Mlp(args)

    # move the model to the device
    video_backbone = video_backbone.to(args.device)
    imu_backbone = imu_backbone.to(args.device)
    text_backbone = text_backbone.to(args.device)

    return video_backbone, imu_backbone, text_backbone, None

def init_pretrain_framework(args, backbone_model):
    """
    Initialize the pretraining framework according to args.
    """
    default_model = CLIP(args, backbone_model)
    default_model = default_model.to(args.device)
    return default_model


def init_loss_func(args):
    """Initialize the loss function according to the config."""

    loss_func = CLIPLoss(args).to(args.device)
    retrieval_loss_func = RetrievalLoss(args).to(args.device)
    return loss_func, retrieval_loss_func

