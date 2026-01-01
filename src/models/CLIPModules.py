import torch
import torch.nn as nn
import torch.nn.functional as F

class CLIP(nn.Module):
    """
    http://arxiv.org/abs/2103.00020
    """

    def __init__(self, args, backbones):
        """
        dim: feature dimension (default: 256)
        mlp_dim: hidden dimension in MLPs (default: 4096)
        T: softmax temperature (default: 1.0)
        """
        super(CLIP, self).__init__()

        self.args = args
        self.config = args.dataset_config["CLIP"]

        # build encoders
        self.video_backbone = backbones[0]
        self.spectrogram_backbone = backbones[1]
        self.text_backbone = backbones[2]

        # projection head
        self.video_projector = nn.Linear(self.video_backbone.config["fc_dim"], self.config["emb_dim"], bias=False)
        self.spectrogram_projector = nn.Linear(self.spectrogram_backbone.config["fc_dim"], self.config["emb_dim"], bias=False)
        self.text_projector = nn.Linear(self.text_backbone.config["fc_dim"], self.config["emb_dim"], bias=False)


    def forward(self, video_input, spectrogram_input, text_input, spectrogram_input2=None):
        """
        Input:
            video_input: Input of the video.
            spectrogram_input: Input of the spectrogram.
        Output:
            video_features: Projected video features.
            spectrogram_features: Projected spectrogram features.
        """
        # compute features
        if self.args.stage=="finetune":
            video_logits, imu_logits, text_logits = None, None, None
            if not self.args.no_video:
                video_logits = self.video_backbone(video_input, class_head=True)
            if not self.args.no_text:
                text_logits = self.text_backbone(text_input, class_head=True)
            if self.args.model in {"TransformerV4", "Transformer", "Chronos"}:
                imu_logits  = self.spectrogram_backbone(spectrogram_input, class_head=True)
            return video_logits, imu_logits, text_logits
        else:
            video_features = self.video_backbone(video_input, class_head=False)
            video_features = F.normalize(self.video_projector(video_features), p=2, dim=1)
            video_cls_features = video_features.mean(dim=1)

            spectrogram_features = self.spectrogram_backbone(spectrogram_input, class_head=False)
            spectrogram_features2 = self.spectrogram_backbone(spectrogram_input2, class_head=False)
            spectrogram_features[1] = F.normalize(self.spectrogram_projector(spectrogram_features[1]), p=2, dim=1)
            spectrogram_features2[1] = F.normalize(self.spectrogram_projector(spectrogram_features2[1]), p=2, dim=1)

            text_features = self.text_backbone(text_input, class_head=False)
            text_features = F.normalize(self.text_projector(text_features), p=2, dim=1)
            text_cls_features = text_features.mean(dim=1)
            text_mask = text_input["chest"]["temp"]

            return [video_features, video_cls_features], spectrogram_features, spectrogram_features2, [text_features, text_cls_features, text_mask]

