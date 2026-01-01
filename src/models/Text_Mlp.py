# https://github.com/mx-mark/VideoTransformer-pytorch/blob/main/transformer.py
import torch
import torch.nn as nn
import torch.nn.functional as F
from models.TransformerModules import Mlp, Attention, TemporalSegmentModelShortText, QKVAttentionFusion, TemporalSegmentModel


class Text_Mlp(nn.Module):
    """
    Mlp for processing VLM output
    """

    def __init__(self, args) -> None:
        """
        Mlp constructor

        Parameters
        ----------
        args:
            list of configuration
        """
        super().__init__()
        self.args = args
        self.modalities = args.dataset_config["text"]["modality_names"]
        self.locations = args.dataset_config["text"]["location_names"]
        self.config = args.dataset_config["text"]
        self.feature_length = args.dataset_config["text"]["feature_length"]
        self.avgpool = nn.AdaptiveAvgPool1d(1)
        self.norm_layer = nn.LayerNorm

        self.init_encoder(args)

        optim_config = {}
        optim_config["params"] = self.temp_layer.parameters()

        optim_config["lr"] = args.dataset_config["text"]["mlp_lr"]
        self.optim_config = optim_config

        for loc in self.locations:
            for mod in self.modalities:
                self.initialize_weights(loc, mod)

    def init_encoder(self, args):
        self.temp_layer = nn.ModuleDict()
        # self.fusion_layer = QKVAttentionFusion(hidden_dim=self.config["fc_dim"])
        for loc in self.locations:
            self.temp_layer[loc] = nn.ModuleDict()
            for mod in self.modalities:
               self.temp_layer[loc][mod] = TemporalSegmentModel(input_dim=self.feature_length[mod])
                    # self.temp_layer[loc][mod] = Mlp(self.feature_length[mod], self.feature_length[mod]//2, self.config["fc_dim"])
        self.sample_dim = self.config["fc_dim"]
        self.class_layer = nn.Sequential(
                nn.Linear(self.sample_dim, self.config["fc_dim"]),
                nn.GELU(),
                nn.Linear(self.config["fc_dim"], self.args.dataset_config[self.args.task]["num_classes"]),
            )
    def initialize_weights(self, loc, mod):
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            # we use xavier_uniform following official JAX ViT:
            torch.nn.init.xavier_uniform_(m.weight)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0.0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0.0)
            nn.init.constant_(m.weight, 1.0)

    def forward_encoder(self, x, modalities_to_process, class_head=True, extract_target=False):

        # assert len(modalities_to_process)  == 1
        # assert len(self.locations) == 1

        mod_loc_features = {mod: [] for mod in modalities_to_process}
        for loc in self.locations:
            for mod in modalities_to_process:
                x[loc][mod] = x[loc][mod].float()
                output = self.temp_layer[loc][mod](x[loc][mod])
                mod_loc_features[mod].append(output)
        for mod in modalities_to_process:
            mod_loc_features[mod] = torch.cat(mod_loc_features[mod], dim=1)

        if len(modalities_to_process) == 1:
            mod_loc_features = mod_loc_features[modalities_to_process[0]]


        if not class_head:
            return mod_loc_features # 如果只用cls的话，两部分一致
        else:
            logits = self.class_layer(mod_loc_features)
            return logits


    def forward(self, x, extract_target=False, class_head=True, proj_head=False, decoding=True):
        modalities_to_process = ["temp"]
        if class_head:
            """Finetuning the classifier"""
            logits = self.forward_encoder(x, modalities_to_process, class_head=class_head)
            return logits
        else:
            """Pretraining the framework"""
            if self.args.train_mode != "generative":
                mod_embeddings = self.forward_encoder(x, modalities_to_process, class_head=class_head)
                return mod_embeddings
            else:
                raise NotImplementedError("Generative mode not implemented yet")
