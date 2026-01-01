import torch
import torch.nn as nn
import torch.nn.functional as F

class CLIPLoss(nn.Module):
    def __init__(self, args):
        super(CLIPLoss, self).__init__()
        self.config = args.dataset_config[args.learn_framework]
        self.temperature = args.dataset_config[args.learn_framework]["temperature"]
        self.criterion = nn.CrossEntropyLoss(reduction="mean")
        self.similarity_f = nn.CosineSimilarity(dim=1)
        self.args = args

    def forward_sim(self, z_i, z_j):
        """
        We do not sample negative examples explicitly.
        Instead, given a positive pair, similar to (Chen et al., 2017), we treat the other 2(N − 1)
        augmented examples within a minibatch as negative examples.
        """
        batch_size = z_i.shape[0]
        # print(z_i.shape)
        # print(z_j.shape)
        logits = torch.mm(z_i, z_j.t()) * torch.exp(torch.tensor(self.temperature))
        labels = torch.arange(batch_size).to(z_i.device)
        loss_i = self.criterion(logits, labels)
        loss_j = self.criterion(logits.t(), labels)

        loss = (loss_i + loss_j) / 2

        return loss, logits

    def local_align_loss(self, video_segments, text_segments):
        """
        video_segments: [B, 5, D]
        text_segments: [B, 5, D]
        """
        B, num_segments, D = video_segments.shape
        sim_matrix = torch.bmm(video_segments, text_segments.transpose(1, 2)) * torch.exp(torch.tensor(self.temperature))
        labels = torch.arange(num_segments, device=video_segments.device).repeat(B, 1)  # [B, 5]

        loss_v2t = F.cross_entropy(sim_matrix, labels)
        loss_t2v = F.cross_entropy(sim_matrix.transpose(1, 2), labels)
        loss_local = (loss_v2t + loss_t2v) / 2
        global_similarity_matrix = None

        return loss_local, global_similarity_matrix

    def forward(self, video_features, imu_features1, imu_features2, text_features, idx):
        loss_imu2text, loss_video2imu, loss_video2text, loss_imu = 0, 0, 0, 0

        imu_features1, imu_global1 = imu_features1
        imu_features2, imu_global2 = imu_features2
        video_features, video_global = video_features
        text_features, text_global, segment_mask = text_features

        loss_video2imu_local, sim_video2imu = self.local_align_loss(video_features, imu_features1)# *100.0
        loss_video2imu_global, sim_video2imu = self.forward_sim(video_global, imu_global1)#+self.forward_geometric_loss(video_global, imu_global1)
        loss_video2imu = loss_video2imu_local + loss_video2imu_global

        # !CLIP loss for video-text and imu-text
        loss_video2text_local, sim_video2text = self.local_align_loss(video_features, text_features)
        loss_video2text_global, sim_video2text = self.forward_sim(video_global, text_global)# +self.forward_geometric_loss(video_global, text_global)
        loss_video2text = loss_video2text_local + loss_video2text_global


        loss_imu2text_local, sim_imu2text = self.local_align_loss(imu_features1, text_features)# *100.0
        loss_imu2text_global, sim_imu2text = self.forward_sim(imu_global1, text_global)# +self.forward_geometric_loss(imu_global1, text_global)
        loss_imu2text = loss_imu2text_local + loss_imu2text_global

        loss = self.config["imu_video_loss_weight"]*loss_video2imu + self.config["video_text_loss_weight"]*loss_video2text + self.config["imu_text_loss_weight"]*loss_imu2text + loss_imu#  + cross_modal_distillation_loss #+ loss_imu#  + loss_consistency + loss_center
        # print(loss)
        return loss

class RetrievalLoss(nn.Module):
    def __init__(self, args):
        super(RetrievalLoss, self).__init__()
        self.criterion = nn.CrossEntropyLoss(reduction="sum")
        self.args = args

    def forward(self, sim_all, idx=None):
        """
        sim_all: similarity matrix for retrieval, shape(B, B)
        """
        batch_size = sim_all.shape[0]

        labels = torch.arange(batch_size).to(sim_all.device)
        loss_i = self.criterion(sim_all, labels)
        loss_j = self.criterion(sim_all.t(), labels)

        loss = (loss_i + loss_j) / 2

        return loss