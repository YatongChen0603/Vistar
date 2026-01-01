import torch
from torch.utils.data import Dataset, DataLoader
import torch.nn.functional as F
import cv2
import torch


LABEL_ID = {'sitting_down': 0,
'pocket_out': 1,
'standing': 2,
'closing': 3,
'pushing': 4,
'walking': 5,
'pulling': 6,
'picking_up': 7,
'sitting': 8,
'carrying': 9,
'drinking': 10,
'using_phone': 11,
'talking_on_phone': 12,
'pointing': 13,
'pocket_in': 14,
'transferring_object': 15,
'talking': 16,
'fall': 17,
'throwing': 18,
'opening': 19,
'jumping': 20,
'carrying_light': 21,
'looking_around': 22,
'standing_up': 23,
'Carrying_light': 21,
'waving_hand': 25,
'crouching': 26,
'kicking': 27,
'using_pc': 28,
'running': 29,
'checking_time': 30,
'entering': 31,
'setting_down': 32,
'loitering': 33,
'exiting': 34,
'carrying_heavy': 35}

class MMDataset(Dataset):
    def __init__(self, args, index_file):
        self.args = args
        self.samples = self._load_index(index_file)
        self._init_metadata()
        self._precompute_paths()

    def _load_index(self, path):
        """快速加载索引文件"""
        return [line.strip() for line in open(path) if line.strip()]

    def _init_metadata(self):
        """预加载所有元数据"""
        self.locations = self.args.dataset_config["location_names"]
        self.modalities = self.args.dataset_config["modality_names"]
        self.video_locations = self.args.dataset_config["video"]["location_names"]
        self.video_modalities = self.args.dataset_config["video"]["modality_names"]
        self.text_locations = self.args.dataset_config["text"]["location_names"]
        self.text_modalities = self.args.dataset_config["text"]["modality_names"]
    def _precompute_paths(self):
        """预计算所有文件路径"""
        self.imu_paths = []
        self.txt_paths = []
        for path in self.samples:
            self.txt_paths.append(path.replace("_qwen.pth", ".txt"))
            new_parts = path.replace("cam1_", "").replace("cam2_", "").replace("_qwen.pth", ".pt").split('/')
            new_parts[-2] = new_parts[-2] + "_merged"
            output_path = "/".join(new_parts)
            self.imu_paths.append(output_path)

    # @lru_cache(maxsize=5000)
    def _load_feature(self, path):
        """带缓存的特征加载"""
        # print(path)
        return torch.load(path, map_location='cpu', mmap=True)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        imu_data = self._load_feature(self.imu_paths[idx])
        multimodal_features = self._load_feature(self.samples[idx])

        # !Scene Label
        if self.args.task == "cross_modal_retrieval":
            label_id = imu_data["label"]
            if label_id.item() == 24:
                label_id = torch.tensor(21).long()  # 将 'Carrying_light' 替换为 'carrying_light'
        elif self.args.task == "subject_classification":
            label_str = self.samples[idx].split("subject")[1].split("_")[0]
            label_id = int(label_str) - 1  # 假设标签从 1 开始
            label_id = torch.tensor(label_id).long()  # 转换为张量
        elif self.args.task == "scene_classification":
            label_str = self.samples[idx].split("scene")[1].split("_")[0]
            label_id = int(label_str) - 1  # 假设标签从 1 开始
            label_id = torch.tensor(label_id).long()  # 转换
        # !IMU
        imu_tensor = imu_data["data"]

        # !Video
        video_tensor_temp = multimodal_features["video"]
        video_tensor_temp = torch.tensor(video_tensor_temp.squeeze(dim=0))

        # !Text
        text_tensor_temp = torch.tensor(torch.cat(multimodal_features["text"], dim=1))  # [1, T, D] -> [T, D]
        T = text_tensor_temp.shape[1]
        max_timestep = 25
        if T > max_timestep:
            text_tensor_temp = text_tensor_temp[:, :max_timestep, ...]
            T = max_timestep

        pad_length = max_timestep - T
        text_tensor_temp = F.pad(
            text_tensor_temp,
            (0, 0, 0, pad_length),
            mode="constant",
            value=0
        ).squeeze(dim=0)

        # !匹配dict的输入形式
        imu_data = {}
        video_data = {}
        text_data = {}

        for loc in self.locations:
            imu_data[loc] = {}
            for mod in self.modalities:
                imu_data[loc][mod] = imu_tensor


        for loc in self.video_locations:
            video_data[loc] = {}
            video_data[loc]["cls"] = video_tensor_temp
            video_data[loc]["temp"] = video_tensor_temp


        for loc in self.text_locations:
            text_data[loc] = {}
            text_data[loc]["cls"] = text_tensor_temp
            text_data[loc]["temp"] = text_tensor_temp

        return [video_data, imu_data, text_data], label_id, self.txt_paths[idx]  # 添加video_id到返回值