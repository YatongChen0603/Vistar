# Vistar

Code for **Vistar: Enhancing the Perception Capability of LLMs under Imprecise IMU-Text Alignment** (KDD 2026, [doi](https://doi.org/10.1145/3770854.3780181)).

`src/Online-rag/memory/data_profiler.py` belongs to the journal extension **Echo: Empowering Language Foundation Models with IMU-Sensing Capability via Accumulated Multi-Modal Memory**.

## Overview

![Overview](assets/overview.png)

- `src/`: Stage 1, video-bridged IMU/text alignment. Swin-based IMU encoder, MLP video/text encoders, CLIP-style contrastive training.
- `src/Online-rag/MM2021/build_imu_graph.py`: IMU-IMU graph construction for Stage 2 RAG.
- `src/Online-rag/prompts.py`: the video-description prompts and the RAG generation prompt.
- `src/Online-rag/memory/data_profiler.py`: Echo's automatic hyperparameter derivation for the memory.

## Stage 1: alignment

```bash
pip install -r requirements.txt
cd src
python train_retrieval.py -dataset MM2021 -learn_framework CLIP -stage pretrain \
  -model TransformerV4 -vedio_model Mlp -text_model Mlp \
  -batch_size 256 -test_batch 256 -gpu 0
```

Dataset paths and encoder sizes are in `src/data/<dataset>.yaml`. `src/retrieval_test.py` reports Recall@K (video2imu, video2text, imu2text, imuvideo2text) and exports the top-K candidates per query for Stage 2.

## Stage 2: graph-enhanced RAG

Nodes are the top-K retrieved IMU signals. Edge weight

```
w_ij = λ · cos(n_i, n_j) + (1 − λ) / (1 + DTW(n_i, n_j))
```

An edge is kept if `w_ij > τ_w`. The center node and up to `N` one-hop neighbors are serialized into the prompt.

```bash
cd src/Online-rag/MM2021
python build_imu_graph.py --match_results match_results.json --val_index val_index.txt --imu_dir /path/to/imu \
  --output imu_graph.json --alpha 0.6 --sim_threshold 0.3 --top_neighbors 5 --workers 8
```

| Parameter | Flag | Default |
|---|---|---|
| λ | `--alpha` | 0.6 |
| τ_w | `--sim_threshold` | 0.3 |
| N | `--top_neighbors` | 5 |


## Prompts

All prompts are in `src/Online-rag/prompts.py`.

Video → text (Qwen2.5-VL), Ego4D:

```
You are given a corresponding first-person (egocentric) video, captured from a camera mounted on the head.
Describe the situation of the head and body according to the height and orientation of the camera in only one sentence.
For example:
Inferred body actions (e.g., walking and watching phone, turning, standing, sitting and watching TV, bending down and brushing)
```

Ego-Exo4D:

```
The input video includes four exo-vision cameras and three ego-vision cameras.
Describe the fine-grained action as time series in the given video in one sentence. Do not describe any visual information.
For example:
The person is walking, then stops to pick up an object, and finally exits.
```

MM2021 (the activity label is given):

```
You are given a video including the activity: {label}.
Describe the fine-grained action as time series in the given video in one sentence. Do not describe any visual information.
For example:
The person is walking, then stops to pick up an object, and finally exits.
```

UESTC (smart-glasses video, the activity label is given): a longer head-motion prompt with rules and examples, see `VIDEO_PROMPTS["UESTC"]` in `src/Online-rag/prompts.py`.

IMU query → description (Qwen3, `enable_thinking=False`):

```
Summarize the action in one sentence based on these IMU signal descriptions with cosine similarity. Don't output the thinking process. Only output the final answer.
1. {candidate 1 text} The similarity is {sim_1}.
...
10. {candidate 10 text} The similarity is {sim_10}.
Use text {center_node} as the center text.
The query signal is similiar with these signals, the corresponding text ids are: {neighbors}.
```

## AutoTune (Echo)

`src/Online-rag/memory/data_profiler.py` profiles the pre-warm data (delta distribution, rank-1 quality, embedding similarity percentiles, k-means silhouette, bimodality) and derives every memory threshold by rule. It is used through `prewarm_memory.py --auto_tune`.

## Citation

```bibtex
@inproceedings{chen2026vistar,
  title     = {Vistar: Enhancing the Perception Capability of LLMs under Imprecise IMU-Text Alignment},
  author    = {Yatong Chen and Chenzhi Hu and Bowen He and Ruijie Wang and Xiaomin Ouyang and Shengzhong Liu and Jianxin Li and Fan Wu and Guihai Chen},
  booktitle = {Proceedings of the ACM SIGKDD Conference on Knowledge Discovery and Data Mining},
  publisher = {ACM},
  year      = {2026},
  doi       = {10.1145/3770854.3780181}
}
```
