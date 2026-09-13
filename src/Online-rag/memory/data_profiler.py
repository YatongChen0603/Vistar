"""
DataProfiler: Analyze training data characteristics and auto-derive memory hyperparameters.

Given the embeddings and deltas computed during prewarm, this module:
  1. Profiles data distribution (delta, R1 quality, embedding density, clustering)
  2. Derives optimal memory hyperparameters based on the profile
  3. Recommends freeze / updated / dynamic strategy
  4. Saves a JSON profile for downstream inference scripts

Usage (standalone):
    profiler = DataProfiler()
    profiler.add_sample(embed, delta, offline_sim, online_sim)
    ...
    profile = profiler.profile()
    config  = profiler.derive_config(profile)
    profiler.save(output_dir)

Integrated into prewarm_memory.py via --auto_tune flag.
"""

import json
import math
import os
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F


@dataclass
class DataProfile:
    """Statistical summary of training data characteristics."""
    # Dataset basics
    total_samples: int = 0
    positive_delta_count: int = 0       # count(delta > 0)
    positive_delta_ratio: float = 0.0

    # Delta distribution (only positive deltas)
    delta_mean: float = 0.0
    delta_std: float = 0.0
    delta_p25: float = 0.0
    delta_p50: float = 0.0
    delta_p75: float = 0.0
    delta_p90: float = 0.0

    # R1 quality (offline_sim distribution)
    r1_mean: float = 0.0
    r1_std: float = 0.0
    r1_p25: float = 0.0
    r1_p50: float = 0.0

    # Embedding space density (sampled pairwise cosine similarity)
    pairwise_sim_mean: float = 0.0
    pairwise_sim_std: float = 0.0
    pairwise_sim_p50: float = 0.0
    pairwise_sim_p75: float = 0.0
    pairwise_sim_p90: float = 0.0
    pairwise_sim_p95: float = 0.0

    # Nearest-neighbor statistics
    nn_sim_mean: float = 0.0
    nn_sim_std: float = 0.0
    nn_sim_p10: float = 0.0
    nn_sim_p25: float = 0.0
    nn_sim_p50: float = 0.0
    nn_sim_p75: float = 0.0
    nn_sim_p90: float = 0.0
    nn_sim_p95: float = 0.0

    # Best silhouette score across all K candidates
    best_silhouette: float = 0.0

    # Clustering analysis
    optimal_k: int = 32
    silhouette_scores: Dict[int, float] = field(default_factory=dict)

    # Intra-cluster similarity (computed after optimal-K clustering)
    intra_cluster_sim_mean: float = 0.0
    intra_cluster_sim_p25: float = 0.0
    intra_cluster_sim_p50: float = 0.0
    intra_cluster_sim_p75: float = 0.0

    # Derived diversity score: 1 - mean(pairwise_sim)
    diversity_score: float = 0.0

    # Bimodality: gap between NN sim and pairwise mean.
    # High bimodality (>0.5) means tight clusters far apart (e.g. IMU embeddings).
    bimodality: float = 0.0

    # Cluster-aware diversity: 1 - mean(intra_cluster_sim).
    # More robust than raw pairwise diversity for bimodal distributions.
    cluster_diversity: float = 0.0

    # High-confidence ratio: fraction of samples with NN sim > 0.95
    high_conf_ratio: float = 0.0


@dataclass
class AutoConfig:
    """Auto-derived memory hyperparameters."""
    # Core memory thresholds
    min_delta: float = 0.05
    correction_sim_threshold: float = 0.85
    prototype_sim_threshold: float = 0.80
    direct_reuse_threshold: float = 0.95
    num_prototypes: int = 32
    correction_capacity: int = 5000

    # Strategy recommendation
    recommended_strategy: str = "freeze"   # freeze / updated / dynamic
    strategy_reason: str = ""

    # Dynamic reuse parameters (only relevant if strategy == dynamic)
    dynamic_reuse_target_rate: float = 0.25
    dynamic_reuse_warmup: int = 300
    dynamic_reuse_window: int = 100
    dynamic_reuse_step: float = 0.01
    dynamic_reuse_min_threshold: float = 0.88
    dynamic_reuse_max_threshold: float = 0.98

    # Online update parameters
    online_min_delta: float = 0.05         # min delta for online memory updates
    memory_serve_min_delta: float = 0.0    # min stored delta to inject into LLM prompt
    dedup_threshold: float = 0.80          # cosine sim for merging duplicate keys
    min_confidence: float = 0.5            # min S4 SBERT(online_text, memory_hit_text) to store

    # Runtime intervals
    memory_save_interval: int = 50
    memory_maintenance_interval: int = 200


class DataProfiler:
    """Collect training data statistics and derive optimal hyperparameters."""

    def __init__(self, max_embed_samples: int = 3000):
        """
        Args:
            max_embed_samples: max embeddings to keep for pairwise/clustering analysis.
                               Beyond this, reservoir sampling is used.
        """
        self.max_embed_samples = max_embed_samples
        self._embeds: List[torch.Tensor] = []
        self._deltas: List[float] = []
        self._offline_sims: List[float] = []
        self._online_sims: List[float] = []
        self._n_seen = 0

    def add_sample(
        self,
        embed: torch.Tensor,
        delta: float,
        offline_sim: float,
        online_sim: float,
    ):
        """Add one training sample's statistics."""
        self._n_seen += 1
        self._deltas.append(delta)
        self._offline_sims.append(offline_sim)
        self._online_sims.append(online_sim)

        # Reservoir sampling for embeddings
        if len(self._embeds) < self.max_embed_samples:
            self._embeds.append(embed.detach().float().cpu())
        else:
            import random
            j = random.randint(0, self._n_seen - 1)
            if j < self.max_embed_samples:
                self._embeds[j] = embed.detach().float().cpu()

    def profile(self) -> DataProfile:
        """Compute full data profile from collected samples."""
        p = DataProfile()
        p.total_samples = self._n_seen

        if self._n_seen == 0:
            return p

        deltas = torch.tensor(self._deltas, dtype=torch.float32)
        offline_sims = torch.tensor(self._offline_sims, dtype=torch.float32)

        # --- Delta distribution (positive only) ---
        pos_mask = deltas > 0
        p.positive_delta_count = int(pos_mask.sum().item())
        p.positive_delta_ratio = p.positive_delta_count / p.total_samples

        if p.positive_delta_count > 0:
            pos_deltas = deltas[pos_mask]
            p.delta_mean = float(pos_deltas.mean())
            p.delta_std = float(pos_deltas.std()) if len(pos_deltas) > 1 else 0.0
            p.delta_p25 = float(pos_deltas.quantile(0.25))
            p.delta_p50 = float(pos_deltas.quantile(0.50))
            p.delta_p75 = float(pos_deltas.quantile(0.75))
            p.delta_p90 = float(pos_deltas.quantile(0.90))

        # --- R1 quality ---
        p.r1_mean = float(offline_sims.mean())
        p.r1_std = float(offline_sims.std()) if len(offline_sims) > 1 else 0.0
        p.r1_p25 = float(offline_sims.quantile(0.25))
        p.r1_p50 = float(offline_sims.quantile(0.50))

        # --- Embedding space analysis ---
        if len(self._embeds) >= 10:
            self._analyze_embedding_space(p)

        return p

    def _analyze_embedding_space(self, p: DataProfile):
        """Pairwise similarity, NN analysis, and clustering."""
        mat = F.normalize(torch.stack(self._embeds), dim=-1)  # (N, D)
        N = mat.shape[0]

        # --- Pairwise similarity (sampled upper triangle) ---
        # For efficiency, compute full sim matrix if N <= 3000, else sample
        sim_matrix = mat @ mat.T  # (N, N)

        # Extract upper triangle (exclude diagonal)
        triu_idx = torch.triu_indices(N, N, offset=1)
        pairwise_sims = sim_matrix[triu_idx[0], triu_idx[1]]

        p.pairwise_sim_mean = float(pairwise_sims.mean())
        p.pairwise_sim_std = float(pairwise_sims.std())
        p.pairwise_sim_p50 = float(pairwise_sims.quantile(0.50))
        p.pairwise_sim_p75 = float(pairwise_sims.quantile(0.75))
        p.pairwise_sim_p90 = float(pairwise_sims.quantile(0.90))
        p.pairwise_sim_p95 = float(pairwise_sims.quantile(0.95))
        p.diversity_score = 1.0 - p.pairwise_sim_mean

        # --- Nearest-neighbor analysis ---
        # Set diagonal to -inf so self-match is excluded
        sim_matrix.fill_diagonal_(-float('inf'))
        nn_sims, _ = sim_matrix.max(dim=1)  # (N,)

        p.nn_sim_mean = float(nn_sims.mean())
        p.nn_sim_std = float(nn_sims.std())
        p.nn_sim_p10 = float(nn_sims.quantile(0.10))
        p.nn_sim_p25 = float(nn_sims.quantile(0.25))
        p.nn_sim_p50 = float(nn_sims.quantile(0.50))
        p.nn_sim_p75 = float(nn_sims.quantile(0.75))
        p.nn_sim_p90 = float(nn_sims.quantile(0.90))
        p.nn_sim_p95 = float(nn_sims.quantile(0.95))

        # High-confidence ratio: fraction of samples where NN > 0.95
        p.high_conf_ratio = float((nn_sims > 0.95).float().mean())

        # Bimodality: gap between NN sim and global pairwise mean.
        # High values indicate tight clusters far apart (typical of IMU embeddings).
        p.bimodality = p.nn_sim_mean - p.pairwise_sim_mean

        # --- Clustering analysis (mini-batch K-means + silhouette) ---
        self._clustering_analysis(mat, p)

        # Cluster-aware diversity (computed after clustering fills intra_cluster_sim)
        if p.intra_cluster_sim_mean > 0:
            p.cluster_diversity = 1.0 - p.intra_cluster_sim_mean
        else:
            p.cluster_diversity = p.diversity_score

    def _clustering_analysis(self, mat: torch.Tensor, p: DataProfile):
        """Find optimal K via silhouette score on candidate K values."""
        N = mat.shape[0]
        if N < 30:
            p.optimal_k = max(4, N // 4)
            return

        candidates = [k for k in [8, 16, 32, 64, 128] if k < N // 2]
        if not candidates:
            candidates = [min(8, N // 4)]

        best_k, best_score = candidates[0], -1.0

        best_labels = None
        for K in candidates:
            labels, centroids = self._kmeans(mat, K, max_iter=30)
            score = self._silhouette_sample(mat, labels, max_samples=min(1000, N))
            p.silhouette_scores[K] = round(score, 4)
            if score > best_score:
                best_score = score
                best_k = K
                best_labels = labels

        p.optimal_k = best_k
        p.best_silhouette = best_score

        # --- Intra-cluster similarity statistics ---
        if best_labels is not None:
            self._compute_intra_cluster_stats(mat, best_labels, p)

    @staticmethod
    def _compute_intra_cluster_stats(
        mat: torch.Tensor, labels: torch.Tensor, p: DataProfile
    ):
        """Compute intra-cluster pairwise similarity statistics.

        This gives a much more meaningful picture of embedding density than
        global pairwise stats, especially for bimodal distributions (e.g. IMU
        embeddings where inter-class sim ≈ 0 but intra-class sim ≈ 0.8-1.0).
        """
        all_intra_sims = []
        unique_labels = labels.unique()

        for lbl in unique_labels:
            mask = labels == lbl
            cluster = mat[mask]
            n = cluster.shape[0]
            if n < 2:
                continue
            # Pairwise sims within this cluster
            csim = cluster @ cluster.T
            triu = torch.triu_indices(n, n, offset=1)
            intra = csim[triu[0], triu[1]]
            # Sample at most 500 pairs per cluster to keep it fast
            if intra.numel() > 500:
                idx = torch.randperm(intra.numel())[:500]
                intra = intra[idx]
            all_intra_sims.append(intra)

        if all_intra_sims:
            combined = torch.cat(all_intra_sims)
            p.intra_cluster_sim_mean = float(combined.mean())
            p.intra_cluster_sim_p25 = float(combined.quantile(0.25))
            p.intra_cluster_sim_p50 = float(combined.quantile(0.50))
            p.intra_cluster_sim_p75 = float(combined.quantile(0.75))

    @staticmethod
    def _kmeans(
        data: torch.Tensor, K: int, max_iter: int = 30
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Simple K-means on L2-normalized data (cosine distance)."""
        N, D = data.shape
        # K-means++ init
        indices = [torch.randint(N, (1,)).item()]
        for _ in range(1, K):
            centroids_so_far = data[indices]  # (k, D)
            sims = data @ centroids_so_far.T  # (N, k)
            min_sim, _ = sims.max(dim=1)      # closest centroid sim
            dists = 1.0 - min_sim             # cosine distance
            dists[indices] = 0.0
            dists = dists.clamp(min=0.0)
            total = dists.sum()
            if total < 1e-12:
                # All remaining points are duplicates of existing centroids;
                # fall back to random selection among unchosen points.
                unchosen = [i for i in range(N) if i not in indices]
                if not unchosen:
                    break
                import random
                idx = random.choice(unchosen)
            else:
                prob = dists / total
                idx = torch.multinomial(prob, 1).item()
            indices.append(idx)

        centroids = data[indices].clone()  # (K, D)

        for _ in range(max_iter):
            sims = data @ centroids.T          # (N, K)
            labels = sims.argmax(dim=1)        # (N,)
            new_centroids = torch.zeros_like(centroids)
            for k in range(K):
                mask = labels == k
                if mask.any():
                    new_centroids[k] = F.normalize(data[mask].mean(0), dim=0)
                else:
                    new_centroids[k] = centroids[k]
            if torch.allclose(centroids, new_centroids, atol=1e-6):
                break
            centroids = new_centroids

        labels = (data @ centroids.T).argmax(dim=1)
        return labels, centroids

    @staticmethod
    def _silhouette_sample(
        data: torch.Tensor, labels: torch.Tensor, max_samples: int = 1000
    ) -> float:
        """Approximate silhouette score on a subsample."""
        N = data.shape[0]
        if N <= max_samples:
            idx = torch.arange(N)
        else:
            idx = torch.randperm(N)[:max_samples]

        sub_data = data[idx]
        sub_labels = labels[idx]
        unique_labels = sub_labels.unique()
        if len(unique_labels) < 2:
            return 0.0

        sims = sub_data @ data.T  # (M, N)
        M = sub_data.shape[0]
        silhouettes = torch.zeros(M)

        for i in range(M):
            own_label = sub_labels[i].item()
            own_mask = labels == own_label
            other_best_sim = -1.0

            # a(i): mean intra-cluster distance = 1 - mean_intra_sim
            own_sims = sims[i][own_mask]
            if own_sims.numel() > 1:
                a_i = 1.0 - (own_sims.sum() - sims[i, idx[i]]) / (own_sims.numel() - 1)
            else:
                silhouettes[i] = 0.0
                continue

            # b(i): min mean inter-cluster distance
            b_i = float('inf')
            for lbl in unique_labels:
                if lbl.item() == own_label:
                    continue
                other_mask = labels == lbl
                other_sims = sims[i][other_mask]
                if other_sims.numel() > 0:
                    mean_dist = 1.0 - other_sims.mean()
                    b_i = min(b_i, float(mean_dist))

            s_i = (b_i - a_i) / max(a_i, b_i, 1e-12)
            silhouettes[i] = s_i

        return float(silhouettes.mean())

    def derive_config(self, profile: DataProfile) -> AutoConfig:
        """Derive optimal hyperparameters from the data profile."""
        cfg = AutoConfig()

        # --- min_delta: based on positive delta distribution ---
        if profile.positive_delta_count > 0:
            # Use 25th percentile of positive deltas, with floor
            cfg.min_delta = round(max(0.02, profile.delta_p25), 3)
        else:
            cfg.min_delta = 0.05

        # --- correction_sim_threshold ---
        # Strategy: pick the source that best reflects "how similar are truly
        # matching samples?" in the embedding space being used.
        #
        # For bimodal spaces (IMU, bimodality > 0.5): K-means clusters are
        # unreliable (low silhouette), so NN sim is the authoritative signal.
        # NN sim P25 = "the 25th-percentile sample's best-match similarity",
        # i.e. even the hardest-to-match samples still have a neighbor at this sim.
        #
        # For well-clustered spaces (silhouette > 0.3): intra-cluster stats work.
        # For dense, non-bimodal spaces: global pairwise P95 works.
        is_bimodal = profile.bimodality > 0.5
        well_clustered = profile.best_silhouette > 0.3

        if is_bimodal:
            # Bimodal: blend P25 and P50 of nearest-neighbor similarity.
            # P25 alone (the "worst-connected" threshold) is too lenient —
            # it lets noisy hits through. Averaging with P50 produces a
            # conservative threshold that filters weak matches while still
            # triggering on genuine neighbors.
            raw = (profile.nn_sim_p25 + profile.nn_sim_p50) / 2
            cfg.correction_sim_threshold = round(
                max(0.80, min(0.92, raw)), 3
            )
        elif well_clustered and profile.intra_cluster_sim_p25 > 0:
            # P25 is a conservative lower bound for intra-cluster pair similarity.
            # Query-to-correction matching is noisier (query at cluster edge, etc.),
            # so subtract a small tolerance to avoid rejecting borderline genuine matches.
            raw = profile.intra_cluster_sim_p25 - 0.01
            cfg.correction_sim_threshold = round(
                max(0.75, min(0.92, raw)), 3
            )
        elif profile.pairwise_sim_p95 > 0:
            raw = profile.pairwise_sim_p95
            cfg.correction_sim_threshold = round(
                max(0.75, min(0.92, raw)), 3
            )
        else:
            cfg.correction_sim_threshold = 0.85

        # --- prototype_sim_threshold: slightly below correction threshold ---
        cfg.prototype_sim_threshold = round(
            max(0.70, cfg.correction_sim_threshold - 0.05), 3
        )

        # --- direct_reuse_threshold ---
        # Use p50 (median) instead of p75 so the threshold sits at a level
        # that a meaningful fraction of hits can exceed, improving reuse rate.
        # Removed the old 0.95 floor on raw — let data statistics drive the value.
        if is_bimodal:
            raw = profile.nn_sim_p50
            cfg.direct_reuse_threshold = round(
                max(0.88, min(0.98, raw)), 3
            )
        elif well_clustered and profile.intra_cluster_sim_p50 > 0:
            raw = profile.intra_cluster_sim_p50
            cfg.direct_reuse_threshold = round(
                max(0.88, min(0.98, raw)), 3
            )
        elif profile.nn_sim_p50 > 0:
            raw = profile.nn_sim_p50
            cfg.direct_reuse_threshold = round(
                max(0.85, min(0.98, raw)), 3
            )
        else:
            cfg.direct_reuse_threshold = 0.90

        # --- num_prototypes: from clustering analysis ---
        cfg.num_prototypes = profile.optimal_k

        # --- correction_capacity: based on effective corrections ---
        effective = profile.positive_delta_count
        if effective > 0:
            # Filter by auto min_delta (approximate: use ratio of p25 to estimate)
            # Rough estimate: ~75% of positive deltas pass the auto min_delta
            estimated_stored = int(effective * 0.75)
            cfg.correction_capacity = min(20000, max(1000, int(estimated_stored * 1.5)))
        else:
            cfg.correction_capacity = 1000

        # --- Strategy analysis ---
        # With properly auto-tuned thresholds, the gap between strategies shrinks.
        # Instead of a hard recommendation, provide a data-driven analysis and
        # soft suggestion. The user makes the final call (or can override via CLI).
        diversity = profile.cluster_diversity if profile.cluster_diversity > 0 else profile.diversity_score
        r1_quality = profile.r1_mean
        correction_density = profile.positive_delta_ratio

        # Score each strategy based on data signals (higher = more suitable)
        freeze_score = 0.0
        dynamic_score = 0.0
        reasons = []

        # Signal 1: R1 quality — high R1 means prewarm corrections are reliable → freeze.
        # Weight this more heavily: high R1 is a strong signal that the prewarm
        # memory is already well-calibrated, and online writes risk adding noise.
        if r1_quality > 0.65:
            freeze_score += 1.5
            reasons.append(f"R1 quality decent ({r1_quality:.3f}) → prewarm corrections reliable, online writes risky")
        elif r1_quality < 0.55:
            dynamic_score += 1.0
            reasons.append(f"R1 quality low ({r1_quality:.3f}) → online adaptation may help")

        # Signal 2: bimodality — high bimodality = tight local structure → freeze friendly
        if is_bimodal:
            freeze_score += 0.5
            reasons.append(f"Bimodal embedding (bimodality={profile.bimodality:.3f}) → structured local neighborhoods")

        # Signal 3: cluster diversity — high diversity = more varied data → dynamic
        if diversity > 0.45:
            dynamic_score += 1.0
            reasons.append(f"High cluster diversity ({diversity:.3f}) → varied data benefits from online updates")
        elif diversity < 0.30:
            freeze_score += 1.0
            reasons.append(f"Low cluster diversity ({diversity:.3f}) → homogeneous data, prewarm sufficient")

        # Signal 4: correction density — high ratio of improvable samples → dynamic
        if correction_density > 0.50:
            dynamic_score += 0.5
            reasons.append(f"High correction density ({correction_density:.3f}) → many samples to learn from online")
        elif correction_density < 0.30:
            freeze_score += 0.5
            reasons.append(f"Low correction density ({correction_density:.3f}) → limited online learning signal")

        # Binary recommendation: freeze when its score leads, dynamic otherwise.
        score_gap = freeze_score - dynamic_score
        cfg.recommended_strategy = "freeze" if score_gap >= 0 else "dynamic"

        reasons.append(
            f"Scores: freeze={freeze_score:.1f}, dynamic={dynamic_score:.1f} "
            f"→ {'clear preference' if abs(score_gap) > 1.0 else 'close call'}"
        )
        cfg.strategy_reason = "; ".join(reasons)

        # --- Dynamic reuse parameters ---
        if profile.high_conf_ratio > 0:
            cfg.dynamic_reuse_target_rate = round(
                max(0.05, min(0.40, profile.high_conf_ratio * 0.8)), 3
            )
        else:
            cfg.dynamic_reuse_target_rate = 0.10

        cfg.dynamic_reuse_warmup = min(500, max(100, profile.total_samples // 10))
        cfg.dynamic_reuse_window = 50 if diversity > 0.40 else 100

        # Dynamic reuse threshold bounds: centered around direct_reuse_threshold
        cfg.dynamic_reuse_min_threshold = round(
            max(0.85, cfg.direct_reuse_threshold - 0.07), 3
        )
        cfg.dynamic_reuse_max_threshold = round(
            min(0.99, cfg.direct_reuse_threshold + 0.03), 3
        )

        # Dynamic reuse step: smaller step for narrow threshold range
        threshold_range = cfg.dynamic_reuse_max_threshold - cfg.dynamic_reuse_min_threshold
        cfg.dynamic_reuse_step = round(max(0.005, threshold_range / 10), 4)

        # --- Online update parameters ---
        # online_min_delta: stricter than prewarm to only store high-quality online corrections
        # Use delta P50 as online threshold (only top half of corrections get stored online)
        if profile.delta_p50 > 0:
            cfg.online_min_delta = round(max(cfg.min_delta, profile.delta_p50), 3)
        else:
            cfg.online_min_delta = cfg.min_delta

        # memory_serve_min_delta: filter low-quality entries from LLM prompt
        # Use delta P25 — entries below this are too weak to help the LLM
        if profile.delta_p25 > 0:
            cfg.memory_serve_min_delta = round(max(0.03, profile.delta_p25), 3)
        else:
            cfg.memory_serve_min_delta = 0.0

        # min_confidence: S4 GT-free online update gate.
        # S4 measures SBERT similarity between the LLM-generated text and the
        # top-1 correction hit's stored text — both natural-language action
        # descriptions. Its expected scale therefore tracks the profile's R1
        # quality (SBERT(GT, rank1_text)), which captures "how similar two
        # semantically-matched descriptions typically look" in this dataset.
        #
        # We anchor min_confidence at ~90% of the median R1 quality: a test
        # generation must be at least that close to an existing memory entry
        # to be considered a trustworthy reinforcement. Using r1_p50 (not mean)
        # makes the threshold robust to a long tail of high-R1 outliers.
        #
        # Floors/ceilings avoid pathological extremes on unusual datasets.
        if profile.r1_p50 > 0:
            cfg.min_confidence = round(max(0.35, min(0.75, profile.r1_p50 * 0.9)), 3)
        elif profile.r1_mean > 0:
            cfg.min_confidence = round(max(0.35, min(0.75, profile.r1_mean * 0.9)), 3)
        else:
            cfg.min_confidence = 0.5

        # dedup_threshold: based on intra-cluster density
        # Dense clusters → higher dedup (avoid redundancy); sparse → lower (keep diversity)
        if profile.intra_cluster_sim_mean > 0:
            cfg.dedup_threshold = round(
                max(0.75, min(0.95, profile.intra_cluster_sim_p50)), 3
            )
        else:
            cfg.dedup_threshold = 0.80

        # --- Runtime intervals: scale with dataset size ---
        n = profile.total_samples
        cfg.memory_save_interval = max(20, min(200, n // 100))
        cfg.memory_maintenance_interval = max(50, min(500, n // 20))

        return cfg

    def save(self, output_dir: str, profile: DataProfile, config: AutoConfig):
        """Save profile and auto-config to JSON files."""
        os.makedirs(output_dir, exist_ok=True)

        profile_path = os.path.join(output_dir, "auto_tune_profile.json")
        with open(profile_path, "w", encoding="utf-8") as f:
            json.dump({
                "version": 1,
                "data_profile": asdict(profile),
                "auto_config": asdict(config),
            }, f, ensure_ascii=False, indent=2)

        return profile_path

    @staticmethod
    def load_config(memory_dir: str) -> Optional[AutoConfig]:
        """Load auto-tune config from a memory directory. Returns None if not found."""
        path = os.path.join(memory_dir, "auto_tune_profile.json")
        if not os.path.exists(path):
            return None
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return AutoConfig(**data["auto_config"])

    @staticmethod
    def load_profile(memory_dir: str) -> Optional[DataProfile]:
        """Load data profile from a memory directory. Returns None if not found."""
        path = os.path.join(memory_dir, "auto_tune_profile.json")
        if not os.path.exists(path):
            return None
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        dp = data["data_profile"]
        # silhouette_scores keys are strings in JSON, convert to int
        if "silhouette_scores" in dp:
            dp["silhouette_scores"] = {
                int(k): v for k, v in dp["silhouette_scores"].items()
            }
        return DataProfile(**dp)


def print_profile_report(profile: DataProfile, config: AutoConfig):
    """Print a human-readable summary of the profiling results."""
    print(f"\n{'='*70}")
    print("  DATA PROFILE & AUTO-TUNED HYPERPARAMETERS")
    print(f"{'='*70}")

    print(f"\n--- Dataset Overview ---")
    print(f"  Total samples:            {profile.total_samples}")
    print(f"  Positive delta samples:   {profile.positive_delta_count} "
          f"({profile.positive_delta_ratio:.1%})")

    print(f"\n--- Delta Distribution (positive only) ---")
    print(f"  Mean ± Std:  {profile.delta_mean:.4f} ± {profile.delta_std:.4f}")
    print(f"  Percentiles: P25={profile.delta_p25:.4f}  P50={profile.delta_p50:.4f}  "
          f"P75={profile.delta_p75:.4f}  P90={profile.delta_p90:.4f}")

    print(f"\n--- R1 Quality (offline_sim) ---")
    print(f"  Mean ± Std:  {profile.r1_mean:.4f} ± {profile.r1_std:.4f}")
    print(f"  Percentiles: P25={profile.r1_p25:.4f}  P50={profile.r1_p50:.4f}")

    print(f"\n--- Embedding Space ---")
    print(f"  Pairwise sim:  Mean={profile.pairwise_sim_mean:.4f}  "
          f"P90={profile.pairwise_sim_p90:.4f}  P95={profile.pairwise_sim_p95:.4f}")
    print(f"  NN sim:        Mean={profile.nn_sim_mean:.4f}  "
          f"P10={profile.nn_sim_p10:.4f}  P25={profile.nn_sim_p25:.4f}  "
          f"P50={profile.nn_sim_p50:.4f}  P75={profile.nn_sim_p75:.4f}")
    print(f"  Bimodality:    {profile.bimodality:.4f}  "
          f"(NN_mean - pairwise_mean, >0.5 = bimodal)")
    print(f"  Diversity (raw):     {profile.diversity_score:.4f}")
    print(f"  High-conf ratio:     {profile.high_conf_ratio:.4f} (NN > 0.95)")

    print(f"\n--- Clustering ---")
    print(f"  Optimal K: {profile.optimal_k}")
    if profile.silhouette_scores:
        scores_str = "  ".join(f"K={k}: {v:.4f}" for k, v in
                               sorted(profile.silhouette_scores.items()))
        print(f"  Silhouette: {scores_str}")
        quality = "good" if profile.best_silhouette > 0.3 else "weak" if profile.best_silhouette > 0.15 else "poor"
        print(f"  Best silhouette: {profile.best_silhouette:.4f} ({quality} cluster structure)")
    if profile.intra_cluster_sim_mean > 0:
        print(f"  Intra-cluster sim: Mean={profile.intra_cluster_sim_mean:.4f}  "
              f"P25={profile.intra_cluster_sim_p25:.4f}  "
              f"P50={profile.intra_cluster_sim_p50:.4f}  "
              f"P75={profile.intra_cluster_sim_p75:.4f}")
        print(f"  Cluster diversity: {profile.cluster_diversity:.4f}  "
              f"(1 - intra_cluster_sim_mean, used for strategy)")

    print(f"\n--- Auto-Derived Hyperparameters ---")
    print(f"  [Prewarm]")
    print(f"    min_delta:                {config.min_delta}")
    print(f"    num_prototypes:           {config.num_prototypes}")
    print(f"    correction_capacity:      {config.correction_capacity}")
    print(f"    dedup_threshold:          {config.dedup_threshold}")
    print(f"  [Inference Thresholds]")
    print(f"    correction_sim_threshold: {config.correction_sim_threshold}")
    print(f"    prototype_sim_threshold:  {config.prototype_sim_threshold}")
    print(f"    direct_reuse_threshold:   {config.direct_reuse_threshold}")
    print(f"  [Online Update]")
    print(f"    online_min_delta:         {config.online_min_delta}")
    print(f"    memory_serve_min_delta:   {config.memory_serve_min_delta}")
    print(f"    min_confidence (S4):      {config.min_confidence}")
    print(f"    memory_save_interval:     {config.memory_save_interval}")
    print(f"    memory_maintenance_interval: {config.memory_maintenance_interval}")

    print(f"\n--- Strategy Analysis ---")
    print(f"  Suggested: {config.recommended_strategy}")
    for r in config.strategy_reason.split("; "):
        print(f"    • {r}")

    if config.recommended_strategy in ("dynamic", "updated"):
        print(f"\n--- Dynamic Reuse Parameters (if using dynamic) ---")
        print(f"  target_rate:    {config.dynamic_reuse_target_rate}")
        print(f"  warmup:         {config.dynamic_reuse_warmup}")
        print(f"  window:         {config.dynamic_reuse_window}")
        print(f"  step:           {config.dynamic_reuse_step}")
        print(f"  threshold range: [{config.dynamic_reuse_min_threshold}, "
              f"{config.dynamic_reuse_max_threshold}]")

    print(f"{'='*70}\n")
