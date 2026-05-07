from types import SimpleNamespace
import copy
import math
import random
import torch
from sklearn.manifold import TSNE
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
import torch.nn.functional as F
import matplotlib.pyplot as plt
import numpy as np
from thematic_snapshots import build_episode_snapshot_containers
from graph_to_pyg_featureAware import (
    episode_snapshot_list_to_pyg,
    build_context_index_mappings,
    build_global_node_type_to_idx,
    build_global_edge_type_to_idx,
)
from models.spatiotemporal import SpatioTemporalModel



def plot_territory_embedding_clusters(
    territory_embeddings,
    aggregate_per_territory=True,
    title="Territory Embedding Clusters",
    n_clusters=2,
):
    """
    Plot retrieved territory embeddings with t-SNE and color them by KMeans clusters.

    Parameters
    ----------
    territory_embeddings : dict
        Dictionary of the form:
            territory_embeddings[territory_id] = [embedding_1, embedding_2, ...]

    aggregate_per_territory : bool
        If True, average all thematic embeddings of the same territory into one vector
        before plotting. If False, plot every thematic embedding separately.

    title : str
        Plot title.

    n_clusters : int
        Number of KMeans clusters used to color the points.

    Returns
    -------
    dict
        Dictionary mapping each plotted territory_id to its assigned KMeans cluster label.
        If `aggregate_per_territory=False`, repeated territory_ids may appear multiple times in the
        scatter plot, but the returned dictionary stores the cluster of the last plotted point for
        each territory.
    """
    vectors = []
    territory_ids_for_points = []

    territory_ids = sorted(territory_embeddings.keys())

    for territory_id in territory_ids:
        emb_list = territory_embeddings[territory_id]
        if not emb_list:
            continue

        if aggregate_per_territory:
            stacked = torch.stack(emb_list, dim=0)
            vectors.append(stacked.mean(dim=0).cpu())
            territory_ids_for_points.append(territory_id)
        else:
            for emb in emb_list:
                vectors.append(emb.cpu())
                territory_ids_for_points.append(territory_id)

    if len(vectors) < 2:
        print("Not enough embeddings to plot.")
        return

    embedding_tensor = torch.stack(vectors, dim=0)
    embedding_array = embedding_tensor.numpy()

    # If many territories share exactly the same embedding, their points will overlap.
    unique_rows = len({tuple(row) for row in embedding_array})

    rounded_unique_rows = len({tuple(np.round(row, 4)) for row in embedding_array})
    print(f"Embeddings to plot: {len(embedding_array)}")
    print(f"Unique embedding vectors: {rounded_unique_rows}")
    if unique_rows < len(embedding_array):
        print("Some territories have identical embeddings, so multiple points may overlap in the plot.")

    effective_clusters = min(n_clusters, len(embedding_array))
    kmeans = KMeans(n_clusters=effective_clusters, random_state=42, n_init=10)
    cluster_labels = kmeans.fit_predict(embedding_array) #groups the embedding vectors and returns one cluster label per point.
    territory_to_cluster = {
        territory_ids_for_points[i]: int(cluster_labels[i])
        for i in range(len(territory_ids_for_points))
    }


    # dimensionality reduction
    # perplexity: controls how t-SNE balances local vs broader neighborhood structure
    # 
    perplexity = min(30, max(2, len(embedding_array) - 1))
    tsne = TSNE(n_components=2, random_state=42, perplexity=perplexity)
    z = tsne.fit_transform(embedding_array)

    plt.figure(figsize=(8, 8))
    scatter = plt.scatter(
        z[:, 0], # x
        z[:, 1], # y
        c=cluster_labels,
        cmap="tab10",
        s=25,
        alpha=0.85,
        edgecolors="black",
        linewidths=0.3,
    )
    plt.title(f"{title} ({effective_clusters} clusters)")
    plt.colorbar(scatter, label="Cluster ID")
    plt.show()
    return territory_to_cluster


def group_snapshots_by_territory(snapshots):
    grouped = {}
    for snapshot in snapshots:
        grouped.setdefault(snapshot.territory_id, []).append(snapshot)
    return grouped


# === CLC grouping and two-level clustering helpers ===
def _group_clc_into_five_main_classes(clc_features):
    """
    Aggregate detailed CLC percentage indicators into five coarse classes.
    """
    clc_features = clc_features or {}
    return np.array([
        float(clc_features.get("clc_11", 0.0)) + float(clc_features.get("clc_12", 0.0)) + float(clc_features.get("clc_13", 0.0)) + float(clc_features.get("clc_14", 0.0)),
        float(clc_features.get("clc_21", 0.0)) + float(clc_features.get("clc_22", 0.0)) + float(clc_features.get("clc_23", 0.0)) + float(clc_features.get("clc_24", 0.0)),
        float(clc_features.get("clc_31", 0.0)) + float(clc_features.get("clc_32", 0.0)) + float(clc_features.get("clc_33", 0.0)),
        float(clc_features.get("clc_41", 0.0)),
        float(clc_features.get("clc_51", 0.0)),
    ], dtype=float)


def _build_territory_clc_group_vectors(snapshot_records):
    """
    Build one grouped 5-class CLC vector per territory from snapshot records.
    """
    territory_to_clc_vector = {}
    for record in snapshot_records:
        territory_id = record.get("territory_id")
        if territory_id in territory_to_clc_vector:
            continue
        raw_clc = record.get("territory_clc_2018_percentage_features", {})
        territory_to_clc_vector[territory_id] = _group_clc_into_five_main_classes(raw_clc)
    return territory_to_clc_vector


def plot_two_level_clc_embedding_clustering(
    snapshot_records,
    territory_embeddings,
    title="Two-Level Territory Clustering",
    max_subclusters_per_group=3,
    use_tsne=False,
):
    """
    Two-level clustering:
    1) Level 1 groups territories by the dominant CLC class among the five grouped classes.
    2) Inside each level-1 group, KMeans clusters the learned territory embeddings.

    The plot shows:
    - color = dominant CLC class (level 1)
    - marker = embedding subcluster inside that dominant CLC class (level 2)

    Returns
    -------
    dict
        Mapping of territory_id -> {
            "level1_clc_cluster": int,
            "level2_embedding_cluster": int,
            "dominant_clc_value": float,
        }
    """
    territory_to_clc_vector = _build_territory_clc_group_vectors(snapshot_records)

    territory_to_embedding = {}
    for territory_id, emb_list in territory_embeddings.items():
        if not emb_list:
            continue
        if len(emb_list) == 1:
            territory_to_embedding[territory_id] = emb_list[0].cpu().numpy()
        else:
            stacked = torch.stack(emb_list, dim=0)
            territory_to_embedding[territory_id] = stacked.mean(dim=0).cpu().numpy()

    common_territories = sorted(set(territory_to_clc_vector.keys()) & set(territory_to_embedding.keys()))
    if len(common_territories) < 2:
        print("Not enough common territories to perform two-level clustering.")
        return {}

    embedding_matrix = np.stack([territory_to_embedding[tid] for tid in common_territories], axis=0)

    level1_labels = []
    dominant_values = []
    for territory_id in common_territories:
        clc_vector = territory_to_clc_vector[territory_id]
        dominant_idx = int(np.argmax(clc_vector))
        level1_labels.append(dominant_idx)
        dominant_values.append(float(clc_vector[dominant_idx]))

    level2_labels = np.zeros(len(common_territories), dtype=int)

    for dominant_idx in sorted(set(level1_labels)):
        member_indices = [i for i, label in enumerate(level1_labels) if label == dominant_idx]
        if len(member_indices) < 2:
            for i in member_indices:
                level2_labels[i] = 0
            continue

        sub_embedding_matrix = embedding_matrix[member_indices]
        n_subclusters = min(max_subclusters_per_group, len(member_indices))
        if n_subclusters < 2:
            for i in member_indices:
                level2_labels[i] = 0
            continue

        kmeans = KMeans(n_clusters=n_subclusters, random_state=42, n_init=10)
        sub_labels = kmeans.fit_predict(sub_embedding_matrix)
        for local_idx, global_idx in enumerate(member_indices):
            level2_labels[global_idx] = int(sub_labels[local_idx])

    if use_tsne:
        perplexity = min(30, max(2, len(embedding_matrix) - 1))
        reducer = TSNE(n_components=2, random_state=42, perplexity=perplexity)
        z = reducer.fit_transform(embedding_matrix)
    else:
        reducer = PCA(n_components=2)
        z = reducer.fit_transform(embedding_matrix)

    markers = ["o", "s", "^", "D", "P", "X", "v", "<", ">"]

    plt.figure(figsize=(10, 8))
    for subcluster_id in sorted(set(level2_labels)):
        point_indices = [i for i, label in enumerate(level2_labels) if label == subcluster_id]
        plt.scatter(
            z[point_indices, 0],
            z[point_indices, 1],
            c=[level1_labels[i] for i in point_indices],
            cmap="tab10",
            s=55,
            marker=markers[subcluster_id % len(markers)],
            alpha=0.85,
            edgecolors="black",
            linewidths=0.3,
            label=f"Level-2 cluster {subcluster_id}",
        )

    plt.title(title)
    plt.xlabel("Component 1")
    plt.ylabel("Component 2")
    plt.colorbar(label="Dominant CLC class (Level 1)")
    plt.legend()
    plt.show()

    territory_to_two_level_cluster = {}
    for i, territory_id in enumerate(common_territories):
        territory_to_two_level_cluster[territory_id] = {
            "level1_clc_cluster": int(level1_labels[i]),
            "level2_embedding_cluster": int(level2_labels[i]),
            "dominant_clc_value": float(dominant_values[i]),
        }

    return territory_to_two_level_cluster



def split_common_territories(common_territories, train_ratio=0.8, seed=42):
    territory_ids = sorted(list(common_territories))
    rng = np.random.default_rng(seed)
    shuffled = territory_ids.copy()
    rng.shuffle(shuffled)

    split_idx = max(1, int(len(shuffled) * train_ratio))
    if split_idx >= len(shuffled):
        split_idx = max(1, len(shuffled) - 1)

    train_territories = shuffled[:split_idx]
    test_territories = shuffled[split_idx:]
    return train_territories, test_territories



def build_alignment_batch(snapshot_groups, territory_ids, device):
    batch_snapshots = []
    for territory_id in territory_ids:
        territory_snaps = snapshot_groups[territory_id]
        for snapshot in territory_snaps:
            batch_snapshots.append(snapshot.to(device))
    return batch_snapshots


def augment_snapshot(
    data,
    edge_drop_prob=0.1,
    feature_mask_prob=0.1,
    static_feature_mask_prob=0,
    num_static_features=16,
):
    aug = copy.deepcopy(data)

    if hasattr(aug, "x") and aug.x is not None:
        aug.x = aug.x.clone()

        mask = torch.rand_like(aug.x) < feature_mask_prob
        aug.x[mask] = 0.0  # random mask changing selected attributes to have zero value

        if num_static_features > 0 and aug.x.size(1) >= num_static_features:
            static_start = aug.x.size(1) - num_static_features
            static_slice = aug.x[:, static_start:]
            static_mask = torch.rand_like(static_slice) < static_feature_mask_prob
            aug.x[:, static_start:] = static_slice.masked_fill(static_mask, 0.0)

    if hasattr(aug, "edge_index") and aug.edge_index is not None:
        num_edges = aug.edge_index.size(1)
        if num_edges > 0:
            keep_mask = torch.rand(num_edges, device=aug.edge_index.device) > edge_drop_prob

            if keep_mask.sum() == 0:  # Make sure at least one edge remains
                keep_mask[torch.randint(0, num_edges, (1,), device=aug.edge_index.device)] = True

            aug.edge_index = aug.edge_index[:, keep_mask]  # Only the selected edges are kept.

            if hasattr(aug, "edge_attr") and aug.edge_attr is not None:
                aug.edge_attr = aug.edge_attr[keep_mask]

    return aug



def build_augmented_territory_batch(
    snapshot_groups,
    territory_ids,
    device,
    edge_drop_prob=0.1,
    feature_mask_prob=0.1,
    static_feature_mask_prob=0,
    num_static_features=16,
):
    batch_snapshots = []
    for territory_id in territory_ids:
        territory_snaps = snapshot_groups[territory_id]
        for snapshot in territory_snaps:
            aug_snapshot = augment_snapshot(
                snapshot,
                edge_drop_prob=edge_drop_prob,
                feature_mask_prob=feature_mask_prob,
                static_feature_mask_prob=static_feature_mask_prob,
                num_static_features=num_static_features,
            )
            batch_snapshots.append(aug_snapshot.to(device))
    return batch_snapshots



def contrastive_loss(left_embeddings, right_embeddings, temperature=0.1):
    left_embeddings = F.normalize(left_embeddings, p=2, dim=1)
    right_embeddings = F.normalize(right_embeddings, p=2, dim=1)

    logits = torch.matmul(left_embeddings, right_embeddings.t()) / temperature
    targets = torch.arange(logits.size(0), device=logits.device)

    loss_lr = F.cross_entropy(logits, targets)
    loss_rl = F.cross_entropy(logits.t(), targets)
    loss = 0.5 * (loss_lr + loss_rl)
    return loss, logits



def pairwise_l1_distance(left_embeddings, right_embeddings):
    return torch.cdist(left_embeddings, right_embeddings, p=1)



def symmetric_alignment_loss(left_embeddings, right_embeddings):
    distances = pairwise_l1_distance(left_embeddings, right_embeddings)
    #since a small distance is correct which is opposite from cross entropy pov
    similarities = -distances
    targets = torch.arange(similarities.size(0), device=similarities.device)
    loss_lr = F.cross_entropy(similarities, targets)
    loss_rl = F.cross_entropy(similarities.t(), targets)
    loss = 0.5 * (loss_lr + loss_rl)
    return loss, distances



def hits_at_k_from_distances(distances, k=1):
    sorted_indices = torch.argsort(distances, dim=1, descending=False)
    targets = torch.arange(distances.size(0), device=distances.device).unsqueeze(1)
    hits = (sorted_indices[:, :k] == targets).any(dim=1).float().mean().item()
    return hits



def mrr_from_distances(distances):
    sorted_indices = torch.argsort(distances, dim=1, descending=False)
    targets = torch.arange(distances.size(0), device=distances.device)
    reciprocal_ranks = []
    for i in range(sorted_indices.size(0)):
        rank = (sorted_indices[i] == targets[i]).nonzero(as_tuple=False).item() + 1
        reciprocal_ranks.append(1.0 / rank)
    return float(sum(reciprocal_ranks) / len(reciprocal_ranks))



def train_alignment(
    spring_groups,
    autumn_groups,
    train_territories,
    args,
    device,
):
    sample_territory = train_territories[0]
    input_dim = spring_groups[sample_territory][0].num_node_features

    model = SpatioTemporalModel(input_dim, args.hidden_dim, args.output_dim, args).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    losses = []
    best_loss = float("inf")
    best_model = None

    num_batches = max(1, math.ceil(len(train_territories) / args.batch_size))

    for epoch in range(args.epochs):
        model.train()
        epoch_loss = 0.0

        shuffled = train_territories.copy()
        random.shuffle(shuffled)

        for batch_idx in range(num_batches):
            start = batch_idx * args.batch_size
            end = min(len(shuffled), start + args.batch_size)
            batch_territories = shuffled[start:end]
            if len(batch_territories) == 0:
                continue

            spring_batch = build_alignment_batch(spring_groups, batch_territories, device)
            autumn_batch = build_alignment_batch(autumn_groups, batch_territories, device)
        


            optimizer.zero_grad()

            spring_output = model(spring_batch)
            autumn_output = model(autumn_batch)


            spring_embeddings = torch.stack(
                [spring_output["embeddings_by_territory"][tid] for tid in batch_territories],
                dim=0,
            )
            autumn_embeddings = torch.stack(
                [autumn_output["embeddings_by_territory"][tid] for tid in batch_territories],
                dim=0,
            )

            spring_embeddings = F.normalize(spring_embeddings, p=2, dim=1)
            autumn_embeddings = F.normalize(autumn_embeddings, p=2, dim=1)
            
            loss, _ = symmetric_alignment_loss(spring_embeddings, autumn_embeddings)
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()



        epoch_loss /= num_batches
        losses.append(epoch_loss)
        print(f"Epoch {epoch + 1}/{args.epochs} - Alignment Loss: {epoch_loss:.6f}")

        if epoch_loss < best_loss:
            best_loss = epoch_loss
            best_model = copy.deepcopy(model)
        


    return model, best_model, losses


def train_self_supervised(
    territory_groups,
    territory_ids,
    args,
    device,
):
    sample_territory = territory_ids[0]
    input_dim = territory_groups[sample_territory][0].num_node_features

    model = SpatioTemporalModel(input_dim, args.hidden_dim, args.output_dim, args).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    losses = []
    best_loss = float("inf")
    best_model = None

    num_batches = max(1, math.ceil(len(territory_ids) / args.batch_size))

    for epoch in range(args.epochs):
        model.train()
        epoch_loss = 0.0

        shuffled = territory_ids.copy()
        random.shuffle(shuffled)

        for batch_idx in range(num_batches):
            start = batch_idx * args.batch_size
            end = min(len(shuffled), start + args.batch_size)
            batch_territories = shuffled[start:end]
            if len(batch_territories) == 0:
                continue

            view1_batch = build_augmented_territory_batch(
                territory_groups,
                batch_territories,
                device,
                edge_drop_prob=0.1,
                feature_mask_prob=0.1,
                static_feature_mask_prob=0,
                num_static_features=16,
            )
            view2_batch = build_augmented_territory_batch(
                territory_groups,
                batch_territories,
                device,
                edge_drop_prob=0.1,
                feature_mask_prob=0.1,
                static_feature_mask_prob=0,
                num_static_features=16,
            )

            optimizer.zero_grad()

            output1 = model(view1_batch)
            output2 = model(view2_batch)

            embeddings1 = torch.stack(
                [output1["embeddings_by_territory"][tid] for tid in batch_territories],
                dim=0,
            )
            embeddings2 = torch.stack(
                [output2["embeddings_by_territory"][tid] for tid in batch_territories],
                dim=0,
            )

            loss, _ = contrastive_loss(embeddings1, embeddings2, temperature=0.1)
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()

        epoch_loss /= num_batches
        losses.append(epoch_loss)
        print(f"Epoch {epoch + 1}/{args.epochs} - Self-Supervised Loss: {epoch_loss:.6f}")

        if epoch_loss < best_loss:
            best_loss = epoch_loss
            best_model = copy.deepcopy(model)

    return model, best_model, losses




def evaluate_alignment(spring_groups, autumn_groups, territory_ids, model, device):
    model.eval()

    with torch.no_grad():
        spring_batch = build_alignment_batch(spring_groups, territory_ids, device)
        autumn_batch = build_alignment_batch(autumn_groups, territory_ids, device)

        spring_output = model(spring_batch)
        autumn_output = model(autumn_batch)

        spring_embeddings = torch.stack(
            [spring_output["embeddings_by_territory"][tid] for tid in territory_ids],
            dim=0,
        )
        autumn_embeddings = torch.stack(
            [autumn_output["embeddings_by_territory"][tid] for tid in territory_ids],
            dim=0,
        )

        spring_embeddings = F.normalize(spring_embeddings, p=2, dim=1)
        autumn_embeddings = F.normalize(autumn_embeddings, p=2, dim=1)

        distances = pairwise_l1_distance(spring_embeddings, autumn_embeddings)
        hits1 = hits_at_k_from_distances(distances, k=1)
        hits5 = hits_at_k_from_distances(distances, k=min(5, distances.size(1)))
        mrr = mrr_from_distances(distances)

    return {
        "distances": distances.cpu(),
        "hits@1": hits1,
        "hits@5": hits5,
        "mrr": mrr,
        "territory_ids": territory_ids,
    }


# New function: evaluate_self_supervised
def evaluate_self_supervised(territory_groups, territory_ids, model, device):
    model.eval()

    with torch.no_grad():
        view1_batch = build_augmented_territory_batch(
            territory_groups,
            territory_ids,
            device,
            edge_drop_prob=0.1,
            feature_mask_prob=0.1,
            static_feature_mask_prob=0,
            num_static_features=16,
        )
        view2_batch = build_augmented_territory_batch(
            territory_groups,
            territory_ids,
            device,
            edge_drop_prob=0.1,
            feature_mask_prob=0.1,
            static_feature_mask_prob=0,
            num_static_features=16,
        )

        output1 = model(view1_batch)
        output2 = model(view2_batch)

        embeddings1 = torch.stack(
            [output1["embeddings_by_territory"][tid] for tid in territory_ids],
            dim=0,
        )
        embeddings2 = torch.stack(
            [output2["embeddings_by_territory"][tid] for tid in territory_ids],
            dim=0,
        )

        embeddings1 = F.normalize(embeddings1, p=2, dim=1)
        embeddings2 = F.normalize(embeddings2, p=2, dim=1)

        distances = pairwise_l1_distance(embeddings1, embeddings2)
        hits1 = hits_at_k_from_distances(distances, k=1)
        hits5 = hits_at_k_from_distances(distances, k=min(5, distances.size(1)))
        mrr = mrr_from_distances(distances)

    return {
        "distances": distances.cpu(),
        "hits@1": hits1,
        "hits@5": hits5,
        "mrr": mrr,
        "territory_ids": territory_ids,
    }



def main():
    spring_containers = build_episode_snapshot_containers(
        ttl_path="./dataset/EnvironmentalDynamics-Spring-Fribourg-tracesKG.ttl",
        verbose=False,
    )

    print("Spring snapshots created.")
    autumn_containers = build_episode_snapshot_containers(
        ttl_path="./dataset/EnvironmentalDynamics-Autumn-Fribourg-tracesKG.ttl",
        verbose=False,
    )
    print("Autumn snapshots created.")

    spring_records = spring_containers["flat_snapshots"]
    autumn_records = autumn_containers["flat_snapshots"]
    all_records = spring_records + autumn_records
 
    context_index_mappings = build_context_index_mappings(all_records)
    global_node_type_to_idx = build_global_node_type_to_idx(all_records)
    global_edge_type_to_idx = build_global_edge_type_to_idx(all_records)

    spring_pyg_data, _, _, _, _ = episode_snapshot_list_to_pyg(
        spring_records,
        context_index_mappings=context_index_mappings,
        global_node_type_to_idx=global_node_type_to_idx,
        global_edge_type_to_idx=global_edge_type_to_idx,
        territory_class_mapping=None,
    )

    autumn_pyg_data, _, _, _, _ = episode_snapshot_list_to_pyg(
        autumn_records,
        context_index_mappings=context_index_mappings,
        global_node_type_to_idx=global_node_type_to_idx,
        global_edge_type_to_idx=global_edge_type_to_idx,
        territory_class_mapping=None,
    )
    # print(spring_records[10])
    # print("------------------------------------------------------------------------")
    # print(spring_pyg_data[10])
    # print("------------------------------------------------------------------------")
    # torch.set_printoptions(
    #     threshold=10_000_000,  # very large
    #     linewidth=200,
    #     precision=4,
    #     sci_mode=False
    # )
    
    # print(spring_pyg_data[10].x[spring_pyg_data[10].territory_local_index])


    # print(spring_records[11])
    # print("------------------------------------------------------------------------")
    # print(spring_pyg_data[11])
    # print("------------------------------------------------------------------------")
    # torch.set_printoptions(
    #     threshold=10_000_000,  # very large
    #     linewidth=200,
    #     precision=4,
    #     sci_mode=False
    # )
    
    # print(spring_pyg_data[11].x[spring_pyg_data[11].territory_local_index])



    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    spring_feature_dims = sorted({int(data.x.shape[1]) for data in spring_pyg_data})
    print("Spring feature dimensions present across snapshots:", spring_feature_dims)

    all_pyg_data = spring_pyg_data + autumn_pyg_data

    num_relations = int(max(int(data.edge_attr.max().item()) for data in all_pyg_data) + 1)
    num_territory_contexts = int(max(int(data.territory_context_index) for data in all_pyg_data) + 1)
    num_theme_contexts = int(max(int(data.theme_context_index) for data in all_pyg_data) + 1)
    num_episode_contexts = int(max(int(data.episode_context_index) for data in all_pyg_data) + 1)

    args = SimpleNamespace(
            model_type="RGCN",
            num_layers=3,
            num_relations=num_relations,
            context_dim=16,
            dropout=0.1,
            num_territory_contexts=num_territory_contexts,
            num_theme_contexts=num_theme_contexts,
            num_episode_contexts=num_episode_contexts,
            use_context_embeddings=True,
            time_hidden_dim=32,
            time_scale=180.0,
            transformer_heads=2,
            transformer_layers=2,
            transformer_ff_hidden_dim=64,
            hidden_dim=96,
            output_dim=32,
            lr=5e-4,
            weight_decay=1e-4,
            epochs=100,
            batch_size=8,
        )

    print("Number of relations:", num_relations)
    print("Number of territory contexts:", num_territory_contexts)
    print("Number of theme contexts:", num_theme_contexts)
    print("Number of episode contexts:", num_episode_contexts)
    print("Number of Spring snapshots:", len(spring_pyg_data))

    spring_groups = group_snapshots_by_territory(spring_pyg_data)
    autumn_groups = group_snapshots_by_territory(autumn_pyg_data)
    common_territories = sorted(set(spring_groups.keys()) & set(autumn_groups.keys()))

    print("Number of common Spring/Autumn territories:", len(common_territories))

    train_territories, test_territories = split_common_territories(
        common_territories,
        train_ratio=0.8,
        seed=42,
    )

    print("Number of train territories:", len(train_territories))
    print("Number of test territories:", len(test_territories))


    model, best_model, losses = train_self_supervised(
        autumn_groups,
        common_territories,
        args,
        device,
    )

    

    print("Self-supervised training completed.")
    print("Minimum self-supervised loss:", min(losses))

    best_model.eval()

    with torch.no_grad():
        spring_ids = sorted(spring_groups.keys())

        spring_batch = build_alignment_batch(spring_groups, spring_ids, device)


        spring_output = best_model(spring_batch)


        spring_embeddings = {
            tid: [spring_output["embeddings_by_territory"][tid].cpu()]
            for tid in spring_ids
        }

    # territory_classes = plot_territory_embedding_clusters(
    #     spring_embeddings,
    #     aggregate_per_territory=False,
    #     title="Territory Embedding Clusters",
    #     n_clusters=5
    # )

    two_level_clusters = plot_two_level_clc_embedding_clustering(
        spring_records,
        spring_embeddings,
        title="Two-Level Clustering: Dominant CLC Class then Embedding Subclusters",
        max_subclusters_per_group=3,
        use_tsne=False,
    )

    # print(territory_classes)
    print(two_level_clusters)
    return

  
    test_metrics = evaluate_self_supervised(
        spring_groups,
        test_territories,
        best_model,
        device,
    )
    
    print(f"Held-out self-supervised Hits@1: {test_metrics['hits@1']:.6f}")
    print(f"Held-out self-supervised Hits@5: {test_metrics['hits@5']:.6f}")
    print(f"Held-out self-supervised MRR: {test_metrics['mrr']:.6f}")

    plt.figure(figsize=(8, 5))
    plt.plot(losses, label="self-supervised loss")
    plt.title("Self-Supervised Territory Trajectory Training Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.show()


if __name__ == "__main__":
    main()