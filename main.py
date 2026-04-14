from types import SimpleNamespace
import copy
import math
import random
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
import numpy as np
from thematic_snapshots import build_thematic_snapshot_containers
from graph_to_pyg_featureAware import (
    thematic_snapshot_list_to_pyg,
    build_context_index_mappings,
    build_global_node_type_to_idx,
    build_global_edge_type_to_idx,
)
from models.spatiotemporal import SpatioTemporalModel


def group_snapshots_by_territory(snapshots):
    grouped = {}
    for snapshot in snapshots:
        grouped.setdefault(snapshot.territory_id, []).append(snapshot)
    return grouped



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



def main():
    spring_containers = build_thematic_snapshot_containers(
        ttl_path="./dataset/EnvironmentalDynamics-Spring-Fribourg-tracesKG.ttl",
        verbose=False,
    )

    print("Spring snapshots created.")
    autumn_containers = build_thematic_snapshot_containers(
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

    spring_pyg_data, _, _, _, _ = thematic_snapshot_list_to_pyg(
        spring_records,
        context_index_mappings=context_index_mappings,
        global_node_type_to_idx=global_node_type_to_idx,
        global_edge_type_to_idx=global_edge_type_to_idx,
        territory_class_mapping=None,
    )

    autumn_pyg_data, _, _, _, _ = thematic_snapshot_list_to_pyg(
        autumn_records,
        context_index_mappings=context_index_mappings,
        global_node_type_to_idx=global_node_type_to_idx,
        global_edge_type_to_idx=global_edge_type_to_idx,
        territory_class_mapping=None,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    spring_feature_dims = sorted({int(data.x.shape[1]) for data in spring_pyg_data})
    autumn_feature_dims = sorted({int(data.x.shape[1]) for data in autumn_pyg_data})
    print("Spring feature dimensions present across snapshots:", spring_feature_dims)
    print("Autumn feature dimensions present across snapshots:", autumn_feature_dims)

    num_relations = int(max(int(data.edge_attr.max().item()) for data in (spring_pyg_data + autumn_pyg_data)) + 1)
    num_territory_contexts = int(max(int(data.territory_context_index) for data in (spring_pyg_data + autumn_pyg_data)) + 1)
    num_theme_contexts = int(max(int(data.theme_context_index) for data in (spring_pyg_data + autumn_pyg_data)) + 1)
    num_episode_contexts = int(max(int(data.episode_context_index) for data in (spring_pyg_data + autumn_pyg_data)) + 1)

    args = SimpleNamespace(
        model_type="RGCN",
        num_layers=5,
        num_relations=num_relations,
        context_dim=16,
        dropout=0.2,
        num_territory_contexts=num_territory_contexts,
        num_theme_contexts=num_theme_contexts,
        num_episode_contexts=num_episode_contexts,
        use_context_embeddings=True,
        time_hidden_dim=16,
        time_scale=180.0,
        transformer_heads=2,
        transformer_layers=2,
        transformer_ff_hidden_dim=32,
        hidden_dim=64,
        output_dim=16,
        lr=1e-3,
        weight_decay=1e-4,
        epochs=100,
        batch_size=10,
    )

    print("Number of relations:", num_relations)
    print("Number of territory contexts:", num_territory_contexts)
    print("Number of theme contexts:", num_theme_contexts)
    print("Number of episode contexts:", num_episode_contexts)
    print("Number of Spring snapshots:", len(spring_pyg_data))
    print("Number of Autumn snapshots:", len(autumn_pyg_data))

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

    model, best_model, losses = train_alignment(
        spring_groups,
        autumn_groups,
        train_territories,
        args,
        device,
    )

    print("Training completed.")
    print("Minimum alignment loss:", min(losses))



    test_metrics = evaluate_alignment(
        spring_groups,
        autumn_groups,
        test_territories,
        best_model,
        device,
    )

    print(f"Held-out alignment Hits@1: {test_metrics['hits@1']:.6f}")
    print(f"Held-out alignment Hits@5: {test_metrics['hits@5']:.6f}")
    print(f"Held-out alignment MRR: {test_metrics['mrr']:.6f}")


    plt.figure(figsize=(8, 5))
    plt.plot(losses, label="alignment loss")
    plt.title("Spatiotemporal Alignment Training Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.show()


if __name__ == "__main__":
    main()