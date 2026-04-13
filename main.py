from collections import defaultdict
from types import SimpleNamespace
import copy
import torch
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from sklearn.cluster import KMeans
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import Data
from thematic_snapshots import build_thematic_snapshot_containers
from graph_to_pyg_featureAware import thematic_snapshot_list_to_pyg
from models.spatiotemporal import SpatioTemporalModel
import numpy as np
import pandas as pd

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


def train_spatiotemporal(train_snapshots, args, device):
    input_dim = train_snapshots[0].num_node_features
    model = SpatioTemporalModel(input_dim, args.hidden_dim, args.output_dim, args).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    losses = []
    best_loss = float("inf")
    best_model = None

    for epoch in range(args.epochs):
        model.train()
        optimizer.zero_grad()

        batch_snapshots = [snapshot.to(device) for snapshot in train_snapshots]
        model_output = model(batch_snapshots)

        loss = model.loss(model_output)

        loss.backward()
        optimizer.step()

        loss_value = loss.item()
        losses.append(loss_value)
        print(f"Epoch {epoch + 1}/{args.epochs} - Loss: {loss_value:.6f}")

        if loss_value < best_loss:
            best_loss = loss_value
            best_model = copy.deepcopy(model)


    return model, best_model, losses


def test_spatiotemporal(test_snapshots, test_model, device, save_model_preds=False, model_name=None):
    test_model.eval()

    with torch.no_grad():
        batch_snapshots = [snapshot.to(device) for snapshot in test_snapshots]
        model_output = test_model(batch_snapshots)

        logits = model_output["logits"]
        labels = model_output["labels"]
        preds = logits.argmax(dim=1)

        correct = preds.eq(labels).sum().item()
        total = labels.size(0)
        acc = correct / total if total > 0 else 0.0

        preds_cpu = preds.cpu()
        labels_cpu = labels.cpu()

        if save_model_preds:
            print("Saving model predictions for", model_name)
            df = pd.DataFrame({
                "territory_id": model_output["territory_ids"],
                "pred": preds_cpu.numpy(),
                "label": labels_cpu.numpy(),
            })
            out_name = f"spatiotemporal-{model_name}-predictions.csv" if model_name else "spatiotemporal-predictions.csv"
            df.to_csv(out_name, index=False)

    return acc, preds_cpu, labels_cpu


def split_snapshots_by_territory(snapshots, train_ratio=0.8, seed=42):
    territory_ids = sorted({snapshot.territory_id for snapshot in snapshots})
    rng = np.random.default_rng(seed)
    shuffled = territory_ids.copy()
    rng.shuffle(shuffled)

    split_idx = max(1, int(len(shuffled) * train_ratio))
    train_territories = set(shuffled[:split_idx])
    test_territories = set(shuffled[split_idx:])

    train_snapshots = [s for s in snapshots if s.territory_id in train_territories]
    test_snapshots = [s for s in snapshots if s.territory_id in test_territories]

    return train_snapshots, test_snapshots, train_territories, test_territories


def main():
    containers = build_thematic_snapshot_containers(ttl_path= "./dataset/EnvironmentalDynamics-Spring-Evian-tracesKG.ttl",verbose=False)

    pyg_thematic_data = thematic_snapshot_list_to_pyg(containers["flat_snapshots"])


    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    feature_dims = sorted({int(data.x.shape[1]) for data in pyg_thematic_data})
    print("Feature dimensions present across snapshots:", feature_dims)

    num_relations = int(max(int(data.edge_attr.max().item()) for data in pyg_thematic_data) + 1)
    num_territory_contexts = int(max(int(data.territory_context_index) for data in pyg_thematic_data) + 1)
    num_theme_contexts = int(max(int(data.theme_context_index) for data in pyg_thematic_data) + 1)
    num_episode_contexts = int(max(int(data.episode_context_index) for data in pyg_thematic_data) + 1)

    args = SimpleNamespace(
        model_type="RGCN",
        num_layers=3,
        num_relations=num_relations,
        context_dim=8,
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
        hidden_dim=16,
        output_dim=4,
        lr=1e-3,
        weight_decay=1e-4,
        epochs=50,
    )

    print("Number of relations:", num_relations)
    print("Number of territory contexts:", num_territory_contexts)
    print("Number of theme contexts:", num_theme_contexts)
    print("Number of episode contexts:", num_episode_contexts)
    print("Number of training snapshots:", len(pyg_thematic_data))

    train_snapshots, test_snapshots, train_territories, test_territories = split_snapshots_by_territory(
        pyg_thematic_data,
        train_ratio=0.8,
        seed=42,
    )

    print("Number of train territories:", len(train_territories))
    print("Number of test territories:", len(test_territories))
    print("Number of train snapshots:", len(train_snapshots))
    print("Number of test snapshots:", len(test_snapshots))

    model, best_model, losses = train_spatiotemporal(train_snapshots, args, device)

    print("Training completed.")
    print("Minimum training loss:", min(losses))

    test_acc, preds, labels = test_spatiotemporal(
        test_snapshots,
        best_model,
        device,
        save_model_preds=True,
        model_name="spring-train_test-split-by-territory",
    )
    print(f"Spring held-out territory test accuracy: {test_acc:.6f}")
    print (preds)
    print(labels)

    plt.figure(figsize=(8, 5))
    plt.plot(losses, label="training loss")
    plt.title("Spatiotemporal Model Training Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.show()


if __name__ == "__main__":
    main()