from collections import defaultdict
from types import SimpleNamespace
import torch
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from sklearn.cluster import KMeans
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import Data
from thematic_snapshots import build_thematic_snapshot_containers
# from graph_to_pyg import thematic_snapshot_list_to_pyg
from graph_to_pyg_featureAware import thematic_snapshot_list_to_pyg
from models.GAT_model import GNNStack
from models.RGCN_model import RGNNStack
import numpy as np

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



def main():
    containers = build_thematic_snapshot_containers(verbose=False)

    pyg_thematic_data = thematic_snapshot_list_to_pyg(containers["flat_snapshots"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    feature_dims = sorted({int(data.x.shape[1]) for data in pyg_thematic_data})

    # Derive dataset-level counts needed by the R-GCN model.
    num_relations = int(max(int(data.edge_attr.max().item()) for data in pyg_thematic_data) + 1)
    num_territory_contexts = int(max(int(data.territory_context_index) for data in pyg_thematic_data) + 1)
    num_theme_contexts = int(max(int(data.theme_context_index) for data in pyg_thematic_data) + 1)
    num_episode_contexts = int(max(int(data.episode_context_index) for data in pyg_thematic_data) + 1)

        

    # one_snapshot = pyg_thematic_data[4]
    # torch.set_printoptions(threshold=100000, linewidth=200)
    # print(one_snapshot)
    # return
    # node_list = list(one_snapshot.nodes)
    # for i, feature in enumerate(one_snapshot.x):
    #     print(node_list[i])
    #     print(feature)
    #     print("=====================================")
    #     print()

    # return



    # args object
    args = SimpleNamespace(
        model_type="GAT",
        num_layers=6,
        heads=2,
        dropout=0.2,
        num_territory_contexts=47, 
        num_theme_contexts=5, 
        num_episode_contexts=471  
    )

    RGCN_args = SimpleNamespace(
        model_type = "RGCN",
        num_layers=6,
        num_relations=num_relations,
        context_dim=8,
        dropout=0.2,
        num_territory_contexts=num_territory_contexts,
        num_theme_contexts=num_theme_contexts,
        num_episode_contexts=num_episode_contexts,
        use_context_embeddings=True,

    )

    input_dim = pyg_thematic_data[0].num_node_features
    hidden_dim = 16
    output_dim = 16

    model = RGNNStack(input_dim, hidden_dim, output_dim, RGCN_args, emb=True).to(device)
    model.eval()

    territory_embeddings = defaultdict(list)


    with torch.no_grad():
        for snapshot in pyg_thematic_data:
            snapshot = snapshot.to(device)
            node_embeddings = model(snapshot)

            territory_embedding = node_embeddings[snapshot.territory_local_index]
            # print("territory: " + snapshot.territory_id +" theme: " + snapshot.theme_id)
                # print("episode_id: "+snapshot.episode_id)
                # print(territory_embedding)
            snapshot.territory_embedding = territory_embedding.detach().cpu()
            territory_embeddings[snapshot.territory_id].append(territory_embedding.detach().cpu())

        avg_eps_territory = defaultdict(list)
        territory_ids = sorted(territory_embeddings.keys())

        for territory_id in territory_ids:
            episode_list = defaultdict(list)

            for snapshot in pyg_thematic_data:
                if territory_id == snapshot.territory_id:
                    episode = snapshot.episode_id.split('-')[-1] 
                    episode_list[episode].append(snapshot)
            

            for episode_id, snapshots_in_episode in episode_list.items():
                emb_list = []
                max_time_interval = 0
                min_time_interval = 99999999
                territory_class = 0
                for snap in snapshots_in_episode:
                    emb_list.append(snap.territory_embedding.cpu())
                    territory_class = snap.territory_class
                    start_time = int(snap.start_time)
                    end_time = int(snap.end_time)

                    if start_time < min_time_interval:
                        min_time_interval = start_time
                    if end_time > max_time_interval:
                        max_time_interval = end_time

                stacked = torch.stack(emb_list, dim=0)
                averaged_embedding = stacked.mean(dim=0).cpu()

                

                data = Data(
                    territory_id=territory_id,
                    episode_id=episode_id,
                    min_start_time=min_time_interval,
                    max_end_time=max_time_interval,
                    territory_embedding=averaged_embedding,
                    territory_class = territory_class
                )
                avg_eps_territory[territory_id].append(data)

        # for territory_id, embeddings in avg_eps_territory.items():
        #     print("territory_id: "+ territory_id)
        #     print(embeddings)

    print(f"Number of territories with embeddings: {len(territory_embeddings)}")

    # # Example inspection
    # example_territory = next(iter(territory_embeddings.keys()))
    # print("Example territory:", example_territory)
    # print("Number of thematic embeddings:", len(territory_embeddings[example_territory]))
    # print("Embedding shape:", territory_embeddings[example_territory][0].shape)

    # Plot one averaged embedding per territory.
    plot_territory_embedding_clusters(
        territory_embeddings,
        aggregate_per_territory=True,
        title="Averaged Territory Embedding Clusters (Thematic Snapshots)",
        n_clusters=3,
    )


if __name__ == "__main__":
    main()