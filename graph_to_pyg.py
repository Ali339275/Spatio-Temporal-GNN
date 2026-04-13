from typing import Dict, List, Optional, Tuple
import torch
from torch_geometric.data import Data
import networkx as nx

# Helper for context index mappings for learnable embeddings
def build_context_index_mappings(snapshot_records: List[dict]) -> Dict[str, Dict[str, int]]:
    """
    Build stable integer index mappings for snapshot-level identifiers.

    We map:
    - territory_id -> territory_context_index
    - theme_id -> theme_context_index
    - episode index/value -> episode_context_index

    These indices are intended to be used later in the model with nn.Embedding.
    """
    territory_ids = sorted({str(record["territory_id"]) for record in snapshot_records})
    theme_ids = sorted({str(record.get("theme_id", "UnknownTheme")) for record in snapshot_records})

    episode_values = set()
    for record in snapshot_records:
        if "episode_index" in record:
            episode_values.add(str(record["episode_index"]))
        elif "episode_id" in record:
            episode_values.add(str(record["episode_id"]))
        else:
            episode_values.add("UnknownEpisode")
    episode_values = sorted(episode_values)

    return {
        "territory": {value: i for i, value in enumerate(territory_ids)},
        "theme": {value: i for i, value in enumerate(theme_ids)},
        "episode": {value: i for i, value in enumerate(episode_values)},
    }


# --- Global node/edge type mappings for consistent feature dimensions ---

def build_global_node_type_to_idx(snapshot_records: List[dict]) -> Dict[str, int]:
    """
    Build one global node-type mapping shared by all snapshot graphs.
    This guarantees that every PyG Data object will have the same number
    of feature columns for the node-type part.
    """
    node_types = set()

    for record in snapshot_records:
        graph: nx.MultiDiGraph = record["graph"]
        for _, attrs in graph.nodes(data=True):
            for t in attrs.get("node_types", []):
                node_types.add(str(t))

    if not node_types:
        node_types.add("Unknown")

    return {t: i for i, t in enumerate(sorted(node_types))}



def build_global_edge_type_to_idx(snapshot_records: List[dict]) -> Dict[str, int]:
    """
    Build one global edge-type mapping shared by all snapshot graphs.
    This guarantees that edge type ids are consistent across the dataset.
    """
    edge_types = set()

    for record in snapshot_records:
        graph: nx.MultiDiGraph = record["graph"]
        for _, _, _, attrs in graph.edges(keys=True, data=True):
            edge_types.add(str(attrs.get("predicate_label", "unknown_edge_type")))

    if not edge_types:
        edge_types.add("unknown_edge_type")

    return {t: i for i, t in enumerate(sorted(edge_types))}

def _node_type_to_index(graph: nx.MultiDiGraph) -> Dict[str, int]:
    """
    Build a stable mapping from node type string to integer index
    for one graph.
    """
    node_types = set()

    for _, attrs in graph.nodes(data=True):
        for t in attrs.get("node_types", []):
            node_types.add(str(t))

    if not node_types:
        node_types.add("Unknown")

    return {t: i for i, t in enumerate(sorted(node_types))}


def _edge_type_to_index(graph: nx.MultiDiGraph) -> Dict[str, int]:
    """
    Build a stable mapping from edge predicate label to integer index
    for one graph.
    """
    edge_types = set()

    for _, _, _, attrs in graph.edges(keys=True, data=True):
        edge_types.add(str(attrs.get("predicate_label", "unknown_edge_type")))

    if not edge_types:
        edge_types.add("unknown_edge_type")

    return {t: i for i, t in enumerate(sorted(edge_types))}


def build_node_features(
    graph: nx.MultiDiGraph,
    node_order: List[str],
    node_type_to_idx: Dict[str, int],
) -> torch.Tensor:
    """
    Build a simple one-hot node feature matrix from node types.

    Each node can have multiple RDF types, so we create a multi-hot vector.
    If a node has no type, we assign it to 'Unknown' if present.
    """
    num_nodes = len(node_order)
    num_types = len(node_type_to_idx)

    x = torch.zeros((num_nodes, num_types), dtype=torch.float)

    for i, node in enumerate(node_order):
        attrs = graph.nodes[node]
        node_types = attrs.get("node_types", [])

        if not node_types:
            if "Unknown" in node_type_to_idx:
                x[i, node_type_to_idx["Unknown"]] = 1.0
            continue

        for t in node_types:
            t = str(t)
            if t in node_type_to_idx:
                x[i, node_type_to_idx[t]] = 1.0

    return x



def build_edge_index_and_attr(
    graph: nx.MultiDiGraph,
    node_to_local_idx: Dict[str, int],
    edge_type_to_idx: Dict[str, int],
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Convert NetworkX edges into PyG edge_index and simple integer edge attributes.
    """
    edge_pairs: List[List[int]] = []
    edge_types: List[int] = []

    for u, v, _, attrs in graph.edges(keys=True, data=True):

        edge_type = str(attrs.get("predicate_label", "unknown_edge_type"))

        edge_pairs.append([node_to_local_idx[u], node_to_local_idx[v]])
        edge_types.append(edge_type_to_idx[edge_type])

        edge_pairs.append([node_to_local_idx[v], node_to_local_idx[u]])
        edge_types.append(edge_type_to_idx[edge_type])

    if not edge_pairs:
        edge_index = torch.empty((2, 0), dtype=torch.long)
        edge_attr = torch.empty((0,), dtype=torch.long)
    else:
        edge_index = torch.tensor(edge_pairs, dtype=torch.long).t().contiguous()
        edge_attr = torch.tensor(edge_types, dtype=torch.long)

    return edge_index, edge_attr


def snapshot_record_to_pyg_data(
    snapshot_record: dict,
    context_index_mappings: Optional[Dict[str, Dict[str, int]]] = None,
    global_node_type_to_idx: Optional[Dict[str, int]] = None,
    global_edge_type_to_idx: Optional[Dict[str, int]] = None,
) -> Data:
    """
    Convert one snapshot record into a PyTorch Geometric Data object.

    Expected snapshot_record keys:
    - graph
    - territory_local_index
    - territory_id
    - episode_index OR episode_id
    """
    graph: nx.MultiDiGraph = snapshot_record["graph"]

    node_order = list(graph.nodes())
    node_to_local_idx = {node: i for i, node in enumerate(node_order)}

    node_type_to_idx = global_node_type_to_idx if global_node_type_to_idx is not None else _node_type_to_index(graph)
    edge_type_to_idx = global_edge_type_to_idx if global_edge_type_to_idx is not None else _edge_type_to_index(graph)

    x = build_node_features(graph, node_order, node_type_to_idx)
    edge_index, edge_attr = build_edge_index_and_attr(graph, node_to_local_idx, edge_type_to_idx)

    data = Data(
        x=x,
        edge_index=edge_index,
        edge_attr=edge_attr,
    )

    # Metadata needed later to retrieve the territory embedding
    data.territory_local_index = int(snapshot_record["territory_local_index"])
    data.territory_id = snapshot_record["territory_id"]

    if "episode_index" in snapshot_record:
        data.episode_index = int(snapshot_record["episode_index"])

    if "episode_id" in snapshot_record:
        data.episode_id = snapshot_record["episode_id"]

    if "trajectory_id" in snapshot_record:
        data.trajectory_id = snapshot_record["trajectory_id"]

    if "theme_id" in snapshot_record:
        data.theme_id = snapshot_record["theme_id"]

    if "episode_start" in snapshot_record:
        data.start_time = snapshot_record["episode_start"]

    if "episode_end" in snapshot_record:
        data.end_time = snapshot_record["episode_end"]

    if "time_features" in snapshot_record:
        data.time_features = torch.tensor(snapshot_record["time_features"], dtype=torch.float)

    if "space_features" in snapshot_record:
        data.space_features = torch.tensor(snapshot_record["space_features"], dtype=torch.float)

    # Context indices for later learnable embeddings in the model.
    # These are NOT the learnable embeddings themselves. They are integer ids
    # that the model can pass through nn.Embedding and then concatenate to x.
    if context_index_mappings is not None:
        territory_key = str(snapshot_record["territory_id"])
        theme_key = str(snapshot_record.get("theme_id", "UnknownTheme"))

        if "episode_index" in snapshot_record:
            episode_key = str(snapshot_record["episode_index"])
        elif "episode_id" in snapshot_record:
            episode_key = str(snapshot_record["episode_id"])
        else:
            episode_key = "UnknownEpisode"

        data.territory_context_index = int(context_index_mappings["territory"][territory_key])
        data.theme_context_index = int(context_index_mappings["theme"][theme_key])
        data.episode_context_index = int(context_index_mappings["episode"][episode_key])

        data.num_territory_contexts = len(context_index_mappings["territory"])
        data.num_theme_contexts = len(context_index_mappings["theme"])
        data.num_episode_contexts = len(context_index_mappings["episode"])
    # Keep mappings for debugging if needed
    # data.node_order = node_order
    # data.node_type_to_idx = node_type_to_idx
    # data.edge_type_to_idx = edge_type_to_idx

    return data


def thematic_snapshot_list_to_pyg(flat_snapshots: List[dict]) -> List[Data]:
    """
    Convert the thematic flat snapshot list into a list of PyG Data objects.

    Each Data object also receives integer context indices for territory/theme/episode,
    so the model can later create learnable context embeddings with nn.Embedding.
    """
    context_index_mappings = build_context_index_mappings(flat_snapshots)
    global_node_type_to_idx = build_global_node_type_to_idx(flat_snapshots)
    global_edge_type_to_idx = build_global_edge_type_to_idx(flat_snapshots)

    return [
        snapshot_record_to_pyg_data(
            record,
            context_index_mappings=context_index_mappings,
            global_node_type_to_idx=global_node_type_to_idx,
            global_edge_type_to_idx=global_edge_type_to_idx,
        )
        for record in flat_snapshots
    ]


def episode_snapshot_list_to_pyg(episode_snapshot_records: List[dict]) -> List[Data]:
    """
    Convert the merged episode snapshot list into a list of PyG Data objects.

    Each Data object also receives integer context indices for territory/theme/episode,
    so the model can later create learnable context embeddings with nn.Embedding.
    """
    context_index_mappings = build_context_index_mappings(episode_snapshot_records)
    global_node_type_to_idx = build_global_node_type_to_idx(episode_snapshot_records)
    global_edge_type_to_idx = build_global_edge_type_to_idx(episode_snapshot_records)

    return [
        snapshot_record_to_pyg_data(
            record,
            context_index_mappings=context_index_mappings,
            global_node_type_to_idx=global_node_type_to_idx,
            global_edge_type_to_idx=global_edge_type_to_idx,
        )
        for record in episode_snapshot_records
    ]


def flatten_episode_snapshots(episode_snapshots: Dict[str, Dict[int, dict]]) -> List[dict]:
    """
    Flatten:
        episode_snapshots[territory_id][episode_index] = record
    into a list of snapshot records.
    """
    flat_records: List[dict] = []

    for _, episode_dict in episode_snapshots.items():
        for _, record in episode_dict.items():
            flat_records.append(record)

    return flat_records