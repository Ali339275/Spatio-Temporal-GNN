from typing import Dict, List, Optional, Tuple, Set
import hashlib
import random
import re
import torch
from torch_geometric.data import Data
import networkx as nx
# Helper for context index mappings for learnable embeddings
def build_territory_class_mapping(snapshot_records: List[dict], seed: int = 42) -> Dict[str, int]:
    """
    Assign one stable random class in {0,1, 2, 3} to each territory.

    The same territory receives the same class across all its snapshots.
    """
    rng = random.Random(seed)
    territory_ids = sorted({str(record["territory_id"]) for record in snapshot_records})
    return {territory_id: rng.randint(0, 3) for territory_id in territory_ids}


# --- Helper for compact episode context key ---
def _episode_context_key_from_record(record: dict) -> str:
    """
    Build a compact episode context key.

    Priority:
    1. explicit `episode_index` if present
    2. suffix extracted from `episode_id`, e.g. `...-Episode2` -> `Episode2`
    3. `UnknownEpisode`
    """
    if "episode_index" in record:
        return str(record["episode_index"])
    if "episode_id" in record:
        return str(record["episode_id"]).split("-")[-1]
    return "UnknownEpisode"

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

    episode_values = sorted({_episode_context_key_from_record(record) for record in snapshot_records})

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


# --- Value feature helpers ---

def _parse_compact_date_from_text(text: Optional[str]) -> Optional[float]:
    """
    Extract a compact YYYYMMDD date from text when possible.
    Returns a scaled float so the magnitude is not too large.
    """
    if text is None:
        return None
    m = re.search(r"(\d{8})", str(text))
    if m:
        return float(int(m.group(1))) / 1e8
    return None


def _safe_float(value) -> Optional[float]:
    try:
        return float(value)
    except Exception:
        return None


def _encode_string_value(text: str, dim: int = 8) -> List[float]:
    """
    Deterministically encode a string into a fixed-size numeric vector.

    This is NOT a learned embedding. It is a stable hashed representation so that
    distinct strings tend to produce distinct vectors while keeping a fixed size.
    """
    digest = hashlib.md5(text.encode("utf-8")).digest()
    values = []
    for i in range(dim):
        byte_val = digest[i]
        # map [0, 255] -> [-1, 1]
        values.append((byte_val / 127.5) - 1.0)
    return values


def _extract_value_features_for_node(graph: nx.MultiDiGraph, node: str) -> List[float]:
    """
    Build value-aware features for one node by reading outgoing `hasAttributeValue` edges.

    Returned feature vector:
    [
        has_value,
        is_numeric_value,
        numeric_value,
        is_time_value,
        time_value,
        is_string_value,
        *string_value_vector (8 dims)
    ]
    """
    has_value = 0.0
    is_numeric_value = 0.0
    numeric_value = 0.0
    is_time_value = 0.0
    time_value = 0.0
    is_string_value = 0.0
    string_value_vector = [0.0] * 8

    # Case 1: the node itself is a literal node, so encode its own value directly.
    node_attrs = graph.nodes[node]
    if node_attrs.get("node_kind") == "literal":
        literal_value = node_attrs.get("literal_value")
        literal_datatype = node_attrs.get("literal_datatype")
        has_value = 1.0

        numeric_candidate = _safe_float(literal_value)
        if numeric_candidate is not None:
            is_numeric_value = 1.0
            numeric_value = numeric_candidate

        else:
            date_candidate = _parse_compact_date_from_text(str(literal_value))
            if date_candidate is None and literal_datatype is not None:
                date_candidate = _parse_compact_date_from_text(literal_datatype)
            if date_candidate is not None:
                is_time_value = 1.0
                time_value = date_candidate

            if numeric_candidate is None and date_candidate is None:
                is_string_value = 1.0
                string_value_vector = _encode_string_value(str(literal_value), dim=8)

        return [
            has_value,
            is_numeric_value,
            numeric_value,
            is_time_value,
            time_value,
            is_string_value,
            *string_value_vector,
        ]

    for _, target, _, edge_attrs in graph.out_edges(node, keys=True, data=True):
        if str(edge_attrs.get("predicate_label", "")) != "hasAttributeValue":
            continue

        has_value = 1.0
        target_attrs = graph.nodes[target]
        target_kind = target_attrs.get("node_kind")

        # Literal node case
        if target_kind == "literal":
            literal_value = target_attrs.get("literal_value")
            literal_datatype = target_attrs.get("literal_datatype")

            numeric_candidate = _safe_float(literal_value)
            if numeric_candidate is not None:
                is_numeric_value = 1.0
                numeric_value = numeric_candidate
            
            else:
                date_candidate = _parse_compact_date_from_text(str(literal_value))
                if date_candidate is None and literal_datatype is not None:
                    date_candidate = _parse_compact_date_from_text(literal_datatype)
                if date_candidate is not None:
                    is_time_value = 1.0
                    time_value = date_candidate

                if numeric_candidate is None and date_candidate is None:
                    is_string_value = 1.0
                    string_value_vector = _encode_string_value(str(literal_value), dim=8)

        # URI value node case (for example traces-time:20191015 represented as a URI node)
        else:
            uri_text = target_attrs.get("node_uri") or target_attrs.get("node_label")
            date_candidate = _parse_compact_date_from_text(uri_text)
            if date_candidate is not None:
                has_value = 1.0
                is_time_value = 1.0
                time_value = date_candidate
            else:
                numeric_candidate = _safe_float(target_attrs.get("node_label"))
                if numeric_candidate is not None:
                    is_numeric_value = 1.0
                    numeric_value = numeric_candidate
                else:
                    is_string_value = 1.0
                    string_value_vector = _encode_string_value(str(uri_text), dim=8)


    return [
        has_value,
        is_numeric_value,
        numeric_value,
        is_time_value,
        time_value,
        is_string_value,
        *string_value_vector,
    ]


# --- Event branch value-aware features for Event nodes ---
def _extract_event_branch_features_for_node(graph: nx.MultiDiGraph, node: str) -> List[float]:
    """
    Build extra value-aware features for an Event node by reading the event branch:

        Event --eventIsAnnotatedFrom--> annotated node
             --hasIntrinsicAttribute--> attribute node
             --hasAttributeValue--> value node

    Returned feature vector:
    [
        has_event_branch_value,
        event_branch_numeric_count,
        event_branch_numeric_mean,
        has_event_branch_time,
        event_branch_time_mean,
        has_event_branch_string,
        *event_branch_string_vector (8 dims)
    ]

    For non-Event nodes, this returns all zeros.
    """
    node_types = graph.nodes[node].get("node_types", [])
    if "Event" not in [str(t) for t in node_types]:
        return [0.0] * 14

    has_event_branch_value = 0.0
    numeric_values: List[float] = []
    time_values: List[float] = []
    has_event_branch_string = 0.0
    event_branch_string_vector = [0.0] * 8

    #1 Event -> eventIsAnnotatedFrom -> annotated node
    annotated_nodes: List[str] = []
    for _, target, _, edge_attrs in graph.out_edges(node, keys=True, data=True):
        if str(edge_attrs.get("predicate_label", "")) == "eventIsAnnotatedFrom":
            annotated_nodes.append(target)

    #2 annotated node -> hasIntrinsicAttribute -> attribute node
    for annotated_node in annotated_nodes:
        for _, attr_node, _, edge_attrs in graph.out_edges(annotated_node, keys=True, data=True):
            if str(edge_attrs.get("predicate_label", "")) != "hasIntrinsicAttribute":
                continue

            #3 attribute node -> hasAttributeValue -> value node
            for _, value_node, _, value_edge_attrs in graph.out_edges(attr_node, keys=True, data=True):
                if str(value_edge_attrs.get("predicate_label", "")) != "hasAttributeValue":
                    continue

                has_event_branch_value = 1.0
                value_attrs = graph.nodes[value_node]
                value_kind = value_attrs.get("node_kind")

                if value_kind == "literal":
                    literal_value = value_attrs.get("literal_value")
                    literal_datatype = value_attrs.get("literal_datatype")

                    numeric_candidate = _safe_float(literal_value)
                    if numeric_candidate is not None:
                        numeric_values.append(numeric_candidate)

                    date_candidate = _parse_compact_date_from_text(str(literal_value))
                    if date_candidate is None and literal_datatype is not None:
                        date_candidate = _parse_compact_date_from_text(literal_datatype)
                    if date_candidate is not None:
                        time_values.append(date_candidate)

                    if numeric_candidate is None and date_candidate is None:
                        has_event_branch_string = 1.0
                        event_branch_string_vector = _encode_string_value(str(literal_value), dim=8)
                else:
                    uri_text = value_attrs.get("node_uri") or value_attrs.get("node_label")
                    date_candidate = _parse_compact_date_from_text(uri_text)
                    if date_candidate is not None:
                        time_values.append(date_candidate)
                    else:
                        numeric_candidate = _safe_float(value_attrs.get("node_label"))
                        if numeric_candidate is not None:
                            numeric_values.append(numeric_candidate)
                        else:
                            has_event_branch_string = 1.0
                            event_branch_string_vector = _encode_string_value(str(uri_text), dim=8)

    event_branch_numeric_count = float(len(numeric_values))
    event_branch_numeric_mean = float(sum(numeric_values) / len(numeric_values)) if numeric_values else 0.0
    has_event_branch_time = 1.0 if time_values else 0.0
    event_branch_time_mean = float(sum(time_values) / len(time_values)) if time_values else 0.0

    return [
        has_event_branch_value,
        event_branch_numeric_count,
        event_branch_numeric_mean,
        has_event_branch_time,
        event_branch_time_mean,
        has_event_branch_string,
        *event_branch_string_vector,
    ]



def _is_territory_node(graph: nx.MultiDiGraph, node: str) -> bool:
    """
    Return True if the node corresponds to the territory / territorial unit.
    """
    attrs = graph.nodes[node]
    node_types = {str(t) for t in attrs.get("node_types", [])}
    if "TerritorialUnit" in node_types or "sett:TerritorialUnit" in node_types:
        return True

    node_uri = str(attrs.get("node_uri", ""))
    node_label = str(attrs.get("node_label", ""))
    if "TerritorialUnit" in node_uri or "TerritorialUnit" in node_label:
        return True

    return False


def _infer_territory_feature_names(snapshot_records: List[dict]) -> List[str]:
    """
    Infer a stable ordered list of territory static numeric feature names from snapshot records.
    """
    feature_names: Set[str] = set()
    for record in snapshot_records:
        territory_features = record.get("territory_static_features", {})
        if not isinstance(territory_features, dict):
            continue
        for key, value in territory_features.items():
            if _safe_float(value) is not None:
                feature_names.add(str(key))
    return sorted(feature_names)


# --- CLC grouped feature helpers ---
def _group_clc_features_into_five_main_classes(
    clc_features: Optional[Dict[str, float]],
) -> Dict[str, float]:
    """
    Aggregate detailed CLC indicators into five coarse classes.

    Groups:
    - clc_class_1: artificial surfaces      -> clc_11, clc_12, clc_13, clc_14
    - clc_class_2: agricultural areas       -> clc_21, clc_22, clc_23, clc_24
    - clc_class_3: forest/semi-natural      -> clc_31, clc_32, clc_33
    - clc_class_4: wetlands                 -> clc_41
    - clc_class_5: water bodies             -> clc_51
    """
    clc_features = clc_features or {}

    grouped = {
        "clc_class_1": 0.0,
        "clc_class_2": 0.0,
        "clc_class_3": 0.0,
        "clc_class_4": 0.0,
        "clc_class_5": 0.0,
    }

    group_mapping = {
        "clc_class_1": ["clc_11", "clc_12", "clc_13", "clc_14"],
        "clc_class_2": ["clc_21", "clc_22", "clc_23", "clc_24"],
        "clc_class_3": ["clc_31", "clc_32", "clc_33"],
        "clc_class_4": ["clc_41"],
        "clc_class_5": ["clc_51"],
    }

    for grouped_name, detailed_names in group_mapping.items():
        grouped[grouped_name] = float(
            sum(float(_safe_float(clc_features.get(feature_name)) or 0.0) for feature_name in detailed_names)
        )

    return grouped


def _infer_clc_group_feature_names(snapshot_records: List[dict]) -> List[str]:
    """
    Infer the stable ordered list of grouped CLC feature names.
    """
    feature_names: Set[str] = set()
    for record in snapshot_records:
        grouped_clc = _group_clc_features_into_five_main_classes(
            record.get("territory_clc_2018_percentage_features", {})
        )
        for key, value in grouped_clc.items():
            if _safe_float(value) is not None:
                feature_names.add(str(key))
    return sorted(feature_names)


# --- Territory static feature normalization helpers ---
def _compute_territory_feature_normalization_stats(
    snapshot_records: List[dict],
    territory_feature_names: List[str],
) -> Dict[str, Dict[str, float]]:
    """
    Compute dataset-level z-score statistics for territory static features.

    To avoid duplicating the same territory many times across snapshots, statistics are
    computed using one feature vector per territory_id when available.
    """
    feature_values: Dict[str, List[float]] = {feature_name: [] for feature_name in territory_feature_names}
    seen_territories: Set[str] = set()

    for record in snapshot_records:
        territory_id = str(record.get("territory_id", ""))
        if territory_id in seen_territories:
            continue
        seen_territories.add(territory_id)

        territory_features = record.get("territory_static_features", {})
        if not isinstance(territory_features, dict):
            continue

        for feature_name in territory_feature_names:
            numeric_value = _safe_float(territory_features.get(feature_name))
            if numeric_value is not None:
                feature_values[feature_name].append(float(numeric_value))

    stats: Dict[str, Dict[str, float]] = {}
    for feature_name in territory_feature_names:
        values = feature_values[feature_name]
        if not values:
            stats[feature_name] = {"mean": 0.0, "std": 1.0}
            continue

        mean_value = float(sum(values) / len(values))
        variance = float(sum((value - mean_value) ** 2 for value in values) / len(values))
        std_value = variance ** 0.5
        if std_value == 0.0:
            std_value = 1.0

        stats[feature_name] = {
            "mean": mean_value,
            "std": std_value,
        }

    return stats


def _normalize_territory_feature_vector(
    territory_static_features: Dict[str, float],
    territory_feature_names: List[str],
    territory_feature_stats: Optional[Dict[str, Dict[str, float]]] = None,
) -> List[float]:
    """
    Build a normalized territory static feature vector using z-score normalization.
    Missing values default to 0.0 before normalization.
    """
    normalized_vector: List[float] = []

    for feature_name in territory_feature_names:
        raw_value = float(_safe_float(territory_static_features.get(feature_name)) or 0.0)

        if territory_feature_stats is None:
            normalized_vector.append(raw_value)
            continue

        feature_stats = territory_feature_stats.get(feature_name, {"mean": 0.0, "std": 1.0})
        mean_value = float(feature_stats.get("mean", 0.0))
        std_value = float(feature_stats.get("std", 1.0))
        normalized_value = (raw_value - mean_value) / (std_value + 1e-8)
        normalized_vector.append(normalized_value)

    return normalized_vector


# --- CLC grouped feature normalization helpers ---
def _compute_clc_group_feature_normalization_stats(
    snapshot_records: List[dict],
    clc_group_feature_names: List[str],
) -> Dict[str, Dict[str, float]]:
    """
    Compute dataset-level z-score statistics for the five grouped CLC percentage features.
    One feature vector per territory is used to avoid duplicate counting across snapshots.
    """
    feature_values: Dict[str, List[float]] = {feature_name: [] for feature_name in clc_group_feature_names}
    seen_territories: Set[str] = set()

    for record in snapshot_records:
        territory_id = str(record.get("territory_id", ""))
        if territory_id in seen_territories:
            continue
        seen_territories.add(territory_id)

        grouped_clc = _group_clc_features_into_five_main_classes(
            record.get("territory_clc_2018_percentage_features", {})
        )

        for feature_name in clc_group_feature_names:
            numeric_value = _safe_float(grouped_clc.get(feature_name))
            if numeric_value is not None:
                feature_values[feature_name].append(float(numeric_value))

    stats: Dict[str, Dict[str, float]] = {}
    for feature_name in clc_group_feature_names:
        values = feature_values[feature_name]
        if not values:
            stats[feature_name] = {"mean": 0.0, "std": 1.0}
            continue

        mean_value = float(sum(values) / len(values))
        variance = float(sum((value - mean_value) ** 2 for value in values) / len(values))
        std_value = variance ** 0.5
        if std_value == 0.0:
            std_value = 1.0

        stats[feature_name] = {
            "mean": mean_value,
            "std": std_value,
        }

    return stats


def _normalize_clc_group_feature_vector(
    clc_group_features: Dict[str, float],
    clc_group_feature_names: List[str],
    clc_group_feature_stats: Optional[Dict[str, Dict[str, float]]] = None,
) -> List[float]:
    """
    Build a normalized grouped CLC feature vector using z-score normalization.
    Missing values default to 0.0 before normalization.
    """
    normalized_vector: List[float] = []

    for feature_name in clc_group_feature_names:
        raw_value = float(_safe_float(clc_group_features.get(feature_name)) or 0.0)

        if clc_group_feature_stats is None:
            normalized_vector.append(raw_value)
            continue

        feature_stats = clc_group_feature_stats.get(feature_name, {"mean": 0.0, "std": 1.0})
        mean_value = float(feature_stats.get("mean", 0.0))
        std_value = float(feature_stats.get("std", 1.0))
        normalized_value = (raw_value - mean_value) / (std_value + 1e-8)
        normalized_vector.append(normalized_value)

    return normalized_vector


def build_node_features(
    graph: nx.MultiDiGraph,
    node_order: List[str],
    node_type_to_idx: Dict[str, int],
    territory_feature_names: Optional[List[str]] = None,
    territory_static_features: Optional[Dict[str, float]] = None,
    territory_feature_stats: Optional[Dict[str, Dict[str, float]]] = None,
    clc_group_feature_names: Optional[List[str]] = None,
    territory_clc_2018_percentage_features: Optional[Dict[str, float]] = None,
    clc_group_feature_stats: Optional[Dict[str, Dict[str, float]]] = None,
) -> torch.Tensor:
    """
    Build a node feature matrix from:
    1) multi-hot node type encoding
    2) value-aware features extracted from `hasAttributeValue`
    3) optional territory-level static numeric features injected only into the territory node

    This allows attribute nodes such as SegmentEndY / SegmentDuration / SegmentStartX
    to carry not only their RDF type, but also the attached numeric / temporal / string value.
    """
    num_nodes = len(node_order)
    num_types = len(node_type_to_idx)
    num_value_features = 28
    num_territory_features = len(territory_feature_names or [])
    num_clc_group_features = len(clc_group_feature_names or [])

    x = torch.zeros(
        (num_nodes, num_types + num_value_features + num_territory_features + num_clc_group_features),
        dtype=torch.float,
    )

    for i, node in enumerate(node_order):
        attrs = graph.nodes[node]
        node_types = attrs.get("node_types", [])

        if not node_types:
            if "Unknown" in node_type_to_idx:
                x[i, node_type_to_idx["Unknown"]] = 1.0
        else:
            for t in node_types:
                t = str(t)
                if t in node_type_to_idx:
                    x[i, node_type_to_idx[t]] = 1.0

        value_features = _extract_value_features_for_node(graph, node)
        event_branch_features = _extract_event_branch_features_for_node(graph, node)
        combined_value_features = value_features + event_branch_features
        x[i, num_types:num_types + num_value_features] = torch.tensor(combined_value_features, dtype=torch.float)

        if _is_territory_node(graph, node):
            territory_feature_vector = []
            if territory_feature_names and territory_static_features:
                territory_feature_vector = _normalize_territory_feature_vector(
                    territory_static_features=territory_static_features,
                    territory_feature_names=territory_feature_names,
                    territory_feature_stats=territory_feature_stats,
                )
                territory_start = num_types + num_value_features
                territory_end = territory_start + num_territory_features
                x[i, territory_start:territory_end] = torch.tensor(territory_feature_vector, dtype=torch.float)

            if clc_group_feature_names and territory_clc_2018_percentage_features is not None:
                grouped_clc_features = _group_clc_features_into_five_main_classes(
                    territory_clc_2018_percentage_features
                )
                clc_group_vector = _normalize_clc_group_feature_vector(
                    clc_group_features=grouped_clc_features,
                    clc_group_feature_names=clc_group_feature_names,
                    clc_group_feature_stats=clc_group_feature_stats,
                )
                clc_start = num_types + num_value_features + num_territory_features
                x[i, clc_start:] = torch.tensor(clc_group_vector, dtype=torch.float)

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
    territory_class_mapping: Optional[Dict[str, int]] = None,
    territory_feature_names: Optional[List[str]] = None,
    territory_feature_stats: Optional[Dict[str, Dict[str, float]]] = None,
    clc_group_feature_names: Optional[List[str]] = None,
    clc_group_feature_stats: Optional[Dict[str, Dict[str, float]]] = None,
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

    nodes = graph.nodes()

    node_order = list(graph.nodes())
    node_to_local_idx = {node: i for i, node in enumerate(node_order)}

    node_type_to_idx = global_node_type_to_idx if global_node_type_to_idx is not None else _node_type_to_index(graph)
    edge_type_to_idx = global_edge_type_to_idx if global_edge_type_to_idx is not None else _edge_type_to_index(graph)

    x = build_node_features(
        graph,
        node_order,
        node_type_to_idx,
        territory_feature_names=territory_feature_names,
        territory_static_features=snapshot_record.get("territory_static_features"),
        territory_feature_stats=territory_feature_stats,
        clc_group_feature_names=clc_group_feature_names,
        territory_clc_2018_percentage_features=snapshot_record.get("territory_clc_2018_percentage_features"),
        clc_group_feature_stats=clc_group_feature_stats,
    )
    edge_index, edge_attr = build_edge_index_and_attr(graph, node_to_local_idx, edge_type_to_idx)

    data = Data(
        x=x,
        edge_index=edge_index,
        edge_attr=edge_attr,
    )

    data.num_type_features = len(node_type_to_idx)
    data.num_value_features = 28
    data.num_territory_static_features = len(territory_feature_names or [])
    data.num_clc_group_features = len(clc_group_feature_names or [])

    # Metadata needed later to retrieve the territory embedding
    data.territory_local_index = int(snapshot_record["territory_local_index"])
    data.territory_id = snapshot_record["territory_id"]
    if "territory_compact_id" in snapshot_record:
        data.territory_compact_id = snapshot_record["territory_compact_id"]

    if territory_class_mapping is not None:
        territory_key = str(snapshot_record["territory_id"])
        class_label = int(territory_class_mapping[territory_key])
        data.y = torch.tensor(class_label, dtype=torch.long)
        data.territory_class = class_label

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
        episode_key = _episode_context_key_from_record(snapshot_record)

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


def thematic_snapshot_list_to_pyg(
    flat_snapshots: List[dict],
    context_index_mappings: Optional[Dict[str, Dict[str, int]]] = None,
    global_node_type_to_idx: Optional[Dict[str, int]] = None,
    global_edge_type_to_idx: Optional[Dict[str, int]] = None,
    territory_class_mapping: Optional[Dict[str, int]] = None,
    territory_feature_names: Optional[List[str]] = None,
    territory_feature_stats: Optional[Dict[str, Dict[str, float]]] = None,
    clc_group_feature_names: Optional[List[str]] = None,
    clc_group_feature_stats: Optional[Dict[str, Dict[str, float]]] = None,
) -> Tuple[List[Data], Dict[str, Dict[str, int]], Dict[str, int], Dict[str, int], Dict[str, int]]:
    """
    Convert the thematic flat snapshot list into a list of PyG Data objects.

    If shared mappings are provided, they are reused as-is.
    If they are omitted, they are built from `flat_snapshots` and returned.

    Returns
    -------
    pyg_data : List[Data]
        Converted PyG snapshots.
    context_index_mappings : dict
        Shared territory/theme/episode index mappings actually used.
    global_node_type_to_idx : dict
        Shared node-type mapping actually used.
    global_edge_type_to_idx : dict
        Shared edge-type mapping actually used.
    territory_class_mapping : dict
        Territory label mapping actually used.
    """
    if context_index_mappings is None:
        context_index_mappings = build_context_index_mappings(flat_snapshots)
    if global_node_type_to_idx is None:
        global_node_type_to_idx = build_global_node_type_to_idx(flat_snapshots)
    if global_edge_type_to_idx is None:
        global_edge_type_to_idx = build_global_edge_type_to_idx(flat_snapshots)
    if territory_class_mapping is None:
        territory_class_mapping = build_territory_class_mapping(flat_snapshots)
    if territory_feature_names is None:
        territory_feature_names = _infer_territory_feature_names(flat_snapshots)
    if territory_feature_stats is None:
        territory_feature_stats = _compute_territory_feature_normalization_stats(
            flat_snapshots,
            territory_feature_names,
        )
    if clc_group_feature_names is None:
        clc_group_feature_names = _infer_clc_group_feature_names(flat_snapshots)
    if clc_group_feature_stats is None:
        clc_group_feature_stats = _compute_clc_group_feature_normalization_stats(
            flat_snapshots,
            clc_group_feature_names,
        )

    pyg_data = [
        snapshot_record_to_pyg_data(
            record,
            context_index_mappings=context_index_mappings,
            global_node_type_to_idx=global_node_type_to_idx,
            global_edge_type_to_idx=global_edge_type_to_idx,
            territory_class_mapping=territory_class_mapping,
            territory_feature_names=territory_feature_names,
            territory_feature_stats=territory_feature_stats,
            clc_group_feature_names=clc_group_feature_names,
            clc_group_feature_stats=clc_group_feature_stats,
        )
        for record in flat_snapshots
    ]

    return (
        pyg_data,
        context_index_mappings,
        global_node_type_to_idx,
        global_edge_type_to_idx,
        territory_class_mapping,
    )


def episode_snapshot_list_to_pyg(
    episode_snapshot_records: List[dict],
    context_index_mappings: Optional[Dict[str, Dict[str, int]]] = None,
    global_node_type_to_idx: Optional[Dict[str, int]] = None,
    global_edge_type_to_idx: Optional[Dict[str, int]] = None,
    territory_class_mapping: Optional[Dict[str, int]] = None,
    territory_feature_names: Optional[List[str]] = None,
    territory_feature_stats: Optional[Dict[str, Dict[str, float]]] = None,
    clc_group_feature_names: Optional[List[str]] = None,
    clc_group_feature_stats: Optional[Dict[str, Dict[str, float]]] = None,
) -> Tuple[List[Data], Dict[str, Dict[str, int]], Dict[str, int], Dict[str, int], Dict[str, int]]:
    """
    Convert the merged episode snapshot list into a list of PyG Data objects.

    If shared mappings are provided, they are reused as-is.
    If they are omitted, they are built from `episode_snapshot_records` and returned.

    Returns
    -------
    pyg_data : List[Data]
        Converted PyG snapshots.
    context_index_mappings : dict
        Shared territory/theme/episode index mappings actually used.
    global_node_type_to_idx : dict
        Shared node-type mapping actually used.
    global_edge_type_to_idx : dict
        Shared edge-type mapping actually used.
    territory_class_mapping : dict
        Territory label mapping actually used.
    """
    if context_index_mappings is None:
        context_index_mappings = build_context_index_mappings(episode_snapshot_records)
    if global_node_type_to_idx is None:
        global_node_type_to_idx = build_global_node_type_to_idx(episode_snapshot_records)
    if global_edge_type_to_idx is None:
        global_edge_type_to_idx = build_global_edge_type_to_idx(episode_snapshot_records)
    if territory_class_mapping is None:
        territory_class_mapping = build_territory_class_mapping(episode_snapshot_records)
    if territory_feature_names is None:
        territory_feature_names = _infer_territory_feature_names(episode_snapshot_records)
    if territory_feature_stats is None:
        territory_feature_stats = _compute_territory_feature_normalization_stats(
            episode_snapshot_records,
            territory_feature_names,
        )
    if clc_group_feature_names is None:
        clc_group_feature_names = _infer_clc_group_feature_names(episode_snapshot_records)
    if clc_group_feature_stats is None:
        clc_group_feature_stats = _compute_clc_group_feature_normalization_stats(
            episode_snapshot_records,
            clc_group_feature_names,
        )

    pyg_data = [
        snapshot_record_to_pyg_data(
            record,
            context_index_mappings=context_index_mappings,
            global_node_type_to_idx=global_node_type_to_idx,
            global_edge_type_to_idx=global_edge_type_to_idx,
            territory_class_mapping=territory_class_mapping,
            territory_feature_names=territory_feature_names,
            territory_feature_stats=territory_feature_stats,
            clc_group_feature_names=clc_group_feature_names,
            clc_group_feature_stats=clc_group_feature_stats,
        )
        for record in episode_snapshot_records
    ]

    return (
        pyg_data,
        context_index_mappings,
        global_node_type_to_idx,
        global_edge_type_to_idx,
        territory_class_mapping,
    )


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