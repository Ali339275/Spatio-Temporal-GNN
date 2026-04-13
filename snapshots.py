import re
from collections import defaultdict, deque
from typing import Dict, List, Tuple, Optional, Set

import networkx as nx
from rdflib import Graph, URIRef, Literal
from rdflib.namespace import RDF
import matplotlib.pyplot as plt

#pip install rdflib networkx

# ============================================================
# 1. Namespaces and core SeTT URIs
# ============================================================

SETT = "http://purl.org/sett/vocab#"

URI_TERRITORIAL_UNIT = URIRef(f"{SETT}TerritorialUnit")
URI_SETT = URIRef(f"{SETT}SeTT")
URI_THEMATIC_TRAJECTORY = URIRef(f"{SETT}ThematicTrajectory")
URI_EPISODE = URIRef(f"{SETT}Episode")

P_HAS_SETT = URIRef(f"{SETT}hasSeTT")
P_HAS_THEMATIC_TRAJECTORY = URIRef(f"{SETT}hasThematicTrajectory")
P_HAS_EPISODE = URIRef(f"{SETT}hasEpisode")
P_HAS_INTRINSIC_ATTRIBUTE = URIRef(f"{SETT}hasIntrinsicAttribute")
P_HAS_ATTRIBUTE_VALUE = URIRef(f"{SETT}hasAttributeValue")
P_HAS_SEQUENCE_ORDER = URIRef(f"{SETT}hasSequenceOrder")

URI_EPISODE_START_DATE = URIRef(f"{SETT}EpisodeStartDate")
URI_EPISODE_END_DATE = URIRef(f"{SETT}EpisodeEndDate")


# ============================================================
# 2. Small utility helpers
# ============================================================

def short_name(uri) -> str:
    """
    Turn a URI into a short readable identifier for debugging and node labels.
    """
    text = str(uri)
    if "#" in text:
        return text.split("#")[-1]
    return text.rstrip("/").split("/")[-1]


def literal_to_python(obj):
    """
    Convert RDF literals to Python values when possible.
    Otherwise return string form.
    """
    if isinstance(obj, Literal):
        try:
            return obj.toPython()
        except Exception:
            return str(obj)
    return str(obj)


def node_is_uri(node) -> bool:
    """
    Check whether a node is an RDF URIRef.
    """
    return isinstance(node, URIRef)


# ============================================================
# 3. Load the Autumn KG
# ============================================================

TTL_PATH = "EnvironmentalDynamics-Autumn-Evian-tracesKG.ttl"

kg = Graph()
kg.parse(TTL_PATH, format="turtle")

print(f"Loaded triples: {len(kg)}")


# ============================================================
# 4. Build adjacency once for efficient neighborhood search
# ============================================================
# We build an undirected adjacency view for k-hop traversal.
# This is only used to find neighborhood nodes around an episode.
# The original edge direction is preserved later in the snapshot graph.

adjacency: Dict[URIRef, Set[URIRef]] = defaultdict(set)

for s, p, o in kg:
    if node_is_uri(s) and node_is_uri(o):
        adjacency[s].add(o)
        adjacency[o].add(s)


# ============================================================
# 5. Search the KG to collect all territories
# ============================================================
# A TerritorialUnit is any subject with:
#     (?territory rdf:type sett:TerritorialUnit)

territories = sorted(set(kg.subjects(RDF.type, URI_TERRITORIAL_UNIT)), key=str)

print(f"Number of territorial units found: {len(territories)}")


# ============================================================
# 6. For each territory, find its SeTT node(s), thematic trajectory(ies),
#    and episode(s)
# ============================================================
# We respect the ontology chain:
# Territory --hasSeTT--> SeTT --hasThematicTrajectory--> ThematicTrajectory --hasEpisode--> Episode

def get_sett_nodes_for_territory(territory: URIRef) -> List[URIRef]:
    return list(kg.objects(territory, P_HAS_SETT))


def get_thematic_trajectories(sett_node: URIRef) -> List[URIRef]:
    return list(kg.objects(sett_node, P_HAS_THEMATIC_TRAJECTORY))


def get_episodes_for_thematic_trajectory(tt_node: URIRef) -> List[URIRef]:
    return list(kg.objects(tt_node, P_HAS_EPISODE))


def get_episode_sequence_order(episode: URIRef) -> Optional[int]:
    """
    Recover the order of the episode inside its thematic trajectory.
    """
    for order_literal in kg.objects(episode, P_HAS_SEQUENCE_ORDER):
        try:
            return int(order_literal)
        except Exception:
            pass
    return None


def get_episode_time_interval(episode: URIRef) -> Tuple[Optional[str], Optional[str]]:
    """
    Recover the start and end date of the episode by following:
        Episode --hasIntrinsicAttribute--> EpisodeStartDate / EpisodeEndDate node
        attribute node --hasAttributeValue--> time URI or literal

    Returns:
        (start_value, end_value) as strings or None
    """
    start_value = None
    end_value = None

    for attr_node in kg.objects(episode, P_HAS_INTRINSIC_ATTRIBUTE):
        attr_types = set(kg.objects(attr_node, RDF.type))

        if URI_EPISODE_START_DATE in attr_types:
            values = list(kg.objects(attr_node, P_HAS_ATTRIBUTE_VALUE))
            if values:
                start_value = short_name(values[0])

        if URI_EPISODE_END_DATE in attr_types:
            values = list(kg.objects(attr_node, P_HAS_ATTRIBUTE_VALUE))
            if values:
                end_value = short_name(values[0])

    return start_value, end_value


# ============================================================
# 7. Time feature construction
# ============================================================
# Here we turn the episode interval into simple numeric features.
# The KG stores dates as identifiers like:
#    http://purl.org/traces/dataset/time/19871015
# We extract YYYYMMDD as integers and derive a simple duration.
#
# This is not yet the final learnable representation.
# It is just the feature vector we will store in the snapshot container.

def parse_compact_date(date_text: Optional[str]) -> Optional[int]:
    """
    Extract integer YYYYMMDD if possible.
    Example: '19871015' -> 19871015
    """
    if date_text is None:
        return None
    m = re.search(r"(\d{8})", str(date_text))
    if m:
        return int(m.group(1))
    return None


def build_time_features(start_text: Optional[str], end_text: Optional[str]) -> List[float]:
    """
    Build a simple numeric time feature vector:
        [start_yyyymmdd, end_yyyymmdd, duration_proxy]

    duration_proxy is just end - start in integer space as a simple placeholder.
    Later you can replace this by a better duration computation.
    """
    start_int = parse_compact_date(start_text)
    end_int = parse_compact_date(end_text)

    start_val = float(start_int) if start_int is not None else 0.0
    end_val = float(end_int) if end_int is not None else 0.0

    if start_int is not None and end_int is not None:
        duration_proxy = float(end_int - start_int)
    else:
        duration_proxy = 0.0

    return [start_val, end_val, duration_proxy]


# ============================================================
# 8. Space feature construction
# ============================================================
# This KG file does not appear to directly expose explicit coordinates
# for TerritorialUnit nodes.
#
# So here we keep a simple placeholder representation.
# You can later replace this by real spatial coordinates if you get them
# from another file or another part of the project.
#
# For now we store a deterministic simple feature:
#   [territory_index_as_float]
#
# This is only a placeholder metadata vector, not a final spatial encoding.

territory_global_order = {territory: i for i, territory in enumerate(territories)}

def build_space_features(territory: URIRef) -> List[float]:
    return [float(territory_global_order[territory])]


# ============================================================
# 9. 2-hop neighborhood extraction around an episode anchor
# ============================================================
# This function finds all nodes reachable within 2 hops from the episode node
# using the undirected adjacency view.
#
# Then we include all triples between the selected nodes to build the local snapshot.

def get_k_hop_nodes(anchor: URIRef, k: int = 1) -> Set[URIRef]:
    visited = set([anchor])
    queue = deque([(anchor, 0)])

    while queue:
        current, dist = queue.popleft()
        if dist == k:
            continue
        for neigh in adjacency.get(current, []):
            if neigh not in visited:
                visited.add(neigh)
                queue.append((neigh, dist + 1))
    return visited


def build_snapshot_graph(sub_nodes: Set[URIRef]) -> nx.MultiDiGraph:
    """
    Build a local directed multi-graph from all triples whose subject and object
    are both inside the selected node set.

    We also keep:
    - node_uri
    - node_label
    - node_types
    on each node
    """
    G = nx.MultiDiGraph()

    # Add nodes first with type information
    for node in sub_nodes:
        node_types = [short_name(t) for t in kg.objects(node, RDF.type)]
        G.add_node(
            str(node),
            node_uri=str(node),
            node_label=short_name(node),
            node_types=node_types
        )

    # Add directed typed edges for all URI-to-URI triples inside the subgraph
    for s, p, o in kg:
        if node_is_uri(s) and node_is_uri(o) and s in sub_nodes and o in sub_nodes:
            G.add_edge(
                str(s),
                str(o),
                key=str(p),
                predicate=str(p),
                predicate_label=short_name(p)
            )

    return G


def get_territory_local_index(G: nx.MultiDiGraph, territory: URIRef) -> int:
    """
    Return the position of the territory node in the graph node ordering.
    This is useful later to retrieve the correct row from the GNN output matrix.
    """
    territory_uri = str(territory)
    node_list = list(G.nodes())
    if territory_uri not in node_list:
        raise ValueError(f"Territory {territory_uri} not found inside its own snapshot graph.")
    return node_list.index(territory_uri)


# ============================================================
# 10. Main container creation:
#     snapshots[territory_id][episode_index] = {...}
# ============================================================

snapshots: Dict[str, Dict[int, dict]] = defaultdict(dict)

# We also keep a flat list version because it is convenient later for batching.
flat_snapshots: List[dict] = []

for territory in territories:
    territory_id = str(territory)

    # --------------------------------------------------------
    # Search step 1: collect all SeTT nodes attached to this territory
    # --------------------------------------------------------
    sett_nodes = get_sett_nodes_for_territory(territory)

    # A territory may have one or several SeTT nodes, so we respect the graph as it is.
    for sett_node in sett_nodes:

        # --------------------------------------------------------
        # Search step 2: from the SeTT node, collect all thematic trajectories
        # --------------------------------------------------------
        thematic_trajectories = get_thematic_trajectories(sett_node)

        for tt_node in thematic_trajectories:

            # --------------------------------------------------------
            # Search step 3: from each thematic trajectory, collect all episodes
            # --------------------------------------------------------
            episodes = get_episodes_for_thematic_trajectory(tt_node)

            for episode in episodes:
                # Recover the episode order if available
                episode_index = get_episode_sequence_order(episode)

                # If no sequence order exists, we can fallback to a large index
                # or later sort by start date. For now we keep a fallback.
                if episode_index is None:
                    episode_index = 999999

                # --------------------------------------------------------
                # Recover time interval for this episode
                # --------------------------------------------------------
                start_text, end_text = get_episode_time_interval(episode)
                time_features = build_time_features(start_text, end_text)

                # --------------------------------------------------------
                # Build space features for this territory
                # --------------------------------------------------------
                space_features = build_space_features(territory)

                # --------------------------------------------------------
                # Build 2-hop neighborhood around the EPISODE anchor
                # --------------------------------------------------------
                sub_nodes = get_k_hop_nodes(episode, k=2)

                # IMPORTANT:
                # we make sure the territory itself is included,
                # because we want to retrieve its embedding later.
                sub_nodes.add(territory)

                # Build local graph
                G_u_t = build_snapshot_graph(sub_nodes)

                # Find the local node index of the territory in this local graph
                territory_local_index = get_territory_local_index(G_u_t, territory)

                # Create a snapshot record
                snapshot_record = {
                    "graph": G_u_t,
                    "territory_local_index": territory_local_index,
                    "episode_id": str(episode),
                    "territory_id": territory_id,
                    "thematic_trajectory_id": str(tt_node),
                    "sett_id": str(sett_node),
                    "time_features": time_features,
                    "space_features": space_features,
                    "episode_start": start_text,
                    "episode_end": end_text,
                }

                # Save it in the 2D container:
                # row = territory, column = episode index
                snapshots[territory_id][episode_index] = snapshot_record

                # Also keep a flat copy for easier batching later
                flat_snapshots.append(snapshot_record)


# ============================================================
# 11. Optional: sort each territory row by episode index
# ============================================================

snapshots_sorted: Dict[str, List[dict]] = {}

for territory_id, episode_dict in snapshots.items():
    ordered_records = [episode_dict[k] for k in sorted(episode_dict.keys())]
    snapshots_sorted[territory_id] = ordered_records


# ============================================================
# 12. Inspect what we built
# ============================================================

print(f"Total territory rows in snapshot container: {len(snapshots_sorted)}")
print(f"Total snapshot cells created: {sum(len(v) for v in snapshots_sorted.values())}")

# Show one example territory row

# example_territory_id = next(iter(snapshots_sorted.keys()))
example_territory_id = "http://purl.org/traces/dataset/geo/FR74005"
print(f"\nExample territory row: {example_territory_id}")

for i, rec in enumerate(snapshots_sorted[example_territory_id], start=1):
    print(f"  Episode slot {i}")
    print(f"    episode_id            = {rec['episode_id']}")
    print(f"    territory_local_index = {rec['territory_local_index']}")
    print(f"    episode_start         = {rec['episode_start']}")
    print(f"    episode_end           = {rec['episode_end']}")
    print(f"    time_features         = {rec['time_features']}")
    print(f"    space_features        = {rec['space_features']}")
    print(f"    graph_nodes           = {rec['graph'].number_of_nodes()}")
    print(f"    graph_edges           = {rec['graph'].number_of_edges()}")

# ============================================================
# 13. plot snapshot
# ============================================================
def plot_snapshot(
    snapshot_record,
    figsize=(12, 8),
    with_edge_labels=True,
    node_size=1800,
    font_size=9,
    seed=42
):
    """
    Plot one snapshot stored in the container.

    Parameters
    ----------
    snapshot_record : dict
        One entry from:
            snapshots[territory_id][episode_index]
        or one element of:
            snapshots_sorted[territory_id]

        It must contain:
            - "graph"
            - "territory_local_index"
            - "territory_id"
            - "episode_id"

    figsize : tuple
        Figure size.

    with_edge_labels : bool
        Whether to draw predicate labels on edges.

    node_size : int
        Node size for plotting.

    font_size : int
        Font size for node and edge labels.

    seed : int
        Seed for the spring layout.
    """
    G = snapshot_record["graph"]
    territory_local_index = snapshot_record["territory_local_index"]
    territory_id = snapshot_record["territory_id"]
    episode_id = snapshot_record["episode_id"]

    # NetworkX node ordering used when territory_local_index was stored
    node_list = list(G.nodes())
    territory_node = node_list[territory_local_index]

    # Build readable node labels
    node_labels = {}
    for n, data in G.nodes(data=True):
        label = data.get("node_label", n)
        node_types = data.get("node_types", [])
        if node_types:
            node_labels[n] = f"{label}\n[{', '.join(node_types[:2])}]"
        else:
            node_labels[n] = label

    # Highlight the target territory node
    node_colors = []
    for n in G.nodes():
        if n == territory_node:
            node_colors.append("tomato")
        else:
            node_colors.append("lightblue")

    # Layout
    pos = nx.spring_layout(G, seed=seed)

    plt.figure(figsize=figsize)
    nx.draw_networkx_nodes(
        G,
        pos,
        node_color=node_colors,
        node_size=node_size,
        edgecolors="black",
        linewidths=0.8
    )
    nx.draw_networkx_labels(
        G,
        pos,
        labels=node_labels,
        font_size=font_size
    )
    nx.draw_networkx_edges(
        G,
        pos,
        arrows=True,
        arrowstyle="->",
        arrowsize=14,
        width=1.3,
        alpha=0.8
    )

    if with_edge_labels:
        # For MultiDiGraph, build edge labels from (u, v, key)
        edge_labels = {}
        for u, v, key, data in G.edges(keys=True, data=True):
            edge_labels[(u, v)] = data.get("predicate_label", key.split("#")[-1] if "#" in key else key.split("/")[-1])

        nx.draw_networkx_edge_labels(
            G,
            pos,
            edge_labels=edge_labels,
            font_size=max(6, font_size - 1),
            rotate=False
        )

    plt.title(
        f"Snapshot graph\nTerritory: {territory_id}\nEpisode: {episode_id}",
        fontsize=12
    )
    plt.axis("off")
    plt.tight_layout()
    plt.show()


example_territory_id = "http://purl.org/traces/dataset/geo/FR74005"
example_snapshot = snapshots_sorted[example_territory_id][1]

plot_snapshot(example_snapshot)


# ============================================================
# 14. How this will be used later
# ============================================================
#
# - The GNN stage will receive only:
#       snapshot_record["graph"]
#
# - After the GNN outputs embeddings for all nodes in that graph,
#   we will retrieve the territory embedding using:
#       snapshot_record["territory_local_index"]
#
# - Then we will concatenate:
#       territory_embedding || time_features || space_features
#
# - Finally, we will regroup these per-territory across episode slots
#   and pass them to TTE / THAM.


# ============================================================
# 15. Optional helper: flatten into a batchable list
# ============================================================

def get_batchable_snapshot_list(snapshots_sorted: Dict[str, List[dict]]) -> List[dict]:
    """
    Flatten the territory x episode container into one list.
    This is useful because GNN frameworks usually batch lists of graph objects.
    """
    batch_list = []
    for territory_id, episode_records in snapshots_sorted.items():
        for rec in episode_records:
            batch_list.append(rec)
    return batch_list


batchable_snapshots = get_batchable_snapshot_list(snapshots_sorted)
print(f"\nBatchable snapshot list size: {len(batchable_snapshots)}")