import re
from collections import defaultdict
from typing import Dict, List, Tuple, Optional, Set, Any
from datetime import datetime

import networkx as nx
from rdflib import Graph, URIRef, Literal, Namespace
from rdflib.namespace import RDF
from pathlib import Path
import matplotlib.pyplot as plt

# pip install rdflib networkx scipy


# 1- Classes and relations URIs from Ontology schema  
# we use URIRef to create an RDF URI object

DEFAULT_TERRITORY_METADATA_TTL_PATH = "./dataset/LIS_SETT_GeoTraces.ttl"
DEFAULT_CLC_METADATA_TTL_PATH = "./dataset/CLC_cube_Yearly.ttl"
DEFAULT_CLC_TARGET_TIME = "20181231"
CLC_PERCENT_INDICATORS = [
    "clc_11", "clc_12", "clc_13", "clc_14",
    "clc_21", "clc_22", "clc_23", "clc_24",
    "clc_31", "clc_32", "clc_33", "clc_41", "clc_51",
]


SETT = "http://purl.org/sett/vocab#"
TSN = Namespace("http://purl.org/net/tsn#")
TRACES_GEO = Namespace("http://purl.org/traces/dataset/geo/")


URI_TERRITORIAL_UNIT = URIRef(f"{SETT}TerritorialUnit")
URI_SETT = URIRef(f"{SETT}SeTT")
URI_THEMATIC_TRAJECTORY = URIRef(f"{SETT}ThematicTrajectory")
URI_EPISODE = URIRef(f"{SETT}Episode")
URI_THEME = URIRef(f"{SETT}Theme")
URI_EVENT = URIRef(f"{SETT}Event")
URI_SEGMENT = URIRef(f"{SETT}Segment")
URI_TRANSITION_POINT = URIRef(f"{SETT}TransitionPoint")
URI_STRUCTURED_TRAJECTORY = URIRef(f"{SETT}StructuredTrajectory")
URI_RAW_TRAJECTORY = URIRef(f"{SETT}RawTrajectory")
URI_SLICE = URIRef(f"{SETT}Slice")

P_HAS_SETT = URIRef(f"{SETT}hasSeTT")
P_HAS_THEMATIC_TRAJECTORY = URIRef(f"{SETT}hasThematicTrajectory")
P_HAS_EPISODE = URIRef(f"{SETT}hasEpisode")
P_HAS_THEME = URIRef(f"{SETT}hasTheme")
P_HAS_EVENT = URIRef(f"{SETT}hasEvent")
P_HAS_SEGMENT = URIRef(f"{SETT}hasSegment")
P_HAS_TRANSITION_POINT = URIRef(f"{SETT}hasTransitionPoint")
P_HAS_INTRINSIC_ATTRIBUTE = URIRef(f"{SETT}hasIntrinsicAttribute")
P_HAS_ATTRIBUTE_VALUE = URIRef(f"{SETT}hasAttributeValue")
P_HAS_SEQUENCE_ORDER = URIRef(f"{SETT}hasSequenceOrder")
P_EPISODE_IS_ANNOTATED_FROM = URIRef(f"{SETT}episodeIsAnnotatedFrom")
P_EVENT_IS_ANNOTATED_FROM = URIRef(f"{SETT}eventIsAnnotatedFrom")
P_SEGMENT_IS_CALCULATED_FROM = URIRef(f"{SETT}segmentIsCalculatedFrom")
P_HAS_SLICE = URIRef(f"{SETT}hasSlice")
P_MONITORS_INDICATOR = URIRef(f"{SETT}monitorsIndicator")

URI_EPISODE_START_DATE = URIRef(f"{SETT}EpisodeStartDate")
URI_EPISODE_END_DATE = URIRef(f"{SETT}EpisodeEndDate")

# Predicates that are allowed inside the constrained snapshot.
SNAPSHOT_FORWARD_PREDICATES = {
    P_HAS_SETT,
    P_HAS_THEMATIC_TRAJECTORY,
    P_HAS_EPISODE,
    P_HAS_THEME,
    P_HAS_EVENT,
    P_HAS_SEGMENT,
    P_HAS_TRANSITION_POINT,
    P_HAS_INTRINSIC_ATTRIBUTE,
    P_HAS_ATTRIBUTE_VALUE,
    P_HAS_SEQUENCE_ORDER,
    P_EPISODE_IS_ANNOTATED_FROM,
    P_EVENT_IS_ANNOTATED_FROM,
    P_SEGMENT_IS_CALCULATED_FROM,
    P_HAS_SLICE,
    P_MONITORS_INDICATOR,
}


# 2- helper functions


def short_name(uri) -> str:
    text = str(uri)
    if "#" in text:
        return text.split("#")[-1]
    return text.rstrip("/").split("/")[-1]



#If the object is an RDF Literal, return python value
#if it is not, return it as string 
def literal_to_python(obj):
    if isinstance(obj, Literal):
        try:
            return obj.toPython()
        except Exception:
            return str(obj)
    return str(obj)



def node_is_uri(node) -> bool:
    return isinstance(node, URIRef)


def node_is_literal(node) -> bool:
    return isinstance(node, Literal)


def graph_node_id(node) -> str:
    """
    Stable node id used inside the NetworkX graph.
    - URI nodes keep their URI string.
    - Literal nodes are prefixed so they do not collide with URI strings.
    - so the literal can appear as a node in NetworkX graph without colliding
    """
    if isinstance(node, URIRef):
        return str(node)
    if isinstance(node, Literal):
        datatype = str(node.datatype) if node.datatype else "none"
        return f"literal::{str(node)}::{datatype}"
    return str(node)



# 3- Load the Evian KG


# DEFAULT_TTL_PATH = "./dataset/EnvironmentalDynamics-Autumn-Evian-tracesKG.ttl"
# DEFAULT_TTL_PATH = "./dataset/EnvironmentalDynamics-Spring-Evian-tracesKG.ttl"
# DEFAULT_TTL_PATH = "./dataset/EnvironmentalDynamics-All-years-Evian-tracesKG.ttl"
DEFAULT_TTL_PATH = "./dataset/EnvironmentalDynamics-Spring-Fribourg-tracesKG.ttl"

# These globals are initialized by initialize_context().
kg: Optional[Graph] = None
territories: List[URIRef] = []
triples_by_subject: Dict[URIRef, List[Tuple[URIRef, URIRef, Any]]] = defaultdict(list)
triples_by_object: Dict[URIRef, List[Tuple[Any, URIRef, URIRef]]] = defaultdict(list)
territory_global_order: Dict[URIRef, int] = {}
territory_static_metadata: Dict[str, Dict[str, float]] = {}
territory_clc_2018_percentage_metadata: Dict[str, Dict[str, float]] = {}



def _safe_float(value: Any) -> Optional[float]:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _local_geo_identifier(uri: URIRef) -> str:
    text = str(uri)
    return short_name(text)


def load_territory_static_metadata(
    ttl_path: str = DEFAULT_TERRITORY_METADATA_TTL_PATH,
    verbose: bool = True,
) -> Dict[str, Dict[str, float]]:
    """
    Parse territory-level static numeric descriptors from a companion TTL file.

    The returned dict is keyed by the compact territory identifier, for example:
        metadata["CH2008"] = {"areaInM2": 1276203.79, ...}

    Only numeric values are kept. URI/object references such as country, studyArea,
    and owl:sameAs are intentionally ignored at this stage.
    """
    metadata_path = Path(ttl_path)
    if not metadata_path.exists():
        if verbose:
            print(f"Territory metadata TTL not found at: {ttl_path}")
        return {}

    metadata_graph = Graph()
    metadata_graph.parse(str(metadata_path), format="turtle")

    numeric_predicates = {
        URIRef(f"{SETT}areaInHAnLake"): "areaInHAnLake",
        URIRef(f"{SETT}areaInM2"): "areaInM2",
        URIRef(f"{SETT}maxElevationMeters"): "maxElevationMeters",
        URIRef(f"{SETT}maxSlopeDegrees"): "maxSlopeDegrees",
        URIRef(f"{SETT}meanElevationMeters"): "meanElevationMeters",
        URIRef(f"{SETT}meanSlopeDegrees"): "meanSlopeDegrees",
        URIRef(f"{SETT}minElevationMeters"): "minElevationMeters",
        URIRef(f"{SETT}minSlopeDegrees"): "minSlopeDegrees",
        URIRef(f"{SETT}stdElevationMeters"): "stdElevationMeters",
        URIRef(f"{SETT}stdSlopeDegrees"): "stdSlopeDegrees",
        URIRef(f"{SETT}totalAreaInM2"): "totalAreaInM2",
    }

    metadata: Dict[str, Dict[str, float]] = defaultdict(dict)
    territory_type_uri = URIRef(f"{SETT}TerritorialUnit")

    for territory in metadata_graph.subjects(RDF.type, territory_type_uri):
        territory_key = _local_geo_identifier(territory)

        for predicate_uri, feature_name in numeric_predicates.items():
            for value in metadata_graph.objects(territory, predicate_uri):
                numeric_value = _safe_float(literal_to_python(value))
                if numeric_value is not None:
                    metadata[territory_key][feature_name] = numeric_value
                    break

    if verbose:
        print(f"Loaded static metadata for {len(metadata)} territories from {ttl_path}")

    return dict(metadata)


# --- CLC percentage metadata loader ---
def load_clc_percentage_metadata(
    ttl_path: str = DEFAULT_CLC_METADATA_TTL_PATH,
    target_time: str = DEFAULT_CLC_TARGET_TIME,
    indicator_names: Optional[List[str]] = None,
    verbose: bool = True,
) -> Dict[str, Dict[str, float]]:
    """
    Parse CLC percentage observations for one target timestamp and return a dict
    keyed by compact territory identifier.

    Example:
        metadata["CH2008"] = {
            "clc_11": 0.0,
            "clc_12": 3.5,
            ...
        }

    Only observations with:
    - unitMeasure = unit:PERCENT
    - dimensionTime = traces-time:<target_time>
    are kept.
    Missing indicators are filled with 0.0 for consistency.
    """
    clc_path = Path(ttl_path)
    indicator_names = indicator_names or list(CLC_PERCENT_INDICATORS)

    if not clc_path.exists():
        if verbose:
            print(f"CLC metadata TTL not found at: {ttl_path}")
        return {}

    graph = Graph()
    graph.parse(str(clc_path), format="turtle")

    qb_observation = URIRef("http://purl.org/linked-data/cube#Observation")
    qb_data_set = URIRef("http://purl.org/linked-data/cube#dataSet")
    dataset_uri = URIRef("http://purl.org/traces/dataset/qb/CLC-dataset")
    dimension_area = URIRef("http://purl.org/traces/dataset/qb/dimensionArea")
    dimension_indicator = URIRef("http://purl.org/traces/dataset/qb/dimensionIndicator")
    dimension_time = URIRef("http://purl.org/traces/dataset/qb/dimensionTime")
    measure_land_cover = URIRef("http://purl.org/traces/dataset/qb/measureLandCover")
    unit_measure = URIRef("http://purl.org/linked-data/sdmx/2009/attribute#unitMeasure")
    percent_unit = URIRef("http://qudt.org/vocab/unit/PERCENT")
    target_time_uri = URIRef(f"http://purl.org/traces/dataset/time/{target_time}")

    indicator_uris = {
        URIRef(f"http://purl.org/sett/codelist/{indicator_name}"): indicator_name
        for indicator_name in indicator_names
    }

    metadata: Dict[str, Dict[str, float]] = {}

    for obs in graph.subjects(RDF.type, qb_observation):
        if (obs, qb_data_set, dataset_uri) not in graph:
            continue
        if (obs, unit_measure, percent_unit) not in graph:
            continue
        if (obs, dimension_time, target_time_uri) not in graph:
            continue

        territory_uri = graph.value(obs, dimension_area)
        indicator_uri = graph.value(obs, dimension_indicator)
        measure_value = graph.value(obs, measure_land_cover)

        if territory_uri is None or indicator_uri is None or measure_value is None:
            continue
        if indicator_uri not in indicator_uris:
            continue

        territory_key = _local_geo_identifier(territory_uri)
        indicator_name = indicator_uris[indicator_uri]
        numeric_value = _safe_float(literal_to_python(measure_value))
        if numeric_value is None:
            continue

        if territory_key not in metadata:
            metadata[territory_key] = {indicator_name: 0.0 for indicator_name in indicator_names}
        metadata[territory_key][indicator_name] = float(numeric_value)

    for territory_key in metadata:
        for indicator_name in indicator_names:
            metadata[territory_key].setdefault(indicator_name, 0.0)

    if verbose:
        print(
            f"Loaded CLC percentage metadata for {len(metadata)} territories "
            f"at time {target_time} from {ttl_path}"
        )

    return metadata


def initialize_context(ttl_path: str = DEFAULT_TTL_PATH, verbose: bool = True) -> None:
    """
    Load the RDF graph, build subject/object indexes, collect territories,
    and initialize the territory ordering used by placeholder space features.
    """
    global kg, territories, triples_by_subject, triples_by_object, territory_global_order

    kg = Graph()
    kg.parse(ttl_path, format="turtle")

    triples_by_subject = defaultdict(list)
    triples_by_object = defaultdict(list)

    for s, p, o in kg:
        if node_is_uri(s):
            triples_by_subject[s].append((s, p, o))
        if node_is_uri(o):
            triples_by_object[o].append((s, p, o))

    territories = sorted(set(kg.subjects(RDF.type, URI_TERRITORIAL_UNIT)), key=str)
    territory_global_order = {territory: i for i, territory in enumerate(territories)}

    if verbose:
        print(f"Loaded triples: {len(kg)}")
        print(f"Number of territorial units found: {len(territories)}")








# 6- Ontology-guided helper functions
# to recover the main thematic trajectory structure of SeTT for one territory
# SETT -> Thematic trajectory -> Episode -> episode order -> episode intervals

def get_sett_nodes_for_territory(territory: URIRef) -> List[URIRef]:
    return list(kg.objects(territory, P_HAS_SETT))


def get_thematic_trajectories(sett_node: URIRef) -> List[URIRef]:
    return list(kg.objects(sett_node, P_HAS_THEMATIC_TRAJECTORY))


def get_episodes_for_thematic_trajectory(tt_node: URIRef) -> List[URIRef]:
    return list(kg.objects(tt_node, P_HAS_EPISODE))


def get_theme_for_thematic_trajectory(tt_node: URIRef) -> List[URIRef]:
    return list(kg.objects(tt_node, P_HAS_THEME))

def get_event_for_thematic_trajectory(tt_node: URIRef) ->List[URIRef]:
    return list(kg.objects(tt_node, P_HAS_EVENT))

def get_episode_sequence_order(episode: URIRef) -> Optional[int]:
    for order_literal in kg.objects(episode, P_HAS_SEQUENCE_ORDER):
        try:
            return int(order_literal)
        except Exception:
            pass
    return None


def get_episode_time_interval(episode: URIRef) -> Tuple[Optional[str], Optional[str]]:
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



# 7- Time and space feature construction

# regular expression that looks inside date_text for a sequence of exactly 8 digits
def parse_compact_date(date_text: Optional[str]) -> Optional[int]:
    if date_text is None:
        return None
    m = re.search(r"(\d{8})", str(date_text))
    if m:
        return int(m.group(1))
    return None


def build_time_features(start_text: Optional[str], end_text: Optional[str]) -> List[float]:
    start_int = parse_compact_date(start_text)
    end_int = parse_compact_date(end_text)

    if start_int is not None:
        start_date = datetime.strptime(str(start_int), "%Y%m%d")
        start_val = float(start_int)
    else:
        start_date = None
        start_val = 0.0

    if end_int is not None:
        end_date = datetime.strptime(str(end_int), "%Y%m%d")
        end_val = float(end_int)
    else:
        end_date = None
        end_val = 0.0

    if start_date is not None and end_date is not None:
        duration_days = float((end_date - start_date).days)
    else:
        duration_days = 0.0

    return [start_val, end_val, duration_days]



def build_space_features(territory: URIRef) -> List[float]:
    return [float(territory_global_order[territory])]


def ensure_context_initialized() -> None:
    """Ensure the RDF graph context has been initialized before snapshot building."""
    if kg is None:
        raise RuntimeError(
            "Context is not initialized. Call initialize_context(ttl_path=...) before using snapshot functions."
        )



# 8- Constrained snapshot extraction


def collect_snapshot_nodes(
    territory: URIRef,
    sett_node: URIRef,
    thematic_trajectory: URIRef,
    episode: URIRef,
) -> Set[Any]:
    """
    Build a focused ontology-guided local subgraph for one
    (territory, thematic trajectory, episode) tuple.

    This excludes sibling Episode nodes from the same thematic trajectory.
    """

    #the list of nodes we have decided belong to this snapshot, stores unique elements only
    selected_nodes: Set[Any] = {territory, sett_node, thematic_trajectory, episode}

    # Keep track of nodes that are directly attached to the target episode.
    # Only these nodes will be allowed to drive the next expansion step.
    episode_local_nodes: Set[URIRef] = set()
    attribute_nodes: Set[URIRef] = set()

    # Include the theme(s) attached to the thematic trajectory.
    for theme in get_theme_for_thematic_trajectory(thematic_trajectory):
        if node_is_uri(theme):
            selected_nodes.add(theme)

    # Include event node(s) attached to the same thematic trajectory.
    # These events are part of the same local semantic context as the episode.
    trajectory_events: Set[URIRef] = set()
    for event in get_event_for_thematic_trajectory(thematic_trajectory):
        if node_is_uri(event):
            selected_nodes.add(event)
            trajectory_events.add(event)


    # 1. Direct outgoing neighbors from the target episode

    for _, p, o in triples_by_subject.get(episode, []):
        if p in SNAPSHOT_FORWARD_PREDICATES and node_is_uri(o):
            # Exclude sibling episodes if any appear here
            if URI_EPISODE in set(kg.objects(o, RDF.type)) and o != episode:
                continue
            selected_nodes.add(o)
            episode_local_nodes.add(o)


    # 2. Direct incoming neighbors pointing to the target episode only

    # This allows us to keep nodes like the parent thematic trajectory if needed,
    # but avoids broad incoming search on territory / sett / thematic trajectory.
    for s, p, o in triples_by_object.get(episode, []):
        if p in SNAPSHOT_FORWARD_PREDICATES and node_is_uri(s):
            if URI_EPISODE in set(kg.objects(s, RDF.type)) and s != episode:
                continue
            selected_nodes.add(s)


    # 3. One extra constrained expansion only from nodes that are
    #    directly attached to the target episode
    for node in list(episode_local_nodes):
        for _, p, o in triples_by_subject.get(node, []):
            if p not in SNAPSHOT_FORWARD_PREDICATES:
                continue

            if node_is_uri(o):
                if URI_EPISODE in set(kg.objects(o, RDF.type)) and o != episode:
                    continue
                selected_nodes.add(o)
                if p == P_HAS_INTRINSIC_ATTRIBUTE:
                    attribute_nodes.add(o)
            elif p == P_HAS_ATTRIBUTE_VALUE and node_is_literal(o):
                selected_nodes.add(o)

        for s, p, o in triples_by_object.get(node, []):
            if p in SNAPSHOT_FORWARD_PREDICATES and node_is_uri(s):
                if URI_EPISODE in set(kg.objects(s, RDF.type)) and s != episode:
                    continue
                selected_nodes.add(s)

    # 4. One more constrained expansion from discovered attribute nodes
    #    so we also include their literal values connected by hasAttributeValue.
    for attr_node in list(attribute_nodes):
        for _, p, o in triples_by_subject.get(attr_node, []):
            if p == P_HAS_ATTRIBUTE_VALUE and node_is_literal(o):
                selected_nodes.add(o)
            elif p in SNAPSHOT_FORWARD_PREDICATES and node_is_uri(o):
                selected_nodes.add(o)

    # 5. Expand the event branch attached to the same thematic trajectory.
    #    This includes: event -> eventIsAnnotatedFrom -> annotated node ->
    #    intrinsic attributes -> literal values.
    event_local_nodes: Set[URIRef] = set()
    event_attribute_nodes: Set[URIRef] = set()

    for event in list(trajectory_events):
        for _, p, o in triples_by_subject.get(event, []):
            if p in SNAPSHOT_FORWARD_PREDICATES and node_is_uri(o):
                selected_nodes.add(o)
                event_local_nodes.add(o)

        for s, p, o in triples_by_object.get(event, []):
            if p in SNAPSHOT_FORWARD_PREDICATES and node_is_uri(s):
                selected_nodes.add(s)

    for node in list(event_local_nodes):
        for _, p, o in triples_by_subject.get(node, []):
            if p not in SNAPSHOT_FORWARD_PREDICATES:
                continue

            if node_is_uri(o):
                selected_nodes.add(o)
                if p == P_HAS_INTRINSIC_ATTRIBUTE:
                    event_attribute_nodes.add(o)
            elif p == P_HAS_ATTRIBUTE_VALUE and node_is_literal(o):
                selected_nodes.add(o)

        for s, p, o in triples_by_object.get(node, []):
            if p in SNAPSHOT_FORWARD_PREDICATES and node_is_uri(s):
                selected_nodes.add(s)

    for attr_node in list(event_attribute_nodes):
        for _, p, o in triples_by_subject.get(attr_node, []):
            if p == P_HAS_ATTRIBUTE_VALUE and node_is_literal(o):
                selected_nodes.add(o)
            elif p in SNAPSHOT_FORWARD_PREDICATES and node_is_uri(o):
                selected_nodes.add(o)

    return selected_nodes


def build_snapshot_graph(sub_nodes: Set[Any]) -> nx.MultiDiGraph:
    """
    Build a constrained local directed multi-graph from selected URI nodes.
    Only selected ontology predicates are preserved.
    """

    G = nx.MultiDiGraph()

    for node in sub_nodes:
        node_id = graph_node_id(node)

        if node_is_uri(node):
            node_types = [short_name(t) for t in kg.objects(node, RDF.type)]
            G.add_node(
                node_id,
                node_uri=str(node),
                node_label=short_name(node),
                node_types=node_types,
                node_kind="uri",
            )
        elif node_is_literal(node):
            datatype = str(node.datatype) if node.datatype else None
            python_value = literal_to_python(node)
            literal_type_label = "Literal"
            if datatype:
                literal_type_label = f"Literal::{short_name(datatype)}"
            G.add_node(
                node_id,
                node_uri=None,
                node_label=str(node),
                node_types=[literal_type_label],
                node_kind="literal",
                literal_value=python_value,
                literal_datatype=datatype,
            )

    for s, p, o in kg:
        if p not in SNAPSHOT_FORWARD_PREDICATES:
            continue
        if s not in sub_nodes or o not in sub_nodes:
            continue
        if not node_is_uri(s):
            continue
        if not (node_is_uri(o) or node_is_literal(o)):
            continue

        G.add_edge(
            graph_node_id(s),
            graph_node_id(o),
            key=str(p),
            predicate=str(p),
            predicate_label=short_name(p),
        )

    return G


def get_territory_local_index(G: nx.MultiDiGraph, territory: URIRef) -> int:
    territory_uri = graph_node_id(territory)
    node_list = list(G.nodes())
    if territory_uri not in node_list:
        raise ValueError(f"Territory {territory_uri} not found inside its own snapshot graph.")
    return node_list.index(territory_uri)




def build_thematic_snapshot_containers(
    ttl_path: str = DEFAULT_TTL_PATH,
    territory_metadata_ttl_path: str = DEFAULT_TERRITORY_METADATA_TTL_PATH,
    clc_metadata_ttl_path: str = DEFAULT_CLC_METADATA_TTL_PATH,
    verbose: bool = True,
) -> dict:
    """
    Build the fine-grained thematic snapshot representation:
        snapshots[territory_id][trajectory_id][episode_index] = snapshot_record

    Also build:
        flat_snapshots
        aggregated_inputs
        snapshots_sorted
        aggregated_inputs_sorted

    Returns a dictionary containing all these containers, plus the loaded KG and territories.
    """
    global territory_static_metadata, territory_clc_2018_percentage_metadata

    initialize_context(ttl_path=ttl_path, verbose=verbose)
    ensure_context_initialized()
    territory_static_metadata = load_territory_static_metadata(
        ttl_path=territory_metadata_ttl_path,
        verbose=verbose,
    )
    territory_clc_2018_percentage_metadata = load_clc_percentage_metadata(
        ttl_path=clc_metadata_ttl_path,
        target_time=DEFAULT_CLC_TARGET_TIME,
        indicator_names=CLC_PERCENT_INDICATORS,
        verbose=verbose,
    )

    snapshots: Dict[str, Dict[str, Dict[int, dict]]] = defaultdict(lambda: defaultdict(dict))
    flat_snapshots: List[dict] = []
    aggregated_inputs: Dict[str, Dict[int, dict]] = defaultdict(
        lambda: defaultdict(lambda: {"theme_snapshot_refs": []})
    )

    for territory in territories: #global value
        territory_id = str(territory)
        territory_compact_id = short_name(territory)
        territory_static_features = territory_static_metadata.get(territory_compact_id, {})
        territory_clc_2018_percentage_features = territory_clc_2018_percentage_metadata.get(
            territory_compact_id,
            {indicator_name: 0.0 for indicator_name in CLC_PERCENT_INDICATORS},
        )

        sett_nodes = get_sett_nodes_for_territory(territory)

        for sett_node in sett_nodes:
            thematic_trajectories = get_thematic_trajectories(sett_node)

            for tt_node in thematic_trajectories:
                trajectory_id = str(tt_node)
                theme_nodes = get_theme_for_thematic_trajectory(tt_node)
                theme_id = str(theme_nodes[0]) if theme_nodes else None

                episodes = get_episodes_for_thematic_trajectory(tt_node)

                for episode in episodes:
                    episode_index = get_episode_sequence_order(episode)
                    if episode_index is None:
                        episode_index = 999999

                    start_text, end_text = get_episode_time_interval(episode)
                    time_features = build_time_features(start_text, end_text)
                    # space_features = build_space_features(territory)

                    sub_nodes = collect_snapshot_nodes(
                        territory=territory,
                        sett_node=sett_node,
                        thematic_trajectory=tt_node,
                        episode=episode,
                    )

                    G_u_theta_t = build_snapshot_graph(sub_nodes)
                    territory_local_index = get_territory_local_index(G_u_theta_t, territory)

                    snapshot_record = {
                        "graph": G_u_theta_t,
                        "territory_local_index": territory_local_index,
                        "territory_id": territory_id,
                        "territory_compact_id": territory_compact_id,
                        "territory_static_features": territory_static_features,
                        "territory_clc_2018_percentage_features": territory_clc_2018_percentage_features,
                        "trajectory_id": trajectory_id,
                        "episode_id": str(episode),
                        "theme_id": theme_id,
                        "sett_id": str(sett_node),
                        "time_features": time_features,
                        # "space_features": space_features,
                        "episode_start": start_text,
                        "episode_end": end_text,
                    }

                    snapshots[territory_id][trajectory_id][episode_index] = snapshot_record
                    flat_snapshots.append(snapshot_record)
                    aggregated_inputs[territory_id][episode_index]["theme_snapshot_refs"].append(snapshot_record)

    snapshots_sorted: Dict[str, Dict[str, List[dict]]] = {}
    for territory_id, trajectory_dict in snapshots.items():
        snapshots_sorted[territory_id] = {}
        for trajectory_id, episode_dict in trajectory_dict.items():
            ordered_records = [episode_dict[k] for k in sorted(episode_dict.keys())]
            snapshots_sorted[territory_id][trajectory_id] = ordered_records

    aggregated_inputs_sorted: Dict[str, List[dict]] = {}
    for territory_id, episode_dict in aggregated_inputs.items():
        aggregated_inputs_sorted[territory_id] = [episode_dict[k] for k in sorted(episode_dict.keys())]

    return {
        "kg": kg,
        "territories": territories,
        "snapshots": snapshots,
        "flat_snapshots": flat_snapshots,
        "aggregated_inputs": aggregated_inputs,
        "snapshots_sorted": snapshots_sorted,
        "aggregated_inputs_sorted": aggregated_inputs_sorted,
    }

def build_episode_snapshots(snapshot_records: List[dict], territory_id: str,
    episode_index: int) -> dict:
    merged_graph = nx.MultiDiGraph()
    theme_ids = []
    episode_ids = []
    episode_start_time = []
    episode_end_time = []

    for record in snapshot_records:
        G = record['graph']

        merged_graph = nx.compose(merged_graph, G)

        theme_ids.append(record['theme_id'])
        episode_ids.append(record['episode_id'])
        episode_start_time.append(record['episode_start'])
        episode_end_time.append(record['episode_end'])


    # After merging, find the territory node again in the merged graph
    node_list = list(merged_graph.nodes())
    if territory_id not in node_list:
        raise ValueError(f"Territory node {territory_id} not found in merged episode snapshot.")
    territory_local_index = node_list.index(territory_id)

    # we assume to take the boundary time interval such that all episodes are included 

    valid_starts = [int(t) for t in episode_start_time if t is not None]
    valid_ends = [int(t) for t in episode_end_time if t is not None]

    merged_record = {
        "graph": merged_graph,
        "territory_id": territory_id,
        "territory_compact_id": snapshot_records[0].get("territory_compact_id") if snapshot_records else None,
        "territory_static_features": snapshot_records[0].get("territory_static_features", {}) if snapshot_records else {},
        "territory_clc_2018_percentage_features": snapshot_records[0].get("territory_clc_2018_percentage_features", {}) if snapshot_records else {},
        "episode_index": episode_index,
        "territory_local_index": territory_local_index,
        "theme_ids": theme_ids,
        "episode_ids": episode_ids,
        "episode_start": min(valid_starts) if valid_starts else None,
        "episode_end": max(valid_ends) if valid_ends else None,
    }

    return merged_record


def build_episode_snapshot_containers(
    ttl_path: str = DEFAULT_TTL_PATH,
    territory_metadata_ttl_path: str = DEFAULT_TERRITORY_METADATA_TTL_PATH,
    clc_metadata_ttl_path: str = DEFAULT_CLC_METADATA_TTL_PATH,
    verbose: bool = True,
) -> dict:
    """
    Build the merged territory-episode snapshot representation:
        episode_snapshots[territory_id][episode_index] = merged_record

    Returns a dictionary containing:
        episode_snapshots
        episode_snapshots_sorted
        thematic_containers
        kg
        territories
    """
    flat_snapshots: List[dict] = []
    thematic_containers = build_thematic_snapshot_containers(
        ttl_path=ttl_path,
        territory_metadata_ttl_path=territory_metadata_ttl_path,
        clc_metadata_ttl_path=clc_metadata_ttl_path,
        verbose=verbose,
    )
    aggregated_inputs = thematic_containers["aggregated_inputs"]

    episode_snapshots: Dict[str, Dict[int, dict]] = defaultdict(dict)
    for territory_id in aggregated_inputs.keys():
        for episode_index in aggregated_inputs[territory_id].keys():
            snapshot_records = aggregated_inputs[territory_id][episode_index]["theme_snapshot_refs"]

            merged_record = build_episode_snapshots(
                snapshot_records=snapshot_records,
                territory_id=territory_id,
                episode_index=episode_index,
            )

            episode_snapshots[territory_id][episode_index] = merged_record
            flat_snapshots.append(merged_record)

    episode_snapshots_sorted: Dict[str, List[dict]] = {}
    for territory_id, episode_dict in episode_snapshots.items():
        episode_snapshots_sorted[territory_id] = [
            episode_dict[k] for k in sorted(episode_dict.keys())
        ]

    return {
        "kg": kg,
        "territories": territories,
        "episode_snapshots": episode_snapshots,
        "flat_snapshots": flat_snapshots,
        "episode_snapshots_sorted": episode_snapshots_sorted,
        "thematic_containers": thematic_containers,
    }



def print_thematic_snapshot_summary(snapshots_sorted: Dict[str, Dict[str, List[dict]]], aggregated_inputs_sorted: Dict[str, List[dict]], example_territory_id: str) -> None:
    total_trajectory_rows = sum(len(v) for v in snapshots_sorted.values())
    total_snapshot_cells = sum(len(ep_list) for trajs in snapshots_sorted.values() for ep_list in trajs.values())

    print(f"Total territory rows in snapshot container: {len(snapshots_sorted)}")
    print(f"Total thematic trajectory rows in snapshot container: {total_trajectory_rows}")
    print(f"Total snapshot cells created: {total_snapshot_cells}")

    print(f"\nExample territory row: {example_territory_id}")

    #print segment features 
    for trajectory_id, records in snapshots_sorted[example_territory_id].items():
        print(f"\nTrajectory: {trajectory_id}")

        for rec in records:
            episode_uri = URIRef(rec["episode_id"])

            print(f"\n  Episode: {rec['episode_id']}")

            for segment in kg.objects(episode_uri, P_EPISODE_IS_ANNOTATED_FROM):
                print(f"    Segment: {segment}")

                for attr in kg.objects(segment, P_HAS_INTRINSIC_ATTRIBUTE):
                    print(f"      Attribute node: {attr}")

                    attr_types = [short_name(t) for t in kg.objects(attr, RDF.type)]
                    print(f"        Types: {attr_types}")

                    values = [literal_to_python(v) for v in kg.objects(attr, P_HAS_ATTRIBUTE_VALUE)]
                    print(f"        Values: {values}")
            

    for trajectory_id, records in snapshots_sorted[example_territory_id].items():
        print(f"  Thematic trajectory: {trajectory_id}")
        for i, rec in enumerate(records, start=1):
            print(f"    Episode slot {i}")
            print(f"      theme_id              = {rec['theme_id']}")
            print(f"      episode_id            = {rec['episode_id']}")
            print(f"      territory_local_index = {rec['territory_local_index']}")
            print(f"      territory_compact_id  = {rec.get('territory_compact_id')}")
            print(f"      territory_static_feat = {rec.get('territory_static_features', {})}")
            print(f"      territory_clc_2018_pct = {rec.get('territory_clc_2018_percentage_features', {})}")
            print(f"      episode_start         = {rec['episode_start']}")
            print(f"      episode_end           = {rec['episode_end']}")
            print(f"      time_features         = {rec['time_features']}")
            # print(f"      space_features        = {rec['space_features']}")
            print(f"      graph_nodes           = {rec['graph'].number_of_nodes()}")
            print(f"      graph_edges           = {rec['graph'].number_of_edges()}")

    print(f"\nAggregated episode groups for territory {example_territory_id}:")
    for i, group in enumerate(aggregated_inputs_sorted[example_territory_id], start=1):
        print(f"  Episode index group {i}: {len(group['theme_snapshot_refs'])} theme-specific snapshots")



# 12- Plot snapshot


def plot_snapshot(
    snapshot_record,
    figsize=(12, 8),
    with_edge_labels=True,
    node_size=1800,
    font_size=9,
    seed=42
):
    G = snapshot_record["graph"]
    territory_local_index = snapshot_record["territory_local_index"]
    territory_id = snapshot_record["territory_id"]
    episode_id = snapshot_record["episode_id"]

    node_list = list(G.nodes())
    territory_node = node_list[territory_local_index]

    node_labels = {}
    for n, data in G.nodes(data=True):
        label = data.get("node_label", n)
        node_types = data.get("node_types", [])
        if node_types:
            node_labels[n] = f"{label}\n[{', '.join(node_types[:2])}]"
        else:
            node_labels[n] = label

    node_colors = []
    for n in G.nodes():
        if n == territory_node:
            node_colors.append("tomato")
        else:
            node_colors.append("lightblue")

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
        edge_labels = {}
        for u, v, key, data in G.edges(keys=True, data=True):
            edge_labels[(u, v)] = data.get(
                "predicate_label",
                key.split("#")[-1] if "#" in key else key.split("/")[-1]
            )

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



def main(
    ttl_path: str = DEFAULT_TTL_PATH,
    territory_metadata_ttl_path: str = DEFAULT_TERRITORY_METADATA_TTL_PATH,
    clc_metadata_ttl_path: str = DEFAULT_CLC_METADATA_TTL_PATH,
) -> None:
    containers = build_thematic_snapshot_containers(
        ttl_path=ttl_path,
        territory_metadata_ttl_path=territory_metadata_ttl_path,
        clc_metadata_ttl_path=clc_metadata_ttl_path,
        verbose=True,
    )
    snapshots_sorted = containers["snapshots_sorted"]
    aggregated_inputs_sorted = containers["aggregated_inputs_sorted"]

    # example_territory_id = "http://purl.org/traces/dataset/geo/FR74013"
    
    example_territory_id = "http://purl.org/traces/dataset/geo/CH2008"
    print_thematic_snapshot_summary(snapshots_sorted, aggregated_inputs_sorted, example_territory_id)

    example_trajectory_id = next(iter(snapshots_sorted[example_territory_id].keys()))
    example_snapshot = snapshots_sorted[example_territory_id][example_trajectory_id][0]
    plot_snapshot(example_snapshot)



# 14- Optional helpers


def get_batchable_snapshot_list(snapshots_sorted: Dict[str, Dict[str, List[dict]]]) -> List[dict]:
    """
    Flatten the territory x trajectory x episode container into one list.
    """
    batch_list = []
    for territory_id, trajectory_dict in snapshots_sorted.items():
        for trajectory_id, episode_records in trajectory_dict.items():
            for rec in episode_records:
                batch_list.append(rec)
    return batch_list


def get_grouped_theme_snapshots(aggregated_inputs_sorted: Dict[str, List[dict]]) -> Dict[str, List[dict]]:
    """
    Each list entry corresponds to one episode step for a territory and
    contains all theme-specific snapshot records that should later be
    aggregated before TTE.
    """
    return aggregated_inputs_sorted



if __name__ == "__main__":
    main()