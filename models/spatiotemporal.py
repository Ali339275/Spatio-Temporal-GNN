from collections import defaultdict
from datetime import datetime
from typing import Dict, List, Tuple, Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.RGCN_model import RGNNStack
from models.time_model import TimeEncoder
from models.transformer import TerritoryEpisodeTransformer



class SpatioTemporalModel(nn.Module):
    """
    End-to-end model:
      1. Spatial encoder (R-GCN) on each thematic snapshot graph
      2. Average thematic territory embeddings into one embedding per (territory, episode)
      3. Learnable temporal encoding using delta_t
      4. Positional encoding + transformer over ordered episode embeddings for each territory
      5. Classifier on the last transformer output

    Expected input to forward
    -------------------------
    snapshots: list of PyG Data objects
        Each snapshot must contain at least:
        - territory_id
        - episode_id
        - territory_local_index
        - start_time
        - end_time
        - y (territory class label, shared across the territory)

    Notes
    -----
    - This model assumes snapshots belonging to the same territory share the same target class.
    - The transformer works independently for each territory sequence.
    - The classifier uses hidden_dim directly, because the transformer output width is hidden_dim.
      This is better here than using args.heads * hidden_dim, since the transformer output is not
      multi-head concatenated in the same way as GAT.
    """

    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int, args):
        super().__init__()

        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        self.dropout = args.dropout

        # 1) Spatial encoder
        self.spatial_encoder = RGNNStack(input_dim, hidden_dim, hidden_dim, args, emb=True)

        # 2) Learnable time integration
        self.time_encoder = TimeEncoder(
            embedding_dim=hidden_dim,
            a=getattr(args, "time_hidden_dim", 16),
            time_scale=getattr(args, "time_scale", 180.0),
        )

        # 3) Transformer over ordered episode embeddings
        self.transformer = TerritoryEpisodeTransformer(
            embedding_dim=hidden_dim,
            num_heads=getattr(args, "transformer_heads", 2),
            num_layers=getattr(args, "transformer_layers", 2),
            dropout=args.dropout,
            ff_hidden_dim=getattr(args, "transformer_ff_hidden_dim", hidden_dim * 2),
        )

        # 4) Classifier head
        # Better than args.heads * hidden_dim here, because transformer outputs hidden_dim.
        self.post_mp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.Dropout(args.dropout),
            nn.Linear(hidden_dim, output_dim),
        )

    def _extract_snapshot_territory_embeddings(self, snapshots: List[Any]) -> List[Dict[str, Any]]:
        """
        Run the spatial encoder on each snapshot and extract the territory node embedding.
        """
        records: List[Dict[str, Any]] = []

        for snapshot in snapshots:
            node_embeddings = self.spatial_encoder(snapshot)
            territory_embedding = node_embeddings[snapshot.territory_local_index]

            record = {
                "territory_id": snapshot.territory_id,
                "episode_id": snapshot.episode_id,
                "start_time": int(snapshot.start_time),
                "end_time": int(snapshot.end_time),
                "embedding": territory_embedding,
                "label": int(snapshot.y.item()) if hasattr(snapshot, "y") else None,
            }

            # Optional episode index if present; otherwise it will be inferred from order later.
            if hasattr(snapshot, "episode_context_index"):
                record["episode_index"] = int(snapshot.episode_context_index)
            elif hasattr(snapshot, "episode_index"):
                record["episode_index"] = int(snapshot.episode_index)

            records.append(record)

        return records

    def _aggregate_by_territory_episode(self, records: List[Dict[str, Any]]) -> Dict[str, List[Dict[str, Any]]]:
        """
        Average all thematic embeddings belonging to the same (territory, episode).
        """
        grouped: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)
        territory_labels: Dict[str, int] = {}

        for record in records:
            full_episode_id = str(record["episode_id"])
            short_episode_id = full_episode_id.split("-")[-1]

            key = (record["territory_id"], short_episode_id)
            grouped[key].append(record)

            
            if record["label"] is not None:
                territory_labels[record["territory_id"]] = record["label"]

        territory_episode_sequences: Dict[str, List[Dict[str, Any]]] = defaultdict(list)

        for (territory_id, episode_id), items in grouped.items():
            stacked = torch.stack([item["embedding"] for item in items], dim=0)
            avg_embedding = stacked.mean(dim=0)
            min_start_time = min(item["start_time"] for item in items)
            max_end_time = max(item["end_time"] for item in items)

            episode_index = None
            for item in items:
                if "episode_index" in item:
                    episode_index = item["episode_index"]
                    break

            territory_episode_sequences[territory_id].append(
                {
                    "episode_id": episode_id,
                    "episode_index": episode_index,
                    "start_time": min_start_time,
                    "end_time": max_end_time,
                    "embedding": avg_embedding,
                    "label": territory_labels.get(territory_id),
                }
            )

        # Sort episodes for each territory by start time; if episode_index is missing, assign by order.
        for territory_id in territory_episode_sequences:
            territory_episode_sequences[territory_id].sort(key=lambda x: x["start_time"])
            for i, item in enumerate(territory_episode_sequences[territory_id], start=1):
                if item["episode_index"] is None:
                    item["episode_index"] = i

        return territory_episode_sequences

    def _yyyymmdd_to_ordinal(self, value: int) -> int:
        """
        Convert an integer date in YYYYMMDD form into a Python ordinal day count.
        This makes date subtraction meaningful in days.
        """
        dt = datetime.strptime(str(int(value)), "%Y%m%d")
        return dt.toordinal()

    def _build_delta_t(self, episode_sequence: List[Dict[str, Any]], device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        """
        Build Δ_t as the true duration of each episode in days:
            Δ_t = end_time - start_time

        Dates are expected in YYYYMMDD form and are converted to real calendar dates
        before subtraction.
        """
        if len(episode_sequence) == 0:
            raise ValueError("episode_sequence cannot be empty")

        delta_t = []
        for item in episode_sequence:
            start_ordinal = self._yyyymmdd_to_ordinal(item["start_time"])
            end_ordinal = self._yyyymmdd_to_ordinal(item["end_time"])
            delta_t.append(float(end_ordinal - start_ordinal))

        return torch.tensor(delta_t, device=device, dtype=dtype)

    def _build_episode_indices(self, episode_sequence: List[Dict[str, Any]], device: torch.device) -> torch.Tensor:
        """
        Build the transformer positional indices from the episode index/order.
        """
        indices = [int(item["episode_index"]) for item in episode_sequence]
        return torch.tensor(indices, device=device, dtype=torch.long)

    def forward(self, snapshots: List[Any]) -> Dict[str, Any]:
        if len(snapshots) == 0:
            raise ValueError("snapshots must be a non-empty list of PyG Data objects")

        #using RGCN to calculate territory embedding from each snapshot
        records = self._extract_snapshot_territory_embeddings(snapshots)

        #we calculate the mean embedding for each territory and episode
        territory_episode_sequences = self._aggregate_by_territory_episode(records)

        logits_list = []
        labels_list = []
        territory_ids = []
        transformer_outputs: Dict[str, torch.Tensor] = {}
        time_outputs: Dict[str, Dict[str, torch.Tensor]] = {}

        for territory_id, episode_sequence in territory_episode_sequences.items():
            # [T, D]
            episode_embeddings = torch.stack([item["embedding"] for item in episode_sequence], dim=0)

            delta_t = self._build_delta_t(
                episode_sequence,
                device=episode_embeddings.device,
                dtype=episode_embeddings.dtype,
            )
            episode_indices = self._build_episode_indices(
                episode_sequence,
                device=episode_embeddings.device,
            )

            # 3) time-aware episode embeddings
            v_t, f_t = self.time_encoder(episode_embeddings, delta_t)

            # 4) transformer with positional encoding based on episode index
            O = self.transformer(v_t, episode_indices)

            transformer_outputs[territory_id] = O
            time_outputs[territory_id] = {
                "v_t": v_t,
                "f_t": f_t,
                "delta_t": delta_t,
                "episode_indices": episode_indices,
            }

            # 5) last contextualized episode embedding for classification
            last_embedding = O[-1]
            logits = self.post_mp(last_embedding)
            logits_list.append(logits)

            territory_ids.append(territory_id)

            label = episode_sequence[0]["label"]
            if label is None:
                raise ValueError("Each territory sequence must carry a class label in snapshot.y")
            labels_list.append(label)


        logits_tensor = torch.stack(logits_list, dim=0)
        labels_tensor = torch.tensor(labels_list, device=logits_tensor.device, dtype=torch.long)

        return {
            "logits": logits_tensor,
            "labels": labels_tensor,
            "territory_ids": territory_ids,
            "transformer_outputs": transformer_outputs,
            "time_outputs": time_outputs,
            "territory_episode_sequences": territory_episode_sequences,
        }

    def loss(self, model_output: Dict[str, Any]) -> torch.Tensor:
        logits = model_output["logits"]
        labels = model_output["labels"]
        return F.cross_entropy(logits, labels)
