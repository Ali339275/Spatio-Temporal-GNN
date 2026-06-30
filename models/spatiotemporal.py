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
      2. Group snapshot territory embeddings by territory and order them by episode index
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
                "episode_index": snapshot.episode_index,
                "start_time": int(snapshot.start_time),
                "end_time": int(snapshot.end_time),
                "embedding": territory_embedding,
            }

            records.append(record)

        return records

    def _aggregate_by_territory(self, records: List[Dict[str, Any]]) -> Dict[str, List[Dict[str, Any]]]:
        """
        Group snapshot embeddings by territory and sort each territory sequence
        by episode_index so the temporal pipeline receives an ordered sequence.

        Note:
        - If the input snapshots are already merged at the episode level, this is enough.
        - If there are still multiple records for the same (territory, episode), they should
          be averaged before this stage.
        """
        grouped: Dict[str, List[Dict[str, Any]]] = defaultdict(list)

        for record in records:
            grouped[record["territory_id"]].append(record)

        for territory_id in grouped:
            grouped[territory_id] = sorted(
                grouped[territory_id],
                key=lambda item: item["episode_index"],
            )

        return grouped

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

    def forward(self, snapshots: List[Any]) -> Dict[str, Any]:
        if len(snapshots) == 0:
            raise ValueError("snapshots must be a non-empty list of PyG Data objects")

        #using RGCN to calculate territory embedding from each snapshot
        records = self._extract_snapshot_territory_embeddings(snapshots)

        # Group snapshot embeddings by territory and preserve episode order for the temporal pipeline
        territory_episode_sequences = self._aggregate_by_territory(records)

        territory_ids = []
        transformer_outputs: Dict[str, torch.Tensor] = {}
        last_embeddings : Dict[str, torch.Tensor] = {}
        time_outputs: Dict[str, Dict[str, torch.Tensor]] = {}

        for territory_id, episode_sequence in territory_episode_sequences.items():
            # Ordered episode sequence for this territory: [T, D]
            episode_embeddings = torch.stack([item["embedding"] for item in episode_sequence], dim=0)
            # last_embeddings[territory_id] = episode_embeddings.mean(dim=0)
            delta_t = self._build_delta_t(
                episode_sequence,
                device=episode_embeddings.device,
                dtype=episode_embeddings.dtype,
            )
            episode_indices = torch.tensor(
                [item["episode_index"] for item in episode_sequence],
                device=episode_embeddings.device,
                dtype=torch.long,
            )

            # 3) time-aware episode embeddings
            v_t, f_t = self.time_encoder(episode_embeddings, delta_t)

            # 4) transformer with positional encoding from the ordered episode_index values
            O = self.transformer(v_t, episode_indices)

            transformer_outputs[territory_id] = O
            time_outputs[territory_id] = {
                "v_t": v_t,
                "f_t": f_t,
                "delta_t": delta_t,
                "episode_indices": episode_indices,
            }

            last_embeddings[territory_id] = O[-1]
            # last_embeddings[territory_id] =O.mean(dim=0)
   

            territory_ids.append(territory_id)



        embeddings_tensor = torch.stack([last_embeddings[tid] for tid in territory_ids], dim=0)

        return {
            "territory_ids": territory_ids,
            "embeddings": embeddings_tensor,
            "embeddings_by_territory": last_embeddings,
            "territory_episode_sequences": territory_episode_sequences,
        }

    def loss(self, model_output: Dict[str, Any]) -> torch.Tensor:
        raise NotImplementedError(
            "SpatioTemporalModel is currently used as an encoder. "
            "Compute the alignment/classification loss outside the model."
        )
