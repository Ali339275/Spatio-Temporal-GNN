

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

from torch_geometric.nn import RGCNConv


class RGNNStack(torch.nn.Module):
    """
    R-GCN stack for snapshot graphs.

    This model:
    1. optionally augments each node feature row with learnable snapshot-level
       context embeddings for territory / theme / episode,
    2. applies several RGCNConv layers using typed edges,
    3. returns node embeddings (or projected node embeddings).

    Expected fields on each PyG Data object
    --------------------------------------
    - x: node feature matrix
    - edge_index: edge list
    - edge_attr: 1D tensor of edge-type ids (used as edge_type in R-GCN)
    - territory_context_index
    - theme_context_index
    - episode_context_index

    Expected args fields
    --------------------
    - model_type: should be "RGCN"
    - num_layers
    - dropout
    - num_relations
    - context_dim (optional, default 8)
    - num_territory_contexts
    - num_theme_contexts
    - num_episode_contexts
    - use_context_embeddings (optional, default True)
    """

    def __init__(self, input_dim, hidden_dim, output_dim, args, emb=True):
        super().__init__()

        conv_model = self.build_conv_model(args.model_type)

        self.dropout = args.dropout
        self.num_layers = args.num_layers
        self.emb = emb
        self.num_relations = getattr(args, "num_relations", None)
        self.use_context_embeddings = getattr(args, "use_context_embeddings", True)

        if self.num_relations is None:
            raise ValueError("args must provide num_relations for R-GCN.")

        # Learnable snapshot-level context embeddings.
        self.context_dim = getattr(args, "context_dim", 8)
        # self.num_territory_contexts = getattr(args, "num_territory_contexts", None)
        self.num_theme_contexts = getattr(args, "num_theme_contexts", None)
        self.num_episode_contexts = getattr(args, "num_episode_contexts", None)

        if self.use_context_embeddings:
            if (
                # self.num_territory_contexts is None
                # or self.num_theme_contexts is None
                self.num_theme_contexts is None
                or self.num_episode_contexts is None
            ):
                raise ValueError(
                    "args must provide num_territory_contexts, num_theme_contexts, and "
                    "num_episode_contexts when use_context_embeddings=True."
                )

            # self.territory_context_emb = nn.Embedding(
            #     self.num_territory_contexts, self.context_dim
            # )
            self.theme_context_emb = nn.Embedding(
                self.num_theme_contexts, self.context_dim
            )
            self.episode_context_emb = nn.Embedding(
                self.num_episode_contexts, self.context_dim
            )
            # augmented_input_dim = input_dim + 3 * self.context_dim
            augmented_input_dim = input_dim + 2 * self.context_dim
        else:
            # self.territory_context_emb = None
            self.theme_context_emb = None
            self.episode_context_emb = None
            augmented_input_dim = input_dim

        self.convs = nn.ModuleList()
        self.convs.append(
            conv_model(augmented_input_dim, hidden_dim, num_relations=self.num_relations)
        )

        assert self.num_layers >= 1, "Number of layers is not >= 1"

        for _ in range(self.num_layers - 1):
            self.convs.append(
                conv_model(hidden_dim, hidden_dim, num_relations=self.num_relations)
            )

        self.post_mp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(self.dropout),
            nn.Linear(hidden_dim, output_dim),
        )

    def build_augmented_node_features(self, data):
        """
        Concatenate learnable territory/theme/episode context embeddings to every
        node row in the snapshot.
        """
        x = data.x
        num_nodes = x.size(0)
        device = x.device

        # territory_idx = torch.tensor(
        #     [data.territory_context_index], dtype=torch.long, device=device
        # )
        theme_idx = torch.tensor(
            [data.theme_context_index], dtype=torch.long, device=device
        )
        episode_idx = torch.tensor(
            [data.episode_context_index], dtype=torch.long, device=device
        )

        # territory_vec = self.territory_context_emb(territory_idx)
        theme_vec = self.theme_context_emb(theme_idx)
        episode_vec = self.episode_context_emb(episode_idx)

        # context_vec = torch.cat([territory_vec, theme_vec, episode_vec], dim=-1)
        context_vec = torch.cat([theme_vec, episode_vec], dim=-1)
        context_matrix = context_vec.repeat(num_nodes, 1)
        augmented_x = torch.cat([x, context_matrix], dim=-1)
        return augmented_x

    def build_conv_model(self, model_type):
        if model_type == "RGCN":
            return RGCNConv
        raise ValueError(f"Unsupported model_type: {model_type}")

    def forward(self, data):
        if self.use_context_embeddings:
            x = self.build_augmented_node_features(data)
        else:
            x = data.x

        edge_index = data.edge_index
        # It is especially important for R-GCN, where it is used as the relation type input for message passing
        edge_type = data.edge_attr

        for i in range(self.num_layers):
            x = self.convs[i](x, edge_index, edge_type)
            x = F.relu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)

        x = self.post_mp(x)
        return x

    def loss(self, pred, label):
        return F.nll_loss(pred, label)



def build_optimizer(args, params):
    """
    Reuse the same optimizer helper pattern as the other models.
    """
    weight_decay = args.weight_decay
    filter_fn = filter(lambda p: p.requires_grad, params)

    if args.opt == "adam":
        optimizer = optim.Adam(filter_fn, lr=args.lr, weight_decay=weight_decay)
    elif args.opt == "sgd":
        optimizer = optim.SGD(
            filter_fn, lr=args.lr, momentum=0.95, weight_decay=weight_decay
        )
    elif args.opt == "rmsprop":
        optimizer = optim.RMSprop(filter_fn, lr=args.lr, weight_decay=weight_decay)
    elif args.opt == "adagrad":
        optimizer = optim.Adagrad(filter_fn, lr=args.lr, weight_decay=weight_decay)
    else:
        raise ValueError(f"Unsupported optimizer: {args.opt}")

    if args.opt_scheduler == "none":
        return None, optimizer
    elif args.opt_scheduler == "step":
        scheduler = optim.lr_scheduler.StepLR(
            optimizer,
            step_size=args.opt_decay_step,
            gamma=args.opt_decay_rate,
        )
    elif args.opt_scheduler == "cos":
        scheduler = optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=args.opt_restart,
        )
    else:
        raise ValueError(f"Unsupported scheduler: {args.opt_scheduler}")

    return scheduler, optimizer