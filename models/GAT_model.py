import torch
import torch_scatter
import torch.nn as nn
import torch.nn.functional as F
import torch_geometric
import torch_geometric.nn as pyg_nn
import torch_geometric.utils as pyg_utils

from torch import Tensor
from typing import Union, Tuple, Optional
from torch_geometric.typing import (OptPairTensor, Adj, Size, NoneType,
                                    OptTensor)

from torch.nn import Parameter, Linear
# from torch_sparse import SparseTensor, set_diag
from torch_geometric.nn.conv import MessagePassing
from torch_geometric.utils import remove_self_loops, add_self_loops, softmax, degree
import torch.optim as optim

class GAT(MessagePassing):

    def __init__(self, in_channels, out_channels, heads = 2,
                 negative_slope = 0.2, dropout = 0., **kwargs):
        super(GAT, self).__init__(node_dim=0, **kwargs)

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.heads = heads
        self.negative_slope = negative_slope
        self.dropout = dropout

        self.lin_l = None
        self.lin_r = None
        self.att_l = None
        self.att_r = None

        ############################################################################
        # TODO: Your code here!
        # Define the layers needed for the message functions below.
        # self.lin_l is the linear transformation that you apply to embeddings
        # BEFORE message passing.
        #
        # Pay attention to dimensions of the linear layers, since we're using
        # multi-head attention.
        # Our implementation is ~1 lines, but don't worry if you deviate from this.

        ############################################################################

        self.lin_l = nn.Linear(in_channels, heads * out_channels, bias=False)
        self.lin_r = nn.Linear(in_channels, heads * out_channels, bias=False)

        ############################################################################
        # TODO: Your code here!
        # Define the attention parameters \overrightarrow{a_l/r}^T in the above intro.
        # You have to deal with multi-head scenarios.
        # Use nn.Parameter instead of nn.Linear
        # Our implementation is ~2 lines, but don't worry if you deviate from this.

        ############################################################################

        # nn.Parameter, define it as trainable weight optimized in backPropagation
        self.att_l = nn.Parameter(torch.Tensor(1, heads, out_channels))
        self.att_r = nn.Parameter(torch.Tensor(1, heads, out_channels))

        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.lin_l.weight)
        nn.init.xavier_uniform_(self.lin_r.weight)
        nn.init.xavier_uniform_(self.att_l)
        nn.init.xavier_uniform_(self.att_r)

    def forward(self, x, edge_index, size = None):

        H, C = self.heads, self.out_channels

        ############################################################################
        # TODO: Your code here!
        # Implement message passing, as well as any pre- and post-processing (our update rule).
        # 1. First apply linear transformation to node embeddings, and split that
        #    into multiple heads. We use the same representations for source and
        #    target nodes, but apply different linear weights (W_l and W_r)
        # 2. Calculate alpha vectors for central nodes (alpha_l) and neighbor nodes (alpha_r).
        # 3. Call propagate function to conduct the message passing.
        #    3.1 Remember to pass alpha = (alpha_l, alpha_r) as a parameter.
        #    3.2 See there for more information: https://pytorch-geometric.readthedocs.io/en/latest/notes/create_gnn.html
        # 4. Transform the output back to the shape of [N, H * C].
        # Our implementation is ~5 lines, but don't worry if you deviate from this.


        ############################################################################
        x_l = self.lin_l(x).view(-1, H, C)
        x_r = self.lin_r(x).view(-1, H, C)

        #sum accross attention features so each node get one attention
        alpha_l = (x_l * self.att_l).sum(dim=-1)
        alpha_r = (x_r * self.att_r).sum(dim=-1)

        out = self.propagate(edge_index= edge_index, x=(x_l,x_r), size=size, alpha=(alpha_l, alpha_r))

        out = out.view(-1, H * C)

        return out


    def message(self, x_j, alpha_j, alpha_i, index, ptr, size_i):
      #index tells which node receives each message, target nodes
      #size_i is the number of target nodes



        ############################################################################
        # TODO: Your code here!
        # Implement your message function. Putting the attention in message
        # instead of in update is a little tricky.
        # 1. Calculate the final attention weights using alpha_i and alpha_j,
        #    and apply leaky Relu.
        # 2. Calculate softmax over the neighbor nodes for all the nodes. Use
        #    torch_geometric.utils.softmax instead of the one in Pytorch.
        # 3. Apply dropout to attention weights (alpha).
        # 4. Multiply embeddings and attention weights. As a sanity check, the output
        #    should be of shape [E, H, C].
        # 5. ptr (LongTensor, optional): If given, computes the softmax based on
        #    sorted inputs in CSR representation. You can simply pass it to softmax.
        # 6. size_i: corresponds to the num_nodes variable input to the torch.geometric.softmax method
        # Our implementation is ~4-5 lines, but don't worry if you deviate from this.


        ############################################################################

        alpha_ij = alpha_i + alpha_j
        alpha_ij = F.leaky_relu(alpha_ij, self.negative_slope)

        alpha_ij = torch_geometric.utils.softmax(alpha_ij, index, ptr, size_i)

        alpha_ij = F.dropout(alpha_ij, p=self.dropout, training=self.training)

        out = x_j * alpha_ij.view(-1, self.heads, 1)

        return out


    def aggregate(self, inputs, index, dim_size = None):

        ############################################################################
        # TODO: Your code here!
        # Implement your aggregate function here.
        # See here as how to use torch_scatter.scatter: https://pytorch-scatter.readthedocs.io/en/latest/_modules/torch_scatter/scatter.html
        # Pay attention to "reduce" parameter is different from that in GraphSage.
        # Our implementation is ~1 lines, but don't worry if you deviate from this.

        ############################################################################

        out = torch_scatter.scatter(inputs, index, dim=0, dim_size=dim_size, reduce='sum')

        return out


class GNNStack(torch.nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim, args, emb=True):
        super(GNNStack, self).__init__()
        conv_model = self.build_conv_model(args.model_type)

        self.convs = nn.ModuleList()
        # --- Context embedding dimensions and layers ---
        # Learnable snapshot-level context embeddings.
        # These indices are attached to each PyG Data object in graph_to_pyg.py.
        self.context_dim = getattr(args, "context_dim", 8)
        self.num_territory_contexts = getattr(args, "num_territory_contexts", None)
        self.num_theme_contexts = getattr(args, "num_theme_contexts", None)
        self.num_episode_contexts = getattr(args, "num_episode_contexts", None)

        if self.num_territory_contexts is None or self.num_theme_contexts is None or self.num_episode_contexts is None:
            raise ValueError(
                "args must provide num_territory_contexts, num_theme_contexts, and num_episode_contexts "
                "for learnable context embeddings."
            )

        self.territory_context_emb = nn.Embedding(self.num_territory_contexts, self.context_dim)
        self.theme_context_emb = nn.Embedding(self.num_theme_contexts, self.context_dim)
        self.episode_context_emb = nn.Embedding(self.num_episode_contexts, self.context_dim)

        # #Dubugging, I got differnet vectors which what I want
        # print("territory_context_embedding:\n",self.territory_context_emb.weight)
        # print("theme_context_embedding:\n",self.theme_context_emb.weight)
        # print("episode_context_embedding:\n",self.episode_context_emb.weight)



        augmented_input_dim = input_dim + 3 * self.context_dim
        self.convs.append(conv_model(augmented_input_dim, hidden_dim, heads=args.heads, dropout=args.dropout))
        # self.convs.append(conv_model(input_dim, hidden_dim, heads=args.heads, dropout=args.dropout))

        assert args.num_layers >= 1, "Number of layers is not >= 1"

        for _ in range(args.num_layers - 1):
            self.convs.append(
                conv_model(args.heads * hidden_dim, hidden_dim, heads=args.heads, dropout=args.dropout)
            )

        self.dropout = args.dropout
        self.num_layers = args.num_layers
        self.emb = emb

        # Optional projection after message passing
        self.post_mp = nn.Sequential(
            nn.Linear(args.heads * hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(args.dropout),
            nn.Linear(hidden_dim, output_dim),
        )

    def build_augmented_node_features(self, data):
        """
        Build an augmented node feature matrix by concatenating learnable
        territory/theme/episode context embeddings to every node row.  """
        x = data.x
        num_nodes = x.size(0)
        device = x.device

        territory_idx = torch.tensor([data.territory_context_index], dtype=torch.long, device=device)
        theme_idx = torch.tensor([data.theme_context_index], dtype=torch.long, device=device)
        episode_idx = torch.tensor([data.episode_context_index], dtype=torch.long, device=device)

        territory_vec = self.territory_context_emb(territory_idx)
        theme_vec = self.theme_context_emb(theme_idx)
        episode_vec = self.episode_context_emb(episode_idx)

        
        


        context_vec = torch.cat([territory_vec, theme_vec, episode_vec], dim=-1) # shape [1, 3*context_dim]

        # Create zero context for all nodes
        context_matrix = torch.zeros((num_nodes, context_vec.size(1)), dtype=x.dtype, device=device)

        context_matrix = context_vec.repeat(num_nodes, 1)
        augmented_x = torch.cat([x, context_matrix], dim=-1)


        

        # Put the context only on the territory node row
        # context_matrix[data.territory_local_index] = context_vec.squeeze(0)

        # augmented_x = torch.cat([x, context_matrix], dim=-1)
        
        
        # Debug prints for snapshot-level context embeddings. 
        # each conext vector is different, good

        # print("territory_idx:", territory_idx.item())
        # print("theme_idx:", theme_idx.item())
        # print("episode_idx:", episode_idx.item())
        # print("territory_vec:\n", territory_vec)
        # print("theme_vec:\n", theme_vec)
        # print("episode_vec:\n", episode_vec)
        # print("context_vec:\n", context_vec)
        # print("context_matrix shape:", tuple(context_matrix.shape))
        # print("context_matrix:\n", context_matrix)
        # torch.set_printoptions(threshold=100000, linewidth=200)
        # print("augmented_x:\n", augmented_x)

        return augmented_x

    def build_conv_model(self, model_type):
        if model_type == "GAT":
            return GAT
        raise ValueError(f"Unsupported model_type: {model_type}")

    def forward(self, data):
        x = self.build_augmented_node_features(data)
        # x = data.x
        edge_index = data.edge_index

        for i in range(self.num_layers):
            x = self.convs[i](x, edge_index)
            x = F.relu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)

        x = self.post_mp(x)

        

        # For your current use: return node embeddings
        return x
    


def build_optimizer(args, params):
    weight_decay = args.weight_decay
    filter_fn = filter(lambda p : p.requires_grad, params)
    if args.opt == 'adam':
        optimizer = optim.Adam(filter_fn, lr=args.lr, weight_decay=weight_decay)
    elif args.opt == 'sgd':
        optimizer = optim.SGD(filter_fn, lr=args.lr, momentum=0.95, weight_decay=weight_decay)
    elif args.opt == 'rmsprop':
        optimizer = optim.RMSprop(filter_fn, lr=args.lr, weight_decay=weight_decay)
    elif args.opt == 'adagrad':
        optimizer = optim.Adagrad(filter_fn, lr=args.lr, weight_decay=weight_decay)
    if args.opt_scheduler == 'none':
        return None, optimizer
    elif args.opt_scheduler == 'step':
        scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=args.opt_decay_step, gamma=args.opt_decay_rate)
    elif args.opt_scheduler == 'cos':
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.opt_restart)
    return scheduler, optimizer