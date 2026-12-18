import torch.nn as nn, torch.nn.functional as F
from torch_geometric.nn import GCNConv
import torch_scatter
import torch
from torch_sparse import SparseTensor, matmul
from torch_geometric.nn.conv.gcn_conv import gcn_norm
from torch.utils.checkpoint import checkpoint

class LEGCN(nn.Module):

    def __init__(self, num_features, num_targets, args):
        """
        d: initial node-feature dimension
        h: number of hidden units
        c: number of classes
        """
        super(LEGCN, self).__init__()
        self.hidden_dim = args.MLP_hidden
        self.num_layers = args.All_num_layers
        self.dropout=args.dropout
        self.sparse_incidence_threshold = 1_000_000
        self.convs = nn.ModuleList([])
        if self.num_layers == 1:
            self.convs.append(GCNConv(in_channels=num_features, out_channels=num_targets))
        else:
            self.convs.append(GCNConv(in_channels=num_features, out_channels=self.hidden_dim))
            for l in range(self.num_layers - 2):
                self.convs.append(GCNConv(in_channels=self.hidden_dim, out_channels=self.hidden_dim))
            self.convs.append(GCNConv(in_channels=self.hidden_dim, out_channels=num_targets))

    def reset_parameters(self):
        for layer in self.convs:
            layer.reset_parameters()

    def forward(self, data):
        """
        an l-layer GCN
        """
        le_adj = data.le_adj
        edge_index = data.hyperedge_index
        if edge_index.shape[1] > self.sparse_incidence_threshold:
            if not hasattr(data, '_legcn_normalized'):
                indices, values = gcn_norm(
                    le_adj, num_nodes=edge_index.shape[1], dtype=data.x.dtype,
                )
                data._legcn_normalized = SparseTensor(
                    row=indices[1], col=indices[0], value=values,
                    sparse_sizes=(edge_index.shape[1], edge_index.shape[1]),
                )
            adjacency = data._legcn_normalized

            def sparse_forward(features):
                # Apply the first linear map before duplicating node features.
                x = self.convs[0].lin(features)[edge_index[0]]
                for index, conv in enumerate(self.convs):
                    if index:
                        x = conv.lin(x)
                    x = matmul(adjacency, x)
                    if conv.bias is not None:
                        x = x + conv.bias
                    if index < len(self.convs) - 1:
                        x = F.relu(x, inplace=True)
                        x = F.dropout(x, p=self.dropout, training=self.training)
                return torch_scatter.scatter(x, edge_index[0], dim=0, reduce='mean')

            if torch.is_grad_enabled():
                return checkpoint(sparse_forward, data.x, use_reentrant=False), None
            return sparse_forward(data.x), None
        x = data.x[edge_index[0]]
        for conv in self.convs[:-1]:
            x = F.relu(conv(x, le_adj))
            x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.convs[-1](x, le_adj)
        x = torch_scatter.scatter(x, edge_index[0], dim=0, reduce='mean')
        return x,None 
