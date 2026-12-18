import math
import copy
import torch
import torch.nn as nn
import torch.nn.functional as F
import itertools

class TMPHN(nn.Module):
    """
    The mean aggregator for a hypergraph
    """
    def __init__(self, num_features, num_targets, X, neig_dict, args):
        """
        features: a function mapping LongTensor of node ids to FloatTensor of feature values
        structure: a dictionary store the neighbors for all target nodes, 
                i.e., key is target node, value is hyperedges contain the target node
        M: the maximum cardinality of the hypergraph
        """
        super(TMPHN, self).__init__()
  
        self.num_layers = args.All_num_layers
        self.Mlst = args.Mlst
        assert self.num_layers == len(self.Mlst), "The number of layers should be equal to the length of Mlst"
        self.input_dim = num_features
        self.hidden_dim = args.hid_dim
        self.out_dim = num_targets
        self.device = args.device
        
        # initialize TMPHN layers
        features_func = nn.Embedding(X.shape[0], X.shape[1])
        features_func.weight = nn.Parameter(torch.FloatTensor(X.cpu()), requires_grad=False)
        encoders = []
        for l in range(self.num_layers):
            if l == 0: # for the first layer
                agg = TMessagePassing(features_func, neig_dict, self.Mlst[l], args=args)
                enc = Encoder(features_func, X.shape[1], self.hidden_dim, args, aggregator=agg, base_model=None)
            else: # for the subsequent layers
                agg = TMessagePassing(lambda n: encoders[l-1](n), neig_dict, self.Mlst[l], args=args)
                enc = Encoder(lambda n: encoders[l-1](n), encoders[l-1].output_dim, self.hidden_dim, args, aggregator=agg, base_model=encoders[l-1])   
            encoders.append(enc) # add the created encoder to the list
        self.enc = encoders[-1]
      
        # MLP layers for readout
        self.W = nn.Parameter(torch.FloatTensor(self.enc.output_dim, self.out_dim))
        self.b = nn.Parameter(torch.FloatTensor(self.out_dim))
        self.reset_parameters()
        
    def reset_parameters(self):
        std = 1. / math.sqrt(self.W.size(1))
        self.W.data.uniform_(-std, std)
        self.b.data.uniform_(-std, std)

    def forward(self, data):
        X = self.enc(data.target_idx)
        W, b = self.W.to(self.device), self.b.to(self.device)
        Z = torch.matmul(X, W) + b
        return Z,None

class TMessagePassing(nn.Module):
    """
    The mean aggregator for a hypergraph
    """
    def __init__(self, features, structure, M, args):
        """
        features: a function mapping LongTensor of node ids to FloatTensor of feature values
        structure: a dictionary store the neighbors for all target nodes, 
                i.e., key is target node, value is hyperedges contain the target node
        M: the maximum cardinality of the hypergraph
        """
        super(TMessagePassing, self).__init__()

        self.features = features
        self.structure = structure
        self.M = M
        self.device = args.device
        self.fast_size3 = M == 3 and args.All_num_layers == 1
        if self.fast_size3:
            entries = {size: [[], [], []] for size in (1, 2, 3)}
            degree = torch.tensor([len(structure[node]) for node in range(len(structure))], dtype=torch.float32)
            active = torch.tensor([bool(structure[node]) for node in range(len(structure))])
            for node, edges in structure.items():
                for edge in edges:
                    size = len(edge)
                    if size not in entries:
                        continue
                    others = [member for member in edge if member != node]
                    entries[size][0].append(node)
                    entries[size][1].append(others[0] if others else node)
                    entries[size][2].append(others[1] if len(others) > 1 else node)
            self.register_buffer("fast_degree", degree, persistent=False)
            self.register_buffer("fast_active", active, persistent=False)
            self.fast_entries = {
                size: tuple(torch.tensor(column, dtype=torch.long) for column in columns)
                for size, columns in entries.items()
            }
            self.fast_indices_device = None
            self.fast_device_entries = None
    
    def forward(self, target_nodes):
        """
        target_nodes: the node indices we aim to aggregate for
        """
        if self.fast_size3:
            values = self._forward_size3()
            return values[torch.as_tensor(target_nodes, dtype=torch.long, device=values.device)]
        neigh_feats = torch.stack([self.aggregate_for_one_node(target_node) for target_node in target_nodes], dim=0)
        return neigh_feats

    def _forward_size3(self):
        """Evaluate the original order-three terms in bounded tensor chunks."""
        index_device = self.features.weight.device if isinstance(self.features, nn.Embedding) else "cpu"
        all_nodes = torch.arange(len(self.structure), dtype=torch.long, device=index_device)
        features = self.features(all_nodes).to(self.device)
        device = features.device
        if self.fast_indices_device != device:
            self.fast_device_entries = {
                size: tuple(column.to(device) for column in columns)
                for size, columns in self.fast_entries.items()
            }
            self.fast_indices_device = device
        degree = self.fast_degree.to(device).clamp_min(1)
        output = torch.zeros_like(features)
        for size, (targets, first, second) in self.fast_device_entries.items():
            for start in range(0, targets.numel(), 8192):
                stop = start + 8192
                u, v, w = targets[start:stop], first[start:stop], second[start:stop]
                if size == 1:
                    term = features[u].square() / degree[u, None]
                elif size == 2:
                    term = (2 * features[u] * features[v] + features[v].square()) / (3 * degree[u, None])
                else:
                    term = (features[v] * features[w]) / degree[u, None]
                output.index_add_(0, u, term)
        active = self.fast_active.to(device)
        return torch.where(active[:, None], output, features)
    
    def aggregate_for_one_node(self, target_node):
        
        edges_contain_node = self.structure[int(target_node)]
        
        # load to GPU
        index_device = self.features.weight.device if isinstance(self.features, nn.Embedding) else 'cpu'
        self_feat = self.features(torch.tensor([target_node], dtype=torch.long, device=index_device)).squeeze().to(self.device)

        if not edges_contain_node:
            #empty neighbors, no aggregation
            return self_feat
        else:
            edge_embedding = torch.zeros_like(self_feat).to(self.device)
            for edge in edges_contain_node:
                if len(edge) == self.M:
                    edge_embedding += self.aggregate_with_M(edge, target_node)
                elif len(edge) < self.M:
                    edge_embedding += self.aggregate_with_c(edge, target_node)
               
            return edge_embedding

    def aggregate_with_M(self, edge, target_node):
        """
        Same as aggregate_with_c, except this is for edges with cardinality = M
        """
        c = len(edge)
        assert c == self.M, 'the list contain less than M nodes'

        num_perms = math.factorial(len(edge)-1)
        tmp_edge = edge.copy()
        tmp_edge.remove(target_node)

        index_device = self.features.weight.device if isinstance(self.features, nn.Embedding) else 'cpu'
        feat = self.features(torch.tensor(tmp_edge, dtype=torch.long, device=index_device)).to(self.device)
            
        to_feats = self.adj_coef(c, target_node) * num_perms * torch.prod((feat), dim=0)
    
        return to_feats

    def aggregate_with_c(self, edge, target_node):
        """
        aggregate high order signals to generate neighboring embedding for the target node
        edge: an edge list that the target_node lies in
        target_node: target node index
        features: feature matrix in N x d
        M: maximum cardinality of edges.
        output: edge embeddings for the target node in 1 x d.
        """
        c = len(edge)
        assert c < self.M, 'the list contain exactly or more than M nodes'
        all_comb = [list(t) for t in itertools.combinations_with_replacement(edge, self.M)] #all possible combs to fill in length-M list
        val_comb = list(filter(lambda comb: set(comb) == set(edge), all_comb)) #each node must appear at least once
        
        tmp_comb = copy.deepcopy(val_comb)
        for comb in tmp_comb:
            comb.remove(target_node)
        
        num_perms = torch.Tensor([len(list(set(itertools.permutations(comb)))) for comb in tmp_comb])

        #cross multiply features

        index_device = self.features.weight.device if isinstance(self.features, nn.Embedding) else 'cpu'
        high_order_signal = torch.stack([
            torch.prod(self.features(torch.tensor(comb, dtype=torch.long, device=index_device)), dim=0)
            for comb in tmp_comb
        ])
        num_perms = num_perms.to(self.device)
        high_order_signal = high_order_signal.to(self.device)
        agg = torch.matmul(num_perms, high_order_signal)

        agg_with_adj = self.adj_coef(c, target_node) * agg

        return agg_with_adj
    
    def adj_coef(self, c, node):
        """
        compute the adjacency coefficient for hyperedges.
        c: cardinality of hyperedge.
        M: maximum cardinality of hyperedge.
        alpha: the sum of multinomial coefficients over positive integer.
        """
        alpha = 0
        for i in range(c):
            alpha += ((-1) ** i) * math.comb(c, i) * ((c - i) ** self.M)
        a = c / alpha
        degree = len(self.structure[int(node)])
        return a/degree
    
class Encoder(nn.Module):
    """
    Encodes nodes features (mapping features to different dimension)
    """
    def __init__(self, features, input_dim, output_dim, args, aggregator, base_model=None):
        """
        features: a function maps node indices to corresponding features
        feature_dim: input feature dimension
        embed_dim: the output feature dimension
        """
        super(Encoder, self).__init__()
        self.features = features
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.combine = args.combine
        self.aggregator = aggregator
        self.device = args.device

        if base_model != None:
            self.base_model = base_model

        self.W = nn.Parameter(
                torch.FloatTensor(self.input_dim if self.combine == 'sum' else 2 * self.input_dim, self.output_dim))
        self.b = nn.Parameter(torch.FloatTensor(self.output_dim))
        self.reset_parameters()

    def reset_parameters(self):
        std = 1. / math.sqrt(self.W.size(1))
        self.W.data.uniform_(-std, std)
        self.b.data.uniform_(-std, std)
    
    def forward(self, nodes):

        neigh_feats = self.aggregator.forward(nodes) # A*X
        index_device = self.features.weight.device if isinstance(self.features, nn.Embedding) else "cpu"
        self_feats = self.features(torch.as_tensor(nodes, dtype=torch.long, device=index_device)).to(self.device) # X
        if self.combine == 'concat':
            combined = torch.cat([self_feats, neigh_feats], dim=1) #concatenate self features
        else:
            combined = self_feats + neigh_feats # sum self features
        
        W, b = self.W.to(self.device), self.b.to(self.device)
        
        AXW = torch.mm(combined, W)
        
        y = AXW + b

        output = F.relu(y)
        return output #output is in dimension (num_of_nodes, embed_dim)

    def __repr__(self):
        return self.__class__.__name__ + ' (' \
               + str(self.input_dim) + ' -> ' \
               + str(self.output_dim) + ')'

