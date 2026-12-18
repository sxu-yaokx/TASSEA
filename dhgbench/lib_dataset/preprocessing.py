import copy
import torch
import numpy as np
from torch_scatter import scatter_add
from torch_geometric.nn.conv.gcn_conv import gcn_norm

'''-----------------Hypernode/edge-level Task Datasets Preprocessing'''

def data_processing(args,db):
    
    data=copy.deepcopy(db.data)
    
    if args.method in ['AllSetformer', 'AllDeepSets']:
        data = ExtractV2E(data)
        if args.add_self_loop:
            data = Add_Self_Loops(data)
        if args.exclude_self:
            data = expand_edge_index(data)
        data = norm_contruction(data, option=args.normtype)
        db.norm=data.norm.to(args.device)
    else:
        data = ExtractV2E(data)
        if args.add_self_loop:
            data = Add_Self_Loops(data)
        data.edge_index[1] -= data.edge_index[1].min()
    
    if db.sens is not None:
        db.sens=db.sens.to(args.device)
    
    db.x=data.x.to(args.device)
    db.hyperedge_index=data.edge_index.to(args.device)
    db.y=data.y.to(args.device)
    db.data=data
    
    return db

def expand_edge_index(data, edge_th=0):

    edge_index = data.edge_index
    num_nodes = data.n_x[0].item()
    if hasattr(data, 'totedges'):
        num_edges = data.totedges
    else:
        num_edges = data.num_hyperedges[0]

    expanded_n2he_index = []

    cur_he_id = num_nodes

    new_edge_id_2_original_edge_id = {}

    for he_idx in range(num_nodes, num_edges + num_nodes):
        # find all nodes within the same hyperedge.
        selected_he = edge_index[:, edge_index[1] == he_idx]
        size_of_he = selected_he.shape[1]

#         Trim a hyperedge if its size>edge_th
        if edge_th > 0:
            if size_of_he > edge_th:
                continue

        if size_of_he == 1:

            new_n2he = selected_he.clone()
            new_n2he[1] = cur_he_id
            expanded_n2he_index.append(new_n2he)

            cur_he_id += 1
            continue

        new_n2he = selected_he.repeat_interleave(size_of_he, dim=1)

        # new_edge_ids start from the he_id from previous iteration (cur_he_id).
        new_edge_ids = torch.LongTensor(
            np.arange(cur_he_id, cur_he_id + size_of_he)).repeat(size_of_he)
        new_n2he[1] = new_edge_ids

        # build a mapping between node and it's corresponding edge.
        # e.g. {n_1: e_7_1, n_2: e_7_2}
        tmp_node_id_2_he_id_dict = {}
        for idx in range(size_of_he):
            new_edge_id_2_original_edge_id[cur_he_id] = he_idx
            cur_node_id = selected_he[0][idx].item()
            tmp_node_id_2_he_id_dict[cur_node_id] = cur_he_id
            cur_he_id += 1

        # create n2he by deleting the self-product edge.
        new_he_select_mask = torch.BoolTensor([True] * new_n2he.shape[1])
        for col_idx in range(new_n2he.shape[1]):
            tmp_node_id, tmp_edge_id = new_n2he[0, col_idx].item(
            ), new_n2he[1, col_idx].item()
            if tmp_node_id_2_he_id_dict[tmp_node_id] == tmp_edge_id:
                new_he_select_mask[col_idx] = False
        new_n2he = new_n2he[:, new_he_select_mask]
        expanded_n2he_index.append(new_n2he)

    new_edge_index = torch.cat(expanded_n2he_index, dim=1)

    new_order = new_edge_index[0].argsort()
    data.edge_index = new_edge_index[:, new_order]

    return data

def _as_int(value):
    if torch.is_tensor(value):
        return int(value.reshape(-1)[0].item())
    return int(value)


def _singleton_node_set(edge_index):
    """Return nodes incident to size-one hyperedges in one vectorized pass."""
    if edge_index.numel() == 0:
        return set()
    edge_ids = edge_index[1].long()
    shifted_edge_ids = edge_ids - edge_ids.min()
    edge_sizes = torch.bincount(shifted_edge_ids)
    singleton_mask = edge_sizes[shifted_edge_ids] == 1
    return set(edge_index[0, singleton_mask].tolist())


def ExtractV2E(data):
    # Prefer the explicit node-to-hyperedge range. The previous legacy path
    # sorted only the first row and could split equal-key ties differently.
    edge_index = data.edge_index.type(torch.LongTensor)
    num_nodes = _as_int(data.n_x)
    num_hyperedges = _as_int(data.num_hyperedges)
    first_edge_id = num_nodes
    last_edge_id = num_nodes + num_hyperedges - 1
    mask = (
        (edge_index[0] >= 0)
        & (edge_index[0] < num_nodes)
        & (edge_index[1] >= first_edge_id)
        & (edge_index[1] <= last_edge_id)
    )
    if int(mask.sum().item()) > 0:
        v2e = edge_index[:, mask]
        # The cached incidence already has a fixed column order; preserve it.
        data.edge_index = v2e.type(torch.LongTensor)
        return data
    # First try the original DHG-Bench path. This preserves the exact Cora
    # preprocessing behavior, and only falls back for datasets whose cached
    # edge_index cannot be safely separated by sorting and slicing.
    edge_index = data.edge_index
    try:
        _, sorted_idx = torch.sort(edge_index[0])
        legacy_edge_index = edge_index[:, sorted_idx].type(torch.LongTensor)
        if bool(((data.n_x + data.num_hyperedges - 1) == data.edge_index[0].max().item()).all()):
            cands = torch.where(legacy_edge_index[0] == data.n_x)[0]
            if cands.numel() > 0:
                cidx = cands.min()
                legacy_v2e = legacy_edge_index[:, :cidx].type(torch.LongTensor)
                num_nodes = _as_int(data.n_x)
                keeps_all_symmetric_incidence = legacy_v2e.shape[1] * 2 == edge_index.shape[1]
                if (
                    legacy_v2e.numel() > 0
                    and keeps_all_symmetric_incidence
                    and int((legacy_v2e[0] >= num_nodes).sum().item()) == 0
                ):
                    data.edge_index = legacy_v2e
                    return data
    except Exception:
        pass

    edge_index = data.edge_index.type(torch.LongTensor)
    num_nodes = _as_int(data.n_x)
    num_hyperedges = _as_int(data.num_hyperedges)
    first_edge_id = num_nodes
    last_edge_id = num_nodes + num_hyperedges - 1

    mask = (
        (edge_index[0] >= 0)
        & (edge_index[0] < num_nodes)
        & (edge_index[1] >= first_edge_id)
        & (edge_index[1] <= last_edge_id)
    )
    if int(mask.sum().item()) == 0:
        raise ValueError('No valid node-to-hyperedge incidence columns found in edge_index.')

    edge_index = edge_index[:, mask]
    _, sorted_idx = torch.sort(edge_index[0].contiguous())
    data.edge_index = edge_index[:, sorted_idx].type(torch.LongTensor)
    return data


def Add_Self_Loops(data):
    # Try the original DHG-Bench implementation first. If a dataset contains
    # malformed singleton hyperedges, fall back to a guarded implementation.
    try:
        edge_index = data.edge_index
        num_nodes = data.n_x
        num_hyperedges = data.num_hyperedges
        if not bool(((data.n_x + data.num_hyperedges - 1) == data.edge_index[1].max().item()).all()):
            raise ValueError('num_hyperedges does not match')

        skip_node_set = _singleton_node_set(edge_index)
        n_int = _as_int(num_nodes)
        if any(node < 0 or node >= n_int for node in skip_node_set):
            raise ValueError('invalid singleton node id')

        new_edge_idx = edge_index[1].max() + 1
        new_edges = torch.zeros((2, num_nodes - len(skip_node_set)), dtype=edge_index.dtype)
        tmp_count = 0
        for i in range(num_nodes):
            if i not in skip_node_set:
                new_edges[0][tmp_count] = i
                new_edges[1][tmp_count] = new_edge_idx
                new_edge_idx += 1
                tmp_count += 1

        data.totedges = num_hyperedges + num_nodes - len(skip_node_set)
        edge_index = torch.cat((edge_index, new_edges), dim=1)
        _, sorted_idx = torch.sort(edge_index[0])
        data.edge_index = edge_index[:, sorted_idx].type(torch.LongTensor)
        return data
    except Exception:
        pass

    edge_index = data.edge_index.type(torch.LongTensor)
    num_nodes = _as_int(data.n_x)
    num_hyperedges = _as_int(data.num_hyperedges)

    if edge_index.numel() == 0:
        raise ValueError('Cannot add self-loops to an empty edge_index.')

    valid_node_mask = (edge_index[0] >= 0) & (edge_index[0] < num_nodes)
    if int(valid_node_mask.sum().item()) != edge_index.shape[1]:
        edge_index = edge_index[:, valid_node_mask]

    skip_nodes = {
        node for node in _singleton_node_set(edge_index) if 0 <= node < num_nodes
    }

    nodes_to_add = [i for i in range(num_nodes) if i not in skip_nodes]
    if nodes_to_add:
        start_edge = int(edge_index[1].max().item()) + 1
        new_edges = torch.empty((2, len(nodes_to_add)), dtype=edge_index.dtype)
        new_edges[0] = torch.tensor(nodes_to_add, dtype=edge_index.dtype)
        new_edges[1] = torch.arange(start_edge, start_edge + len(nodes_to_add), dtype=edge_index.dtype)
        edge_index = torch.cat((edge_index, new_edges), dim=1)

    data.totedges = num_hyperedges + len(nodes_to_add)
    _, sorted_idx = torch.sort(edge_index[0].contiguous())
    data.edge_index = edge_index[:, sorted_idx].type(torch.LongTensor)
    return data
def norm_contruction(data, option='all_one', TYPE='V2E'):
    if TYPE == 'V2E':
        if option == 'all_one':
            data.norm = torch.ones_like(data.edge_index[0])

        elif option == 'deg_half_sym':
            edge_weight = torch.ones_like(data.edge_index[0])
            cidx = data.edge_index[1].min()
            Vdeg = scatter_add(edge_weight, data.edge_index[0], dim=0)
            HEdeg = scatter_add(edge_weight, data.edge_index[1]-cidx, dim=0)
            V_norm = Vdeg**(-1/2)
            E_norm = HEdeg**(-1/2)
            data.norm = V_norm[data.edge_index[0]] * \
                E_norm[data.edge_index[1]-cidx]

    elif TYPE == 'V2V':
        data.edge_index, data.norm = gcn_norm(
            data.edge_index, data.norm, add_self_loops=True)
    return data

def rand_train_test_idx(label, train_prop=.5, valid_prop=.25, ignore_negative=True, balance=False):
    """ Adapted from https://github.com/CUAI/Non-Homophily-Benchmarks"""
    """ randomly splits label into train/valid/test splits """
    if not balance:
        if ignore_negative:
            labeled_nodes = torch.where(label != -1)[0]
        else:
            labeled_nodes = label

        n = labeled_nodes.shape[0]
        train_num = int(n * train_prop)
        valid_num = int(n * valid_prop)

        perm = torch.as_tensor(np.random.permutation(n))

        train_indices = perm[:train_num]
        val_indices = perm[train_num:train_num + valid_num]
        test_indices = perm[train_num + valid_num:]

        if not ignore_negative:
            return train_indices, val_indices, test_indices

        train_idx = labeled_nodes[train_indices]
        valid_idx = labeled_nodes[val_indices]
        test_idx = labeled_nodes[test_indices]

        split_idx = {'train': train_idx,
                     'valid': valid_idx,
                     'test': test_idx}
    else:
        #         ipdb.set_trace()
        indices = []
        for i in range(label.max()+1):
            index = torch.where((label == i))[0].view(-1)
            index = index[torch.randperm(index.size(0))]
            indices.append(index)

        percls_trn = int(train_prop/(label.max()+1)*len(label))
        val_lb = int(valid_prop*len(label))
        train_idx = torch.cat([i[:percls_trn] for i in indices], dim=0)
        rest_index = torch.cat([i[percls_trn:] for i in indices], dim=0)
        rest_index = rest_index[torch.randperm(rest_index.size(0))]
        valid_idx = rest_index[:val_lb]
        test_idx = rest_index[val_lb:]
        split_idx = {'train': train_idx,
                     'valid': valid_idx,
                     'test': test_idx}
    return split_idx

'''-----------------Hypergraph-level Task Datasets Preprocessing'''

def convert_to_hyperedge_index(e_list):
    node_list = []
    edge_list = []
    for edge_idx, cur_he in enumerate(e_list):
        cur_size = len(cur_he)

        node_list += cur_he 
        edge_list += [edge_idx] * cur_size

    edge_index = np.array([node_list,edge_list], dtype = int)
    edge_index = torch.LongTensor(edge_index)
    return edge_index

def compute_degree_list(hyperedge_index):
    node_ids = hyperedge_index[0]  
    max_node_id = node_ids.max().item()  
    degrees = torch.bincount(node_ids, minlength=max_node_id + 1) 
    return degrees.tolist()  
