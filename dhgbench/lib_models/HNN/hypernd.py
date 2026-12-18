import torch
import torch.nn as nn
from lib_models.HNN.mlp import MLP
import torch_scatter
from torch.utils.checkpoint import checkpoint

class HyperND(nn.Module):
    def __init__(self, num_features, num_targets, args):

        super().__init__()

        self.hidden_dim = args.MLP_hidden
        self.num_layers = args.MLP_num_layers 
        self.dropout=args.dropout
        self.norm = args.normalization

        self.p = args.HyperND_ord
        self.tol = args.HyperND_tol
        self.max_steps = args.HyperND_steps
        self.aggr = args.aggregate
        self.alpha = args.restart_alpha

        self.cache = None
        self.diffusion_chunk_size = 64
        self.diffusion_chunk_threshold = 16_000_000

        self.decoder = MLP(in_channels=num_features,
            hidden_channels=self.hidden_dim,
            out_channels=num_targets,
            num_layers=self.num_layers,
            dropout=self.dropout,
            Normalization=self.norm,
            InputNorm=False)

    def reset_parameters(self):
        self.cache = None
        self.decoder.reset_parameters()

    def diffusion(self, data):
        if self.cache is not None and not data.x.requires_grad:
            return self.cache

        X = data.x
        # Y = nn.functional.one_hot(data.y)
        N = X.shape[-2]
        V, E = data.hyperedge_index[0], data.hyperedge_index[1]
        device = X.device

        ones = torch.ones(V.shape[0], device=device, dtype=torch.float32)
        D = torch_scatter.scatter_add(ones, V, dim=0, dim_size=N)

        ones = torch.ones(E.shape[0], device=device, dtype=torch.float32)
        DE = torch_scatter.scatter_add(ones, E, dim=0)
        incidence = None
        if self.aggr in {"sum", "add", "mean"}:
            incidence = torch.sparse_coo_tensor(
                torch.stack((V, E)), ones, (N, DE.shape[0]), device=device,
            ).coalesce()

        def rho(Z):
            return torch.pow(Z, self.p)

        def sigma(Z):
            Z = Z / DE.clamp_min(1)[:, None]
            return torch.pow(Z, 1. / self.p)

        def V2E(Z):
            Z = Z / torch.pow(D.clamp_min(1), 0.5)[:, None]
            if incidence is not None:
                Xe = torch.sparse.mm(incidence.t(), rho(Z))
                if self.aggr == "mean":
                    Xe = Xe / DE.clamp_min(1)[:, None]
            else:
                Xve = rho(Z[..., V, :]) # [nnz, C]
                Xe = torch_scatter.scatter(Xve, E, dim=-2, reduce=self.aggr) # [E, C]
            Xe = sigma(Xe)
            return Xe

        def E2V(Z):
            if incidence is not None:
                Xv = torch.sparse.mm(incidence, Z)
                if self.aggr == "mean":
                    Xv = Xv / D.clamp_min(1)[:, None]
            else:
                Xev = Z[..., E, :] # [nnz, C]
                Xv = torch_scatter.scatter(Xev, V, dim=-2, reduce=self.aggr, dim_size=N) # [N, C]
            Xv = Xv / torch.pow(D.clamp_min(1), 0.5)[:, None]
            return Xv

        chunked = DE.numel() * X.shape[-1] > self.diffusion_chunk_threshold

        def edge_norm_squared(Z):
            return V2E(Z).square().sum()

        def node_diffusion(Z):
            return E2V(V2E(Z))

        def chunks(Z, operation):
            # Each feature follows the same independent diffusion before phi.
            for part in Z.split(self.diffusion_chunk_size, dim=-1):
                yield checkpoint(operation, part, use_reentrant=False) if part.requires_grad else operation(part)

        def phi(Z):
            if chunked:
                squared = torch.stack(list(chunks(Z, edge_norm_squared))).sum()
            else:
                squared = torch.linalg.norm(V2E(Z), dim=-1, ord=2.).square().sum()
            return 2. * torch.sqrt(squared)

        # U = torch.cat([X, Y], -1) + 1e-6
        U = X / phi(X).clamp_min(1e-12)
        F = U
        def step(Z):
            diffused = torch.cat(list(chunks(Z, node_diffusion)), dim=-1) if chunked else node_diffusion(Z)
            G = (1. - self.alpha) * diffused + self.alpha * U
            return G / phi(G).clamp_min(1e-12)

        for i in range(self.max_steps):
            F_last = F
            F = checkpoint(step, F, use_reentrant=False) if X.requires_grad else step(F)

            d = torch.linalg.norm(F.detach() - F_last.detach(), ord='fro') / torch.linalg.norm(F.detach(), ord='fro')
            if d < self.tol:
                print(f'Interrupt hypergraph diffusion with {i} iterations and d={d}')
                break

        if not X.requires_grad:
            self.cache = F.detach()

        return F

    def forward(self, data):
        F = self.diffusion(data)
        return self.decoder(F), None 
