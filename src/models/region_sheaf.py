import torch
import torch.nn as nn
import torch.nn.functional as F
import torch_scatter
from collections import defaultdict


class RegionSheaf(nn.Module):
    """
    Processes regional node features into sheaf-compatible representations.
    Creates restriction maps for different brain/tissue regions.
    """
    def __init__(self, in_channels, sheaf_channels, num_regions):
        super().__init__()
        self.sheaf_channels = sheaf_channels
        self.in_channels = in_channels
        self.num_regions = num_regions

        self.norm = nn.BatchNorm1d(in_channels, eps=1e-5)

        # Create restriction maps for ALL regions once
        self.restriction_maps = nn.ModuleList([
            nn.Linear(in_channels, sheaf_channels) for _ in range(num_regions)
        ])

    def forward(self, x, y, batch):
        """
        Args:
            x: Node features [num_nodes, in_channels]
            y: Node region labels [num_nodes]
            batch: Batch indices [num_nodes]
        
        Returns:
            region_hyperedges: Region-level features [batch_size, num_regions, sheaf_channels]
            node_hyperedge_features: Node-level projected features [num_nodes, sheaf_channels]
            y: Region labels (passed through)
        """
        x_norm = self.norm(x)
        
        node_hyperedge_features = torch.zeros(x_norm.size(0), self.sheaf_channels, 
                                            dtype=x_norm.dtype, device=x_norm.device)

        # Apply per-node restriction map according to label y
        for region_idx in range(self.num_regions):
            mask = (y == region_idx)
            if mask.any():
                region_nodes = x_norm[mask]
                node_hyperedge_features[mask] = self.restriction_maps[region_idx](region_nodes)

        batch_size = batch.max().item() + 1
        region_hyperedges = torch.zeros(batch_size, self.num_regions, self.sheaf_channels,
                                      device=x_norm.device, dtype=x_norm.dtype)

        # Aggregate node embeddings per region per graph
        for region_idx in range(self.num_regions):
            mask = (y == region_idx)
            if mask.any():
                region_feats = node_hyperedge_features[mask]
                region_batches = batch[mask]
                # scatter_mean aggregates nodes in same batch and region
                region_hyperedges[:, region_idx, :] = torch_scatter.scatter_mean(
                    region_feats, region_batches, dim=0, dim_size=batch_size
                )

        return region_hyperedges, node_hyperedge_features, y


class ImprovedHyperedgeMessagePassing(nn.Module):
    """
    Implements sheaf diffusion message passing over region-level graphs.
    Uses restriction maps to enforce consistency between connected regions.
    """
    def __init__(self, sheaf_channels, max_regions):
        super().__init__()
        self.sheaf_channels = sheaf_channels
        self.max_regions = max_regions
        self.num_diffusion_steps = 1
        self.restriction_maps = nn.ModuleDict()

        # Create restriction maps for all possible region pairs based on max_regions
        for i in range(max_regions):
            for j in range(max_regions):
                if i != j:  # No self-loops for inter-region messaging
                    key = f"{j}_{i}"  # j → i: restriction from region i to region j
                    self.restriction_maps[key] = nn.Linear(sheaf_channels, sheaf_channels, bias=False)

    def sheaf_diffusion_step(self, region_hyperedges, sheaf_laplacian, alpha=0.01):
        """
        Applies one step of sheaf diffusion.
        """
        actual_num_regions = region_hyperedges.size(0)
        x = region_hyperedges
        Lx = torch.zeros_like(x)

        # Perform the diffusion step based on the actual number of regions
        for i in range(actual_num_regions):
            for j in range(actual_num_regions):
                # Matrix multiply sheaf_laplacian[i,j] @ x[j]
                Lx[i] += sheaf_laplacian[i, j] @ x[j]

        updated = x - alpha * Lx
        return updated

    def build_sheaf_laplacian(self, region_hyperedges, edge_index, edge_weights):
        """
        Builds the proper sheaf Laplacian for a single graph in the batch.
        """
        actual_num_regions = region_hyperedges.size(0)
        sheaf_laplacian = torch.zeros(
            actual_num_regions, actual_num_regions,
            self.sheaf_channels, self.sheaf_channels,
            device=region_hyperedges.device
        )

        # Off-diagonal: -R_{ji}^T R_{ji}
        for edge_idx in range(edge_index.size(1)):
            i = edge_index[0, edge_idx].item()  # source region ID
            j = edge_index[1, edge_idx].item()  # target region ID
            weight = edge_weights[edge_idx]

            # Look up the restriction map R_{j->i}
            map_key = f"{j}_{i}"

            if map_key in self.restriction_maps:
                R_ji = self.restriction_maps[map_key].weight
            else:
                raise KeyError(f"Missing restriction map for {i}->{j} (key '{map_key}')")

            # Sheaf Laplacian entry
            sheaf_laplacian[i, j] = -R_ji.T @ R_ji * weight

        # Diagonal entries: sum of the negatives of the off-diagonals
        for i in range(actual_num_regions):
            outgoing_edges_mask = (edge_index[0] == i)
            for outgoing_edge_idx in torch.where(outgoing_edges_mask)[0]:
                j = edge_index[1, outgoing_edge_idx].item()
                weight = edge_weights[outgoing_edge_idx]
                map_key = f"{j}_{i}"
                if map_key in self.restriction_maps:
                    R_ji = self.restriction_maps[map_key].weight
                    sheaf_laplacian[i, i] += R_ji.T @ R_ji * weight

        return sheaf_laplacian

    def forward(self, region_hyperedges, region_edge_indices, region_edge_weights):
        """
        Applies sheaf diffusion message passing over region graphs for a batch.
        """
        current_hyperedges = region_hyperedges
        batch_size, actual_num_regions, _ = region_hyperedges.shape
        total_consistency_loss = 0.0

        for step in range(self.num_diffusion_steps):
            alpha = 0.05 / (step + 1)  # Annealing learning rate
            next_hyperedges = torch.zeros_like(current_hyperedges)

            # Process each graph in the batch independently
            for batch_idx in range(batch_size):
                edge_index = region_edge_indices[batch_idx]
                edge_weights = region_edge_weights[batch_idx]

                if edge_index.size(1) > 0:
                    # Build Laplacian for this specific graph
                    sheaf_laplacian = self.build_sheaf_laplacian(
                        current_hyperedges[batch_idx], edge_index, edge_weights
                    )

                    # Apply diffusion step
                    next_hyperedges[batch_idx] = self.sheaf_diffusion_step(
                        current_hyperedges[batch_idx], sheaf_laplacian, alpha
                    )
                else:
                    # If no region edges, hyperedges remain unchanged
                    next_hyperedges[batch_idx] = current_hyperedges[batch_idx]

            current_hyperedges = next_hyperedges

        return current_hyperedges, total_consistency_loss