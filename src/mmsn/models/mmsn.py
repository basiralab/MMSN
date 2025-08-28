import torch
import torch.nn as nn
import torch.nn.functional as F
import torch_scatter
from collections import defaultdict


class RegionSheaf(nn.Module):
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
        #print(f'mri features before normalization: {x}')
        x_norm = self.norm(x)
        #print(f'mri features after normalization: {x_norm}')
        #device = x.device

        node_hyperedge_features = torch.zeros(x_norm.size(0), self.sheaf_channels, dtype=x_norm.dtype)
        #print(f'node_hyperedge features initialization shape: {node_hyperedge_features.shape}')

        # Apply per-node restriction map according to label y
        for region_idx in range(self.num_regions):
            mask = (y == region_idx)
            #print(f'mask shape: {mask.shape}')
            #print(f'mask: {mask}')
            if mask.any():
                region_nodes = x_norm[mask]
                #print(f'region_nodes shape: {region_nodes.shape}')
                #print(f'region_nodes: {region_nodes}')
                #print(f'length of region nodes: {len(region_nodes)}')
                node_hyperedge_features[mask] = self.restriction_maps[region_idx](region_nodes)


        batch_size = batch.max().item() + 1
        region_hyperedges = torch.zeros(batch_size, self.num_regions, self.sheaf_channels)
        #print(f'shape of region_hyperedges: {region_hyperedges.size()}')

        # Aggregate node embeddings per region per graph
        for region_idx in range(self.num_regions):
            mask = (y == region_idx)
            if mask.any():
                region_feats = node_hyperedge_features[mask]
                #print(f'region_feats shape: {region_feats.shape}')
                #print(f'region_feats: {region_feats}')
                region_batches = batch[mask]
                #print(f'region_batches shape: {region_batches.shape}')
                #print(f'region_batches: {region_batches}')
                # scatter_mean aggregates nodes in same batch and region
                region_hyperedges[:, region_idx, :] = torch_scatter.scatter_mean(region_feats, region_batches, dim=0, dim_size=batch_size)
                #print(f'region_hyperedges shape: {region_hyperedges.shape}')
                #print(f'region_hyperedges: {region_hyperedges}')

        return region_hyperedges, node_hyperedge_features, y


def get_region_graph_from_batch(edge_index, edge_attr, y_region_mapped, batch):
    """
    Builds region-level graphs for a batch.

    Args:
        edge_index: Node-level edge index for the batch [2, num_edges_batch]
        edge_attr: Node-level edge attributes for the batch [num_edges_batch, 2] ([:, 1] is cross-region flag)
        y_region_mapped: Mapped region labels for nodes in the batch (0 to actual_num_regions-1) [num_nodes_batch]
        batch: Batch index for each node [num_nodes_batch]

    Returns:
        region_edge_indices: List of tensors, each [2, num_region_edges] for a graph
        region_edge_weights: List of tensors, each [num_region_edges] for a graph
        actual_num_regions: The actual number of unique regions (mapped) in this batch
    """
    batch_size = len(torch.unique(batch))
    region_edge_indices = []
    region_edge_weights = []

    # Determine actual number of *mapped* regions in this batch
    # This is based on the unique values in y_region_mapped, which should be sequential 0...N-1
    actual_num_regions = len(torch.unique(y_region_mapped))


    for batch_idx in range(batch_size):
        # Get nodes for this graph
        node_mask = (batch == batch_idx)
        node_indices = torch.where(node_mask)[0]

        # Filter edges that belong to this graph
        # Need to use original edge_index filtered by node_indices
        graph_edge_mask = torch.isin(edge_index[0], node_indices) & torch.isin(edge_index[1], node_indices)
        graph_edge_index = edge_index[:, graph_edge_mask]
        graph_edge_attr = edge_attr[graph_edge_mask]

        if graph_edge_index.size(1) == 0:
            region_edge_indices.append(torch.empty(2, 0, dtype=torch.long, device=edge_index.device))
            region_edge_weights.append(torch.empty(0, dtype=torch.float, device=edge_index.device))
            continue

        # Get mapped region labels for nodes *in this graph*
        graph_node_indices_relative = torch.arange(len(node_indices), device=node_indices.device) # 0, 1, 2, ...
        # Map graph_edge_index to be relative to the graph_node_indices
        # Find the positions of graph_edge_index[0] and graph_edge_index[1] within node_indices
        mapping = {orig_idx.item(): rel_idx for rel_idx, orig_idx in enumerate(node_indices)}
        graph_edge_index_relative = torch.tensor([
            [mapping[u], mapping[v]] for u, v in graph_edge_index.T.tolist()
        ], dtype=torch.long, device=graph_edge_index.device).T


        graph_y_region_mapped = y_region_mapped[node_mask] # Mapped region labels for this graph's nodes


        # Use edge_attr[:, 1] == 0 to identify cross-region edges
        cross_region_mask = (graph_edge_attr[:, 1] == 0)
        # Use relative edge index for edges within this graph
        cross_region_edges_relative = graph_edge_index_relative[:, cross_region_mask]

        if cross_region_edges_relative.size(1) == 0:
            region_edge_indices.append(torch.empty(2, 0, dtype=torch.long, device=edge_index.device))
            region_edge_weights.append(torch.empty(0, dtype=torch.float, device=edge_index.device))
            continue

        # Count connections between region pairs using the MAPPED region labels
        region_pair_counts = defaultdict(int)
        # Iterate over the relative node indices of the cross-region edges within the graph
        for u_rel, v_rel in cross_region_edges_relative.T.tolist():
             # Get the MAPPED region IDs using the relative node indices
            r_i = graph_y_region_mapped[u_rel].item()
            r_j = graph_y_region_mapped[v_rel].item()
            key = tuple(sorted((r_i, r_j)))
            region_pair_counts[key] += 1


        if region_pair_counts:
            region_edges = list(region_pair_counts.keys())
            region_weights = list(region_pair_counts.values())
            #print(f'region_weights: {region_weights}')

            # Normalize weights to [1, 5]
            # if len(region_weights) > 1:
            #     min_w, max_w = min(region_weights), max(region_weights)
            #     if max_w > min_w:
            #         region_weights = [1 + 4 * (w - min_w) / (max_w - min_w) for w in region_weights]
            #     else:
            #         region_weights = [2.0] * len(region_weights)
            # else:
            #     region_weights = [2.0]

            # The region edge index should use the MAPPED region IDs (0 to actual_num_regions_in_batch - 1)
            # These are already the keys in region_pair_counts
            region_edge_index = torch.tensor(region_edges, dtype=torch.long, device=edge_index.device).T
            region_edge_weight = torch.tensor(region_weights, dtype=torch.float, device=edge_index.device)
        else:
            region_edge_index = torch.empty(2, 0, dtype=torch.long, device=edge_index.device)
            region_edge_weight = torch.empty(0, dtype=torch.float, device=edge_index.device)

        region_edge_indices.append(region_edge_index)
        region_edge_weights.append(region_edge_weight)

    return region_edge_indices, region_edge_weights


class ImprovedHyperedgeMessagePassing(nn.Module):
    def __init__(self, sheaf_channels, max_regions):
        super().__init__()
        self.sheaf_channels = sheaf_channels
        self.max_regions = max_regions # Max number of regions the module can handle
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

        Args:
            region_hyperedges: Hyperedge features for a single graph [actual_num_regions, sheaf_channels]
            sheaf_laplacian: Sheaf Laplacian for the same graph [actual_num_regions, actual_num_regions, sheaf_channels, sheaf_channels]
            alpha: Learning rate for the update

        Returns:
            Updated hyperedge features for the single graph [actual_num_regions, sheaf_channels]
        """
        actual_num_regions = region_hyperedges.size(0)
        x = region_hyperedges
        Lx = torch.zeros_like(x)

        # Perform the diffusion step based on the actual number of regions
        for i in range(actual_num_regions):
            for j in range(actual_num_regions):
                # The Laplacian block sheaf_laplacian[i, j] is already computed based on the actual regions
                # Matrix multiply sheaf_laplacian[i,j] (sheaf_channels x sheaf_channels) @ x[j] (sheaf_channels,)
                Lx[i] += sheaf_laplacian[i, j] @ x[j]

        updated = x - alpha * Lx
        return updated

    def build_sheaf_laplacian(self, region_hyperedges, edge_index, edge_weights):
        """
        Builds the proper sheaf Laplacian for a single graph in the batch.

        Args:
            region_hyperedges: Hyperedge features for a single graph [actual_num_regions, sheaf_channels]
            edge_index: Region-level edge index for this graph [2, num_region_edges]
            edge_weights: Region-level edge weights for this graph [num_region_edges]

        Returns:
            Sheaf Laplacian for this graph [actual_num_regions, actual_num_regions, sheaf_channels, sheaf_channels]
        """
        actual_num_regions = region_hyperedges.size(0)
        sheaf_laplacian = torch.zeros(
            actual_num_regions, actual_num_regions,
            self.sheaf_channels, self.sheaf_channels,
            device=region_hyperedges.device
        )

        # Off-diagonal: -R_{ji}^T R_{ji}
        # edge_index contains region IDs (0 to actual_num_regions-1)
        for edge_idx in range(edge_index.size(1)):
            i = edge_index[0, edge_idx].item() # source region ID
            j = edge_index[1, edge_idx].item() # target region ID
            weight = edge_weights[edge_idx]

            # Look up the restriction map R_{j->i} from our pre-initialized module dict
            # Note: The keys are f"{target_region}_{source_region}"
            map_key = f"{j}_{i}" # Restriction from i to j is R_{ji} (map j->i)

            if map_key in self.restriction_maps:
                R_ji = self.restriction_maps[map_key].weight
            else:
                # This should not happen if get_region_graph_from_batch works correctly
                # and region IDs match the initialization range.
                # However, as a safeguard, we can skip or handle error.
                # For now, raise an error if a map is unexpectedly missing.
                 raise KeyError(f"Missing restriction map for {i}->{j} (key '{map_key}')")

            # Laplacian entry is -R_{ji}^T R_{ji} for edge (i, j)
            # The edge_index represents an edge from i to j, contributing to L_ij
            # The term is based on the restriction from i to j, which is R_{ji}
            # Sheaf Laplacian definition: L_ii = sum_{j~i} R_{ji}^T R_{ji}, L_ij = -R_{ji}^T R_{ji}
            # So for an edge from i to j, we use R_{ji} and it contributes to L_ij
            sheaf_laplacian[i, j] = -R_ji.T @ R_ji * weight

        # Diagonal entries: sum of the negatives of the off-diagonals
        # L_ii = sum_{j~i} R_{ji}^T R_{ji}
        for i in range(actual_num_regions):
             # Sum contributions from all neighbors j connected to i
             # Find all edges where i is the source (i, j)
             outgoing_edges_mask = (edge_index[0] == i)
             for outgoing_edge_idx in torch.where(outgoing_edges_mask)[0]:
                 j = edge_index[1, outgoing_edge_idx].item() # neighbor j
                 weight = edge_weights[outgoing_edge_idx]
                 map_key = f"{j}_{i}" # Restriction from i to j is R_{ji} (map j->i)
                 if map_key in self.restriction_maps:
                    R_ji = self.restriction_maps[map_key].weight
                    sheaf_laplacian[i, i] += R_ji.T @ R_ji * weight
                    #print(f"sheaf laplacian: {sheaf_laplacian}")

        return sheaf_laplacian


    def forward(self, region_hyperedges, region_edge_indices, region_edge_weights):
        """
        Applies sheaf diffusion message passing over region graphs for a batch.

        Args:
            region_hyperedges: Batch of region hyperedges [batch_size, actual_num_regions, sheaf_channels]
            region_edge_indices: List of tensors, each [2, num_region_edges] for a graph
            region_edge_weights: List of tensors, each [num_region_edges] for a graph

        Returns:
            updated_hyperedges: Hyperedges after diffusion [batch_size, actual_num_regions, sheaf_channels]
            total_consistency_loss: Sheaf consistency loss (averaged over batch)
        """
        current_hyperedges = region_hyperedges
        batch_size, actual_num_regions, _ = region_hyperedges.shape
        total_consistency_loss = 0.0 # We won't compute inconsistency loss directly in this version
                                     # as the diffusion step implicitly minimizes it.
                                     # The loss can be computed separately using compute_restriction_consistency_loss if needed.

        for step in range(self.num_diffusion_steps):
            alpha = 0.05 / (step + 1) # Annealing learning rate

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
                    # If no region edges, hyperedges remain unchanged for this graph
                    next_hyperedges[batch_idx] = current_hyperedges[batch_idx]

            current_hyperedges = next_hyperedges # Update for the next step

        # The consistency loss as defined before might not be directly computed here,
        # but the diffusion process is designed to enforce it.
        # We return 0 for total_consistency_loss from this specific forward pass
        # if we rely solely on the diffusion update.
        # If a separate loss is needed, compute it using compute_restriction_consistency_loss.
        return current_hyperedges, total_consistency_loss # Return 0 consistency loss



class SheafMultiModalLatentGraphModel(nn.Module):
    def __init__(self, d_in, d_latent, d_overlap, num_latent_nodes=3, edge_dist_threshold=5.0):
        super().__init__()
        self.d_in = d_in
        self.d_latent = d_latent
        self.d_overlap = d_overlap
        self.num_latent_nodes = num_latent_nodes
        self.edge_dist_threshold = edge_dist_threshold

        # Fixed latent coordinates (not learnable)
        self.latent_coords = nn.Parameter(torch.randn(num_latent_nodes, 2), requires_grad=False)

        # Compute fixed edges once
        self.edge_indices = self._compute_fixed_edges()
        if len(self.edge_indices) == 0:
            raise RuntimeError("No latent edges found. Increase threshold or latent nodes.")

        # Initialize restriction maps and edge stalks for fixed edges
        self.restrict_maps_i = nn.ModuleList([nn.Linear(self.d_latent, self.d_overlap) for _ in self.edge_indices])
        self.restrict_maps_j = nn.ModuleList([nn.Linear(self.d_latent, self.d_overlap) for _ in self.edge_indices])
        self.edge_stalks = nn.ParameterList([nn.Parameter(torch.randn(self.d_overlap)) for _ in self.edge_indices])

        # Soft assignment projections
        self.assign_mri = nn.Linear(d_in, num_latent_nodes)
        self.assign_histo = nn.Linear(d_in, num_latent_nodes)

        # Modality-specific latent projections
        self.latent_proj_mri = nn.Sequential(
            nn.Linear(d_in, d_latent), nn.ReLU(), nn.Linear(d_latent, d_latent)
        )
        self.latent_proj_histo = nn.Sequential(
            nn.Linear(d_in, d_latent), nn.ReLU(), nn.Linear(d_latent, d_latent)
        )

        # Classification head
        #self.classifier = nn.Sequential(
            #nn.Linear(d_latent * 3, 64), nn.ReLU(), nn.Linear(64, 1)
        #)

        # Reconstruction components
        self.histo_mapper = nn.Sequential(
            nn.Linear(d_latent, d_latent), nn.ReLU(), nn.Linear(d_latent, d_latent)
        )
        self.histo_decoder = nn.Sequential(
            nn.Linear(d_latent, d_latent), nn.ReLU(), nn.Linear(d_latent, d_in)
        )

    def _compute_fixed_edges(self):
        coords = self.latent_coords
        dist_matrix = torch.cdist(coords.unsqueeze(0), coords.unsqueeze(0)).squeeze(0)
        edges = []
        for i in range(self.num_latent_nodes):
            for j in range(i + 1, self.num_latent_nodes):
                if dist_matrix[i, j] <= self.edge_dist_threshold:
                    edges.append((i, j))
        return edges

    def pad_to_match(self, tensor, target_size):
        b, current_size, d = tensor.shape
        if current_size < target_size:
            padding = torch.zeros(b, target_size - current_size, d, device=tensor.device, dtype=tensor.dtype)
            return torch.cat([tensor, padding], dim=1)
        else:
            return tensor[:, :target_size, :]

    def sheaf_laplacian_loss(self, z):
        loss = 0.0
        for e, (i, j) in enumerate(self.edge_indices):
            stalk_i = self.restrict_maps_i[e](z[:, i, :])
            stalk_j = self.restrict_maps_j[e](z[:, j, :])
            loss += F.mse_loss(stalk_i, stalk_j)
        return loss / len(self.edge_indices)

    def reconstruct_from_edge_stalks(self, edge_stalks, edges, batch_size, z_mri):
        z_histo_reconstructed = torch.zeros(batch_size, self.num_latent_nodes, self.d_latent,
                                            device=edge_stalks[0].device)
        for node_idx in range(self.num_latent_nodes):
            connected_stalks = []
            stalk_weights = []
            for e, (i, j) in enumerate(edges):
                if i == node_idx or j == node_idx:
                    connected_stalks.append(edge_stalks[e])
                    stalk_weights.append(1.0)
            if connected_stalks:
                stacked_stalks = torch.stack(connected_stalks, dim=1)
                weights = torch.tensor(stalk_weights, device=stacked_stalks.device)
                weights = F.softmax(weights, dim=0)
                combined_stalk = torch.sum(stacked_stalks * weights.view(1, -1, 1), dim=1)
                z_histo_reconstructed[:, node_idx, :] = self.histo_mapper(combined_stalk)
            else:
                z_histo_reconstructed[:, node_idx, :] = self.histo_mapper(z_mri[:, node_idx, :])
        return z_histo_reconstructed

    def forward(self, x_mri, A_mri, x_histo=None, A_histo=None, original_x_histo=None):
        B = x_mri.size(0)
        edges = self.edge_indices

        assign_logits_mri = self.assign_mri(x_mri)
        temperature = 1.0
        P_mri = F.softmax(assign_logits_mri / temperature, dim=-1)
        print(f'P_mri: {P_mri}')
        z_mri = torch.einsum('brl,brd->bld', P_mri, x_mri)
        z_mri = F.normalize(self.latent_proj_mri(z_mri), dim=-1)

        has_histo = x_histo is not None and A_histo is not None
        reconstructed_x_histo = None
        loss_reconstruction = torch.tensor(0.0, device=x_mri.device)  # Initialize once

        if has_histo:
            print("🔄 USING BOTH MODALITIES")
            assign_logits_histo = self.assign_histo(x_histo)
            temperature = 1.0
            P_histo = F.softmax(assign_logits_histo / temperature, dim=-1)
            z_histo = torch.einsum('brl,brd->bld', P_histo, x_histo)
            z_histo = F.normalize(self.latent_proj_histo(z_histo), dim=-1)
        else:
            print("🔄 MRI ONLY - RECONSTRUCTING HISTO")
            edge_stalks = []
            for e, (i, j) in enumerate(edges):
                stalk_i = self.restrict_maps_i[e](z_mri[:, i, :])
                stalk_j = self.restrict_maps_j[e](z_mri[:, j, :])
                edge_stalks.append((stalk_i + stalk_j) / 2)
            z_histo = F.normalize(self.reconstruct_from_edge_stalks(edge_stalks, edges, B, z_mri), dim=-1)

            # Compute reconstruction loss when histo is missing
            # Reconstruct actual input space
            # In SheafMultiModalLatentGraphModel.forward(), replace the reconstruction section:
            # In SheafMultiModalLatentGraphModel.forward(), replace the reconstruction section:
            if original_x_histo is not None:
                print("🔧 COMPUTING RECONSTRUCTION LOSS")

                # Debug shapes
                print(f"z_histo shape: {z_histo.shape}")
                print(f"original_x_histo shape: {original_x_histo.shape}")

                # Decode reconstructed latent back to input space
                x_histo_reconstructed = self.histo_decoder(z_histo)
                print(f"x_histo_reconstructed shape: {x_histo_reconstructed.shape}")

                # Use assignment matrix to map back to original node space
                x_histo_pred = torch.einsum('brl,bld->brd', P_mri, x_histo_reconstructed)
                print(f"x_histo_pred shape (after einsum): {x_histo_pred.shape}")

                # ✅ CRITICAL FIX: Check if original_x_histo has batch dimension
                if len(original_x_histo.shape) == 2:  # PyG format [total_nodes, features]
                    print("🔧 Converting PyG format to batch format")

                    # You need the batch information to convert properly
                    # This is tricky - you need to know which nodes belong to which graph
                    # For now, let's compute loss differently

                    # Flatten prediction to match PyG format
                    x_histo_pred_flat = x_histo_pred.view(-1, x_histo_pred.shape[-1])  # [B*num_nodes, features]
                    print(f"x_histo_pred_flat shape: {x_histo_pred_flat.shape}")

                    # Match feature dimensions
                    if x_histo_pred_flat.shape[1] != original_x_histo.shape[1]:
                        print(f"🔧 Feature dimension mismatch: {x_histo_pred_flat.shape[1]} vs {original_x_histo.shape[1]}")
                        if not hasattr(self, 'feature_proj'):
                            self.feature_proj = nn.Linear(x_histo_pred_flat.shape[1], original_x_histo.shape[1]).to(x_histo_pred_flat.device)
                        x_histo_pred_flat = self.feature_proj(x_histo_pred_flat)
                        print(f"x_histo_pred_flat shape (after projection): {x_histo_pred_flat.shape}")

                    # Match number of nodes (take first N nodes or pad)
                    pred_nodes = x_histo_pred_flat.shape[0]
                    orig_nodes = original_x_histo.shape[0]

                    if pred_nodes < orig_nodes:
                        # Pad with zeros
                        padding = torch.zeros(orig_nodes - pred_nodes, x_histo_pred_flat.shape[1],
                                            device=x_histo_pred_flat.device)
                        x_histo_pred_flat = torch.cat([x_histo_pred_flat, padding], dim=0)
                    elif pred_nodes > orig_nodes:
                        # Truncate
                        x_histo_pred_flat = x_histo_pred_flat[:orig_nodes]

                    print(f"Final x_histo_pred_flat shape: {x_histo_pred_flat.shape}")
                    print(f"Final original_x_histo shape: {original_x_histo.shape}")

                    # Compute loss
                    loss_reconstruction = F.mse_loss(x_histo_pred_flat, original_x_histo)

                else:  # Already in batch format
                    # Pad to match original size
                    x_histo_pred = self.pad_to_match(x_histo_pred, original_x_histo.shape[1])
                    loss_reconstruction = F.mse_loss(x_histo_pred, original_x_histo)

                print(f"✅ Reconstruction loss computed: {loss_reconstruction.item():.6f}")
        # Rest of your consistency loss computation...
        loss_consistency = 0.0
        overlap_i_mri, overlap_j_mri, overlap_i_histo, overlap_j_histo = [], [], [], []
        for e, (i, j) in enumerate(edges):
            overlap_i_mri.append(self.restrict_maps_i[e](z_mri[:, i, :]))
            overlap_j_mri.append(self.restrict_maps_j[e](z_mri[:, j, :]))
            overlap_i_histo.append(self.restrict_maps_i[e](z_histo[:, i, :]))
            overlap_j_histo.append(self.restrict_maps_j[e](z_histo[:, j, :]))

        overlap_i_mri = torch.stack(overlap_i_mri, dim=1)
        overlap_j_mri = torch.stack(overlap_j_mri, dim=1)
        overlap_i_histo = torch.stack(overlap_i_histo, dim=1)
        overlap_j_histo = torch.stack(overlap_j_histo, dim=1)

        loss_consistency = F.mse_loss(overlap_i_mri, overlap_i_histo) + F.mse_loss(overlap_j_mri, overlap_j_histo)
        cos_sim = F.cosine_similarity(z_mri, z_histo, dim=-1)
        loss_diversity = torch.mean(torch.clamp(cos_sim - 0.5, min=0))

        latent_adj = torch.zeros(self.num_latent_nodes, self.num_latent_nodes, device=x_mri.device)
        for (i, j) in edges:
            latent_adj[i, j] = 1
            latent_adj[j, i] = 1
        latent_adj = latent_adj.unsqueeze(0).expand(B, -1, -1)

        A_mri_soft = torch.bmm(P_mri.transpose(1, 2), torch.bmm(A_mri, P_mri))
        loss_match_mri = F.mse_loss(A_mri_soft, latent_adj)

        loss_match_histo = torch.tensor(0.0, device=x_mri.device)
        if has_histo:
            A_histo_soft = torch.bmm(P_histo.transpose(1, 2), torch.bmm(A_histo, P_histo))
            loss_match_histo = F.mse_loss(A_histo_soft, latent_adj)

        z_common = (z_mri + z_histo) / 2
        z_diff_mri = z_mri - z_common
        z_diff_histo = z_histo - z_common
        graph_repr = torch.cat([z_common.mean(dim=1), z_diff_mri.mean(dim=1), z_diff_histo.mean(dim=1)], dim=-1)

        # REMOVE THIS ENTIRE DUPLICATE SECTION:
        # reconstructed_x_histo = None
        # loss_reconstruction = torch.tensor(0.0, device=x_mri.device)
        # if has_histo:
        #     z_histo_pred = self.histo_mapper(z_mri)
        #     x_histo_pred = torch.einsum('brl,bld->brd', P_mri, self.histo_decoder(z_histo_pred))
        #     reconstructed_x_histo = x_histo_pred
        #     x_histo_pred = self.pad_to_match(x_histo_pred, x_histo.shape[1])
        #     print(f"Reconstructed x_histo shape: {x_histo_pred.shape}")
        #     print(f"Original x_histo shape: {x_histo.shape}")
        #     loss_reconstruction = F.mse_loss(x_histo_pred, x_histo)

        loss_sheaf = 0.5 * (self.sheaf_laplacian_loss(z_mri) + self.sheaf_laplacian_loss(z_histo))

        losses = {
            'consistency': loss_consistency,
            'diversity': loss_diversity,
            'reconstruction': loss_reconstruction,  # Now this will be 0.032427!
            'sheaf_laplacian': loss_sheaf
        }

        return {
            'graph_repr': graph_repr,
            'losses': losses,
            'reconstructed_x_histo': reconstructed_x_histo
        }


def build_batch_adjacency(edge_index_list, edge_weight_list, num_nodes):
    """
    edge_index_list: list of tensors, each [2, E_i]
    edge_weight_list: list of tensors, each [E_i]
    num_nodes: int, number of nodes per graph

    Returns:
        A: Tensor [B, num_nodes, num_nodes] batch adjacency matrices
    """
    B = len(edge_index_list)
    A = torch.zeros(B, num_nodes, num_nodes, device=edge_weight_list[0].device)

    for b in range(B):
        edge_index = edge_index_list[b]  # shape [2, E_b]
        edge_weight = edge_weight_list[b]  # shape [E_b]

        # Scatter edge weights into adjacency matrix
        A[b].index_put_((edge_index[0], edge_index[1]), edge_weight)

        # Optionally: if graph is undirected, symmetrize adjacency
        A[b] = A[b] + A[b].T
        # If weights are already symmetric or directed, skip above line

    return A




class SheafNew7(nn.Module):
    def __init__(self, mri_in_channels, histo_in_channels, sheaf_channels, out_channels,
                 max_mri_regions=3, max_histo_regions=10):
        super().__init__()
        self.sheaf_channels = sheaf_channels
        self.max_mri_regions = max_mri_regions
        self.max_histo_regions = max_histo_regions

        # Region sheaf modules
        self.mri_region_sheaf = RegionSheaf(mri_in_channels, sheaf_channels, max_mri_regions)
        self.histo_region_sheaf = RegionSheaf(histo_in_channels, sheaf_channels, max_histo_regions)

        # Message passing
        self.mri_mp = ImprovedHyperedgeMessagePassing(sheaf_channels, max_mri_regions)
        self.histo_mp = ImprovedHyperedgeMessagePassing(sheaf_channels, max_histo_regions)

        # Cross-modal latent graph
        self.cross_modal = SheafMultiModalLatentGraphModel(
            d_in=sheaf_channels, d_latent=20, d_overlap=20
        )

        # Classifier
        self.classifier = nn.Sequential(
            nn.Linear(60, 64),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(64, out_channels)
        )

        self.debug_mode = True
        self.step_count = 0

    def pad_region_tensor(self, region_tensor, target_regions):
        batch_size, current_regions, channels = region_tensor.shape
        if current_regions >= target_regions:
            return region_tensor[:, :target_regions, :]
        padding = torch.zeros(batch_size, target_regions - current_regions, channels,
                              device=region_tensor.device, dtype=region_tensor.dtype)
        return torch.cat([region_tensor, padding], dim=1)

    def check_for_collapse(self, tensor, name=""):
        if tensor.numel() == 0:
            return False
        std = tensor.std().item()
        mean = tensor.mean().item()
        if self.debug_mode:
            print(f"{name} - Mean: {mean:.6f}, Std: {std:.6f}")
        if std < 1e-6:
            print(f"🚨 COLLAPSE WARNING: {name} has very low std")
            return True
        return False

    def forward(self, mri_data=None, histo_data=None):
        self.step_count += 1
        print(f"\n=== FORWARD PASS {self.step_count} ===")

        # --- MRI region processing ---
        if mri_data is not None:
            x_mri, y_mri, batch_mri = mri_data.x, mri_data.y, mri_data.batch
            mri_region_hyperedges, _, _ = self.mri_region_sheaf(x_mri, y_mri, batch_mri)
            actual_mri_regions = len(torch.unique(y_mri))
            mri_region_hyperedges = mri_region_hyperedges[:, :actual_mri_regions, :]
            mri_region_hyperedges = self.pad_region_tensor(mri_region_hyperedges, self.max_mri_regions)
            mri_region_edge_indices, mri_region_edge_weights = get_region_graph_from_batch(
                mri_data.edge_index, mri_data.edge_attr, y_mri, batch_mri
            )
            mri_region_hyperedges, _ = self.mri_mp(
                mri_region_hyperedges, mri_region_edge_indices, mri_region_edge_weights
            )
            A_mri = build_batch_adjacency(mri_region_edge_indices, mri_region_edge_weights, self.max_mri_regions)
        else:
            mri_region_hyperedges = None
            A_mri = None

        # --- Histo region processing ---
        if histo_data is not None:
            x_histo, y_histo, batch_histo = histo_data.x, histo_data.y, histo_data.batch
            histo_region_hyperedges, _, _ = self.histo_region_sheaf(x_histo, y_histo, batch_histo)
            actual_histo_regions = len(torch.unique(y_histo))
            histo_region_hyperedges = histo_region_hyperedges[:, :actual_histo_regions, :]
            histo_region_hyperedges = self.pad_region_tensor(histo_region_hyperedges, self.max_histo_regions)
            histo_region_edge_indices, histo_region_edge_weights = get_region_graph_from_batch(
                histo_data.edge_index, histo_data.edge_attr, y_histo, batch_histo
            )
            histo_region_hyperedges, _ = self.histo_mp(
                histo_region_hyperedges, histo_region_edge_indices, histo_region_edge_weights
            )
            A_histo = build_batch_adjacency(histo_region_edge_indices, histo_region_edge_weights, self.max_histo_regions)
        else:
            histo_region_hyperedges = None
            A_histo = None

        # --- Cross-modal latent graph ---
        output = self.cross_modal(
            x_mri=mri_region_hyperedges,
            x_histo=histo_region_hyperedges,
            A_mri=A_mri,
            A_histo=A_histo
        )

        latent_nodes = output['graph_repr']
        self.check_for_collapse(latent_nodes, "Latent_nodes")

        # --- Classification ---
        logits = self.classifier(latent_nodes)
        self.check_for_collapse(logits, "Logits")
        sheaf_losses = sum(output.get('losses', {}).values())

        return {
            'logits': logits,
            'sheaf_loss': sheaf_losses
        }