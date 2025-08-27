import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


class SheafMultiModalLatentGraphModel(nn.Module):
    """
    Handles cross-modal alignment between MRI and histopathology representations.
    Uses a learnable latent graph structure for soft alignment.
    """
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
        self.restrict_maps_i = nn.ModuleList([
            nn.Linear(self.d_latent, self.d_overlap) for _ in self.edge_indices
        ])
        self.restrict_maps_j = nn.ModuleList([
            nn.Linear(self.d_latent, self.d_overlap) for _ in self.edge_indices
        ])
        self.edge_stalks = nn.ParameterList([
            nn.Parameter(torch.randn(self.d_overlap)) for _ in self.edge_indices
        ])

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
            padding = torch.zeros(b, target_size - current_size, d, 
                                device=tensor.device, dtype=tensor.dtype)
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

        # MRI processing
        assign_logits_mri = self.assign_mri(x_mri)
        temperature = 1.0
        P_mri = F.softmax(assign_logits_mri / temperature, dim=-1)
        z_mri = torch.einsum('brl,brd->bld', P_mri, x_mri)
        z_mri = F.normalize(self.latent_proj_mri(z_mri), dim=-1)

        has_histo = x_histo is not None and A_histo is not None
        loss_reconstruction = torch.tensor(0.0, device=x_mri.device)

        if has_histo:
            # Both modalities available
            assign_logits_histo = self.assign_histo(x_histo)
            P_histo = F.softmax(assign_logits_histo / temperature, dim=-1)
            z_histo = torch.einsum('brl,brd->bld', P_histo, x_histo)
            z_histo = F.normalize(self.latent_proj_histo(z_histo), dim=-1)
        else:
            # MRI only - reconstruct histo
            edge_stalks = []
            for e, (i, j) in enumerate(edges):
                stalk_i = self.restrict_maps_i[e](z_mri[:, i, :])
                stalk_j = self.restrict_maps_j[e](z_mri[:, j, :])
                edge_stalks.append((stalk_i + stalk_j) / 2)
            z_histo = F.normalize(self.reconstruct_from_edge_stalks(edge_stalks, edges, B, z_mri), dim=-1)

            # Compute reconstruction loss
            if original_x_histo is not None:
                x_histo_reconstructed = self.histo_decoder(z_histo)
                x_histo_pred = torch.einsum('brl,bld->brd', P_mri, x_histo_reconstructed)
                
                # Handle format conversion
                if len(original_x_histo.shape) == 2:  # PyG format
                    x_histo_pred_flat = x_histo_pred.view(-1, x_histo_pred.shape[-1])
                    
                    # Match feature dimensions
                    if x_histo_pred_flat.shape[1] != original_x_histo.shape[1]:
                        if not hasattr(self, 'feature_proj'):
                            self.feature_proj = nn.Linear(
                                x_histo_pred_flat.shape[1], 
                                original_x_histo.shape[1]
                            ).to(x_histo_pred_flat.device)
                        x_histo_pred_flat = self.feature_proj(x_histo_pred_flat)
                    
                    # Match number of nodes
                    pred_nodes = x_histo_pred_flat.shape[0]
                    orig_nodes = original_x_histo.shape[0]
                    
                    if pred_nodes < orig_nodes:
                        padding = torch.zeros(orig_nodes - pred_nodes, x_histo_pred_flat.shape[1],
                                            device=x_histo_pred_flat.device)
                        x_histo_pred_flat = torch.cat([x_histo_pred_flat, padding], dim=0)
                    elif pred_nodes > orig_nodes:
                        x_histo_pred_flat = x_histo_pred_flat[:orig_nodes]
                    
                    loss_reconstruction = F.mse_loss(x_histo_pred_flat, original_x_histo)
                else:
                    x_histo_pred = self.pad_to_match(x_histo_pred, original_x_histo.shape[1])
                    loss_reconstruction = F.mse_loss(x_histo_pred, original_x_histo)

        # Compute consistency and other losses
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

        # Latent adjacency matching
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

        # Generate final representation
        z_common = (z_mri + z_histo) / 2
        z_diff_mri = z_mri - z_common
        z_diff_histo = z_histo - z_common
        graph_repr = torch.cat([z_common.mean(dim=1), z_diff_mri.mean(dim=1), z_diff_histo.mean(dim=1)], dim=-1)

        loss_sheaf = 0.5 * (self.sheaf_laplacian_loss(z_mri) + self.sheaf_laplacian_loss(z_histo))

        losses = {
            'consistency': loss_consistency,
            'diversity': loss_diversity,
            'reconstruction': loss_reconstruction,
            'sheaf_laplacian': loss_sheaf
        }

        return {
            'graph_repr': graph_repr,
            'losses': losses,
            'reconstructed_x_histo': None
        }