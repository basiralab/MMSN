import torch
import torch.nn as nn
import torch.nn.functional as F
from .region_sheaf import RegionSheaf, ImprovedHyperedgeMessagePassing
from .cross_modal_fusion import SheafMultiModalLatentGraphModel
from .utils import get_region_graph_from_batch, build_batch_adjacency


class SheafNew7(nn.Module):
    """
    Main MMSN model combining all components for multi-modal medical imaging.
    """
    def __init__(self, mri_in_channels, histo_in_channels, sheaf_channels, out_channels,
                 max_mri_regions=3, max_histo_regions=10, num_mp_layers=1):
        super().__init__()
        self.sheaf_channels = sheaf_channels
        self.num_mp_layers = num_mp_layers
        self.max_mri_regions = max_mri_regions
        self.max_histo_regions = max_histo_regions
        self.max_regions = max(max_mri_regions, max_histo_regions)

        # Initialize sheaf modules
        self.mri_region_sheaf = RegionSheaf(mri_in_channels, sheaf_channels, max_mri_regions)
        self.histo_region_sheaf = RegionSheaf(histo_in_channels, sheaf_channels, max_histo_regions)

        # Initialize message passing modules
        self.mri_mp = ImprovedHyperedgeMessagePassing(sheaf_channels, max_mri_regions)
        self.histo_mp = ImprovedHyperedgeMessagePassing(sheaf_channels, max_histo_regions)

        # Cross-modal fusion
        self.cross_modal_diffusion = SheafMultiModalLatentGraphModel(
            d_in=sheaf_channels, d_latent=20, d_overlap=20
        )

        # Final classifier
        self.classifier = nn.Sequential(
            nn.Linear(60, 64),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(64, out_channels)
        )
        
        self.debug_mode = True
        self.step_count = 0

    def pad_region_tensor(self, region_tensor, target_regions):
        """Pad region tensor to target number of regions"""
        batch_size, current_regions, channels = region_tensor.shape
        if current_regions >= target_regions:
            return region_tensor[:, :target_regions, :]

        padding = torch.zeros(batch_size, target_regions - current_regions, channels,
                            device=region_tensor.device, dtype=region_tensor.dtype)
        return torch.cat([region_tensor, padding], dim=1)

    def preprocess_mri_features(self, x_mri):
        """Normalize MRI features"""
        mean = x_mri.mean(dim=0, keepdim=True)
        std = x_mri.std(dim=0, keepdim=True)
        return (x_mri - mean) / (std + 1e-8)

    def remap_labels(self, y, num_regions):
        """Remap region labels to contiguous indices"""
        unique_labels = torch.unique(y)
        mapping = {int(orig): i for i, orig in enumerate(unique_labels)}
        remapped_y = torch.tensor([mapping[int(lbl)] for lbl in y], device=y.device)
        return remapped_y, mapping, list(unique_labels)

    def compute_intra_region_loss(self, node_features, region_labels, batch_ids, num_regions):
        """Compute intra-region consistency loss"""
        if node_features is None:
            return torch.tensor(0.0)
            
        loss = 0.0
        for region_id in range(num_regions):
            region_mask = (region_labels == region_id)
            if region_mask.any():
                region_node_feats = node_features[region_mask]
                region_batch_ids = batch_ids[region_mask]

                for graph_id in torch.unique(region_batch_ids):
                    graph_mask = (region_batch_ids == graph_id)
                    if graph_mask.sum() > 1:
                        graph_region_feats = region_node_feats[graph_mask]
                        graph_region_feats = F.normalize(graph_region_feats, dim=1)
                        region_mean = graph_region_feats.mean(dim=0, keepdim=True)
                        loss += F.mse_loss(graph_region_feats, region_mean.expand_as(graph_region_feats))
        return loss

    def normalize_loss(self, loss_tensor, target_scale=0.1):
        """Normalize loss to target scale"""
        if not isinstance(loss_tensor, torch.Tensor):
            return loss_tensor
        current_scale = loss_tensor.item()
        if current_scale > target_scale:
            return loss_tensor * (target_scale / current_scale)
        return loss_tensor

    def forward(self, mri_data=None, histo_data=None, original_histo_data=None):
        self.step_count += 1
        
        if self.debug_mode and self.step_count % 10 == 0:
            print(f"\n=== FORWARD PASS {self.step_count} ===")

        # Extract original histo features if available
        original_histo_features = None
        histo_to_process = histo_data if histo_data is not None else original_histo_data

        if histo_to_process is not None:
            x_histo = histo_to_process.x
            y_region_histo = histo_to_process.y
            batch_histo = histo_to_process.batch
            
            histo_region_hyperedges_orig, _, _ = self.histo_region_sheaf(
                x_histo, y_region_histo, batch_histo
            )
            original_histo_features = histo_region_hyperedges_orig

        # Apply dropout during training
        had_histo_originally = histo_data is not None
        if self.training and histo_data is not None and torch.rand(1).item() < 0.3:
            if self.debug_mode:
                print("🎭 DROPPING HISTO DATA FOR RECONSTRUCTION TRAINING")
            histo_data = None

        # Process MRI data
        if mri_data is not None:
            mri_data.x = self.preprocess_mri_features(mri_data.x)
            x_mri = mri_data.x
            y_region_mri = mri_data.y
            batch_mri = mri_data.batch
            edge_index_mri = mri_data.edge_index
            edge_attr_mri = mri_data.edge_attr

            actual_mri_regions = len(torch.unique(y_region_mri))

            mri_region_hyperedges, mri_node_hyperedge_features, _ = self.mri_region_sheaf(
                x_mri, y_region_mri, batch_mri
            )

            mri_region_hyperedges = mri_region_hyperedges[:, :actual_mri_regions, :]
            mri_region_hyperedges = self.pad_region_tensor(mri_region_hyperedges, self.max_mri_regions)

            mri_region_edge_indices, mri_region_edge_weights = get_region_graph_from_batch(
                edge_index_mri, edge_attr_mri, y_region_mri, batch_mri
            )

            mri_region_hyperedges, consistency_loss_mri = self.mri_mp(
                mri_region_hyperedges, mri_region_edge_indices, mri_region_edge_weights
            )

            A_mri = build_batch_adjacency(mri_region_edge_indices, mri_region_edge_weights, self.max_mri_regions)
        else:
            mri_region_hyperedges = None
            mri_node_hyperedge_features = None
            consistency_loss_mri = torch.tensor(0.0)
            actual_mri_regions = 0

        # Process Histo data
        if histo_data is not None:
            x_histo = histo_data.x
            y_region_histo = histo_data.y
            batch_histo = histo_data.batch
            edge_index_histo = histo_data.edge_index
            edge_attr_histo = histo_data.edge_attr
            remapped_y_histo, mapping, inverse_mapping = self.remap_labels(y_region_histo, num_regions=10)

            actual_histo_regions = len(torch.unique(y_region_histo))

            histo_region_hyperedges, histo_node_hyperedge_features, _ = self.histo_region_sheaf(
                x_histo, y_region_histo, batch_histo
            )

            histo_region_edge_indices, histo_region_edge_weights = get_region_graph_from_batch(
                edge_index_histo, edge_attr_histo, remapped_y_histo, batch_histo
            )

            histo_region_hyperedges, consistency_loss_histo = self.histo_mp(
                histo_region_hyperedges, histo_region_edge_indices, histo_region_edge_weights
            )
            A_histo = build_batch_adjacency(histo_region_edge_indices, histo_region_edge_weights, self.max_histo_regions)
        else:
            histo_region_hyperedges = None
            histo_node_hyperedge_features = None
            consistency_loss_histo = torch.tensor(0.0)
            actual_histo_regions = 0

        # Cross-modal processing
        if mri_data is not None and histo_data is not None:
            output = self.cross_modal_diffusion(
                x_mri=mri_region_hyperedges,
                x_histo=histo_region_hyperedges,
                A_mri=A_mri,
                A_histo=A_histo
            )
        elif mri_data is not None:
            output = self.cross_modal_diffusion(
                x_mri=mri_region_hyperedges,
                A_mri=A_mri,
                A_histo=None,
                x_histo=None,
                original_x_histo=original_histo_features
            )
        elif histo_data is not None:
            output = self.cross_modal_diffusion(
                x_mri=None,
                x_histo=histo_region_hyperedges
            )
        else:
            raise ValueError("At least one modality must be provided")

        # Extract latent embeddings and classify
        latent_nodes = output['graph_repr']
        logits = self.classifier(latent_nodes)

        # Compute additional losses
        intra_region_loss_mri = self.compute_intra_region_loss(
            mri_node_hyperedge_features, y_region_mri, batch_mri, actual_mri_regions
        ) if mri_data is not None else torch.tensor(0.0)

        intra_region_loss_histo = self.compute_intra_region_loss(
            histo_node_hyperedge_features, y_region_histo, batch_histo, actual_histo_regions
        ) if histo_data is not None else torch.tensor(0.0)

        losses = output.get('losses', {})
        
        # Normalize large losses
        normalized_losses = {}
        for name, loss in losses.items():
            if isinstance(loss, torch.Tensor):
                if name in ['match_mri', 'match_histo']:
                    normalized_losses[name] = self.normalize_loss(loss, 0.1)
                else:
                    normalized_losses[name] = loss
            else:
                normalized_losses[name] = loss

        # Weighted combination of losses
        loss_weights = {
            'consistency': 0.1,
            'diversity': 0.1,
            'reconstruction': 0.1,
            'sheaf_laplacian': 0.1
        }

        diffusion_loss = sum(
            loss_weights.get(name, 0.0) * loss
            for name, loss in normalized_losses.items()
            if isinstance(loss, torch.Tensor)
        )

        # Combined sheaf consistency loss
        sheaf_loss = (
            0.01 * intra_region_loss_mri +
            0.01 * intra_region_loss_histo +
            0.01 * diffusion_loss
        )

        return {
            'logits': logits,
            'sheaf_loss': sheaf_loss,
            'losses': losses,
            'intra_region_loss_mri': intra_region_loss_mri,
            'intra_region_loss_histo': intra_region_loss_histo
        }