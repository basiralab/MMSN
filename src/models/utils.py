import torch
import torch_scatter
from collections import defaultdict


def get_region_graph_from_batch(edge_index, edge_attr, y_region_mapped, batch):
    """
    Builds region-level graphs for a batch.
    
    Args:
        edge_index: Node-level edge index [2, num_edges_batch]
        edge_attr: Node-level edge attributes [num_edges_batch, 2]
        y_region_mapped: Mapped region labels [num_nodes_batch]
        batch: Batch index for each node [num_nodes_batch]
    
    Returns:
        region_edge_indices: List of tensors, each [2, num_region_edges]
        region_edge_weights: List of tensors, each [num_region_edges]
    """
    batch_size = len(torch.unique(batch))
    region_edge_indices = []
    region_edge_weights = []
    
    for batch_idx in range(batch_size):
        # Get nodes for this graph
        node_mask = (batch == batch_idx)
        node_indices = torch.where(node_mask)[0]
        
        # Filter edges that belong to this graph
        graph_edge_mask = torch.isin(edge_index[0], node_indices) & torch.isin(edge_index[1], node_indices)
        graph_edge_index = edge_index[:, graph_edge_mask]
        graph_edge_attr = edge_attr[graph_edge_mask]
        
        if graph_edge_index.size(1) == 0:
            region_edge_indices.append(torch.empty(2, 0, dtype=torch.long, device=edge_index.device))
            region_edge_weights.append(torch.empty(0, dtype=torch.float, device=edge_index.device))
            continue
        
        # Create mapping from global to local node indices
        mapping = {orig_idx.item(): rel_idx for rel_idx, orig_idx in enumerate(node_indices)}
        graph_edge_index_relative = torch.tensor([
            [mapping[u], mapping[v]] for u, v in graph_edge_index.T.tolist()
        ], dtype=torch.long, device=graph_edge_index.device).T
        
        graph_y_region_mapped = y_region_mapped[node_mask]
        
        # Use edge_attr[:, 1] == 0 to identify cross-region edges
        cross_region_mask = (graph_edge_attr[:, 1] == 0)
        cross_region_edges_relative = graph_edge_index_relative[:, cross_region_mask]
        
        if cross_region_edges_relative.size(1) == 0:
            region_edge_indices.append(torch.empty(2, 0, dtype=torch.long, device=edge_index.device))
            region_edge_weights.append(torch.empty(0, dtype=torch.float, device=edge_index.device))
            continue
        
        # Count connections between region pairs
        region_pair_counts = defaultdict(int)
        for u_rel, v_rel in cross_region_edges_relative.T.tolist():
            r_i = graph_y_region_mapped[u_rel].item()
            r_j = graph_y_region_mapped[v_rel].item()
            key = tuple(sorted((r_i, r_j)))
            region_pair_counts[key] += 1
        
        if region_pair_counts:
            region_edges = list(region_pair_counts.keys())
            region_weights = list(region_pair_counts.values())
            
            region_edge_index = torch.tensor(region_edges, dtype=torch.long, device=edge_index.device).T
            region_edge_weight = torch.tensor(region_weights, dtype=torch.float, device=edge_index.device)
        else:
            region_edge_index = torch.empty(2, 0, dtype=torch.long, device=edge_index.device)
            region_edge_weight = torch.empty(0, dtype=torch.float, device=edge_index.device)
        
        region_edge_indices.append(region_edge_index)
        region_edge_weights.append(region_edge_weight)
    
    return region_edge_indices, region_edge_weights


def build_batch_adjacency(edge_index_list, edge_weight_list, num_nodes):
    """
    Builds batch adjacency matrices from edge lists.
    
    Args:
        edge_index_list: List of tensors, each [2, E_i]
        edge_weight_list: List of tensors, each [E_i]
        num_nodes: Number of nodes per graph
    
    Returns:
        A: Tensor [B, num_nodes, num_nodes] batch adjacency matrices
    """
    B = len(edge_index_list)
    device = edge_weight_list[0].device if edge_weight_list else torch.device('cpu')
    A = torch.zeros(B, num_nodes, num_nodes, device=device)
    
    for b in range(B):
        if edge_index_list[b].size(1) > 0:
            edge_index = edge_index_list[b]
            edge_weight = edge_weight_list[b]
            
            # Scatter edge weights into adjacency matrix
            A[b].index_put_((edge_index[0], edge_index[1]), edge_weight)
            
            # Make symmetric for undirected graphs
            A[b] = A[b] + A[b].T
    
    return A