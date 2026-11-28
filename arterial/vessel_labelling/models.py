#    Copyright 2022-2026 Vall d'Hebron Research Institute (VHIR) and Universitat de Barcelona (UB), Barcelona, Spain.
#    SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATv2Conv, SAGEConv
from torch_geometric.utils import scatter

class ResGAT(nn.Module):
    """
    GATv2 with a residual (root) connection in every layer: h = GATv2Conv(x) + W x.

    In the node-form (line) graph, all segments meeting at a bifurcation form a clique, so
    sibling segments (e.g. ICA and ECA) share the same neighbourhood. Plain GAT has no separate
    path for a node's own features, so siblings get almost the same representation; the residual
    term keeps them apart. Equivalent to GATv2Conv(residual=True) in PyG >= 2.6. Parameter names
    match the training implementation (EVC repository), so its state dicts load strictly.

    Parameters
    ----------
    in_channels : int
        Number of input features.
    hidden_channels : int
        Number of hidden channels.
    out_channels : int
        Number of output classes.
    num_layers : int
        Number of message-passing layers.
    dropout : float, optional
        Dropout applied after each hidden layer. The default is 0.0.
    act : callable, optional
        Activation function. The default is F.leaky_relu.
    norm : string, optional
        None or "batch_norm", applied after each hidden layer (before the activation). The
        default is None.

    """
    def __init__(self, in_channels, hidden_channels, out_channels, num_layers, dropout = 0.0, act = F.leaky_relu, norm = None):
        """
        Initializes the GATv2 and residual layers.

        """
        super().__init__()
        self.in_channels, self.hidden_channels, self.out_channels, self.num_layers = in_channels, hidden_channels, out_channels, num_layers
        self.dropout, self.act, self.norm = dropout, act, norm
        dims = [in_channels] + [hidden_channels] * (num_layers - 1) + [out_channels]
        self.convs = nn.ModuleList([GATv2Conv(dims[i], dims[i + 1]) for i in range(num_layers)])
        self.res = nn.ModuleList([nn.Linear(dims[i], dims[i + 1], bias = False) for i in range(num_layers)])
        if norm not in (None, "batch_norm"):
            raise ValueError(f"Unknown norm {norm}.")
        self.norms = None if norm is None else nn.ModuleList([nn.BatchNorm1d(hidden_channels) for _ in range(num_layers - 1)])

    def forward(self, x, edge_index, *args, return_hidden = False, **kwargs):
        """
        Computes node logits.

        Parameters
        ----------
        x : torch.Tensor
            Node features, shape (num_nodes, in_channels).
        edge_index : torch.Tensor
            Edge index, shape (2, num_edges).
        return_hidden : bool, optional
            Also return the last hidden state. The default is False.

        Returns
        -------
        x : torch.Tensor
            Node logits, shape (num_nodes, out_channels).
        hidden : torch.Tensor
            Last hidden state, shape (num_nodes, hidden_channels); only with return_hidden.

        """
        hidden = x
        for i in range(self.num_layers):
            x = self.convs[i](x, edge_index) + self.res[i](x)
            if i < self.num_layers - 1:
                if self.norms is not None:
                    x = self.norms[i](x)
                x = self.act(x)
                x = F.dropout(x, p = self.dropout, training = self.training)
                hidden = x
        return (x, hidden) if return_hidden else x

class DenseTwoLevel(nn.Module):
    """
    Two-level model of the unified labeller for dense (centerline-point) graphs, trained on segment labels:
    dense_layers GraphSAGE layers over the 2 mm point graph (local geometry), mean + max pooling of each
    segment's interior points, concatenation with the segment features, then a segment-level ResGAT on the
    segment graph (long-range topology). Takes the whole batch (DenseSegData) as input. Parameter names
    match the training implementation (EVC repository), so its state dicts load strictly.

    Parameters
    ----------
    segment_model : ResGAT
        Segment-level model.
    dense_in : int, optional
        Number of point features. The default is 8.
    dense_hidden : int, optional
        Hidden channels of the point layers. The default is 32.
    dense_layers : int, optional
        Number of GraphSAGE point layers. The default is 3.
    use_segment_features : bool, optional
        Concatenate the segment features with the pooled points. The default is True.
    dropout : float, optional
        Dropout after each point layer. The default is 0.0.
    act : callable, optional
        Activation function. The default is F.leaky_relu.

    """
    def __init__(self, segment_model, dense_in = 8, dense_hidden = 32, dense_layers = 3, use_segment_features = True, dropout = 0.0, act = F.leaky_relu):
        """
        Initializes the point layers.

        """
        super().__init__()
        self.segment_model, self.dense_layers, self.use_segment_features, self.dropout, self.act = segment_model, dense_layers, use_segment_features, dropout, act
        dims = [dense_in] + [dense_hidden] * dense_layers
        self.convs = nn.ModuleList([SAGEConv(dims[i], dims[i + 1]) for i in range(dense_layers)])
        self.norms = nn.ModuleList([nn.BatchNorm1d(dense_hidden) for _ in range(dense_layers)])

    def dense_states(self, data):
        """
        Computes the hidden states of the dense points after the GraphSAGE layers.

        Parameters
        ----------
        data : DenseSegData
            Model input.

        Returns
        -------
        h : torch.Tensor
            Point hidden states, shape (num_points, dense_hidden).

        """
        h = data.dense_x
        for i, (conv, norm) in enumerate(zip(self.convs, self.norms)):
            h_new = self.act(norm(conv(h, data.dense_edge_index)))
            h = h_new + h if i > 0 else h_new
            h = F.dropout(h, p = self.dropout, training = self.training)
        return h

    def segment_input(self, data, h):
        """
        Pools the interior points of each segment (mean and max), next to the segment features.

        Parameters
        ----------
        data : DenseSegData
            Model input.
        h : torch.Tensor
            Point hidden states.

        Returns
        -------
        z : torch.Tensor
            Segment-level input, shape (num_segments, 2 * dense_hidden [+ num_features]).

        """
        p = h[data.pool_point]
        n = data.x.size(0)
        z = [scatter(p, data.pool_seg, dim = 0, dim_size = n, reduce = "mean"), scatter(p, data.pool_seg, dim = 0, dim_size = n, reduce = "max")]
        if self.use_segment_features:
            z.append(data.x)
        return torch.cat(z, dim = 1)

    def forward(self, data):
        """
        Computes segment logits.

        Parameters
        ----------
        data : DenseSegData
            Model input.

        Returns
        -------
        logits : torch.Tensor
            Segment logits, shape (num_segments, num_classes).

        """
        return self.segment_model(self.segment_input(data, self.dense_states(data)), data.edge_index)

class DensePointTwoLevel(DenseTwoLevel):
    """
    DenseTwoLevel with a point-level output: every interior dense point is classified from its own hidden
    state and the last hidden state of its segment, refined by point_layers GraphSAGE layers along the dense
    graph, so that a label can change inside a segment (a segment that spans two vessels).

    Parameters
    ----------
    segment_model : ResGAT
        Segment-level model.
    num_classes : int
        Number of classes.
    point_layers : int, optional
        Number of GraphSAGE layers of the point head. The default is 2.
    **kwargs
        DenseTwoLevel parameters.

    """
    def __init__(self, segment_model, num_classes, point_layers = 2, **kwargs):
        """
        Initializes the point head.

        """
        super().__init__(segment_model, **kwargs)
        dense_hidden = self.convs[-1].out_channels
        dims = [dense_hidden + segment_model.hidden_channels] + [dense_hidden] * point_layers
        self.point_convs = nn.ModuleList([SAGEConv(dims[i], dims[i + 1]) for i in range(point_layers)])
        self.point_norms = nn.ModuleList([nn.BatchNorm1d(dense_hidden) for _ in range(point_layers)])
        self.point_out = nn.Linear(dims[-1], num_classes)

    def forward(self, data):
        """
        Computes segment and point logits.

        Parameters
        ----------
        data : DenseSegData
            Model input.

        Returns
        -------
        logits : torch.Tensor
            Segment logits, shape (num_segments, num_classes).
        point_logits : torch.Tensor
            Logits of the interior points data.pool_point, shape (num_interior_points, num_classes).

        """
        h = self.dense_states(data)
        logits, hidden = self.segment_model(self.segment_input(data, h), data.edge_index, return_hidden = True)
        # segment context on every interior point; junctions get the mean over their segments
        context = torch.zeros(h.size(0), hidden.size(1), device = h.device)
        context[data.pool_point] = hidden[data.pool_seg]
        junction = torch.ones(h.size(0), dtype = torch.bool, device = h.device)
        junction[data.pool_point] = False
        if junction.any():
            ei = data.dense_edge_index
            m = junction[ei[1]] & ~junction[ei[0]]
            context[junction] = scatter(context[ei[0][m]], ei[1][m], dim = 0, dim_size = h.size(0), reduce = "mean")[junction]
        q = torch.cat([h, context], dim = 1)
        for conv, norm in zip(self.point_convs, self.point_norms):
            q = self.act(norm(conv(q, data.dense_edge_index)))
            q = F.dropout(q, p = self.dropout, training = self.training)
        return logits, self.point_out(q)[data.pool_point]
