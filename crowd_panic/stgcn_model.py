# -*- coding: utf-8 -*-
"""Compact ST-GCN for COCO-17 skeleton sequences (walk vs run)."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

# COCO-17 bone connections (child, parent) plus implicit hip/shoulder links.
COCO_EDGES = [
    (1, 0), (2, 0), (3, 1), (4, 2),
    (5, 0), (6, 0), (7, 5), (8, 6), (9, 7), (10, 8),
    (11, 5), (12, 6), (13, 11), (14, 12), (15, 13), (16, 14),
    (6, 5), (12, 11),
]
NUM_NODES = 17


def build_adjacency(strategy="spatial"):
    """Normalized adjacency with self-links and a simple spatial partition."""
    hops = torch.zeros(NUM_NODES, NUM_NODES)
    hops.fill_(99)
    for i in range(NUM_NODES):
        hops[i, i] = 0
    for a, b in COCO_EDGES:
        hops[a, b] = 1
        hops[b, a] = 1
    # Floyd for 2-hop (enough for this skeleton)
    for k in range(NUM_NODES):
        hops = torch.minimum(hops, hops[:, k:k+1] + hops[k:k+1, :])
    # roots: mid-hip (avg of 11,12) approximated as nodes 11/12, mid-shoulder 5/6, nose 0
    center = {0, 5, 6, 11, 12}
    # 3 partitions: self, centripetal, centrifugal, stacked as (3, V, V)
    A = torch.zeros(3, NUM_NODES, NUM_NODES)
    for i in range(NUM_NODES):
        for j in range(NUM_NODES):
            if hops[i, j] > 1:
                continue
            if i == j:
                A[0, i, j] = 1
            elif i in center and j not in center:
                A[1, i, j] = 1
            elif j in center and i not in center:
                A[2, i, j] = 1
            else:
                A[1, i, j] = 0.5
                A[2, i, j] = 0.5
    # degree-normalize each partition
    for p in range(3):
        d = A[p].sum(dim=1, keepdim=True).clamp(min=1.0)
        A[p] = A[p] / d
    return A


class STGCNBlock(nn.Module):
    def __init__(self, in_channels, out_channels, A, stride=1, residual=True, dropout=0.1):
        super().__init__()
        self.register_buffer("A_base", A)
        self.PA = nn.Parameter(torch.zeros_like(A))
        self.conv_g = nn.Conv2d(in_channels, out_channels * A.size(0), kernel_size=1)
        self.conv_t = nn.Conv2d(
            out_channels, out_channels,
            kernel_size=(9, 1), stride=(stride, 1), padding=(4, 0),
        )
        self.bn = nn.BatchNorm2d(out_channels)
        self.drop = nn.Dropout(dropout)
        self.relu = nn.ReLU(inplace=True)
        if not residual:
            self.residual = lambda x: 0
        elif in_channels == out_channels and stride == 1:
            self.residual = lambda x: x
        else:
            self.residual = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=(stride, 1)),
                nn.BatchNorm2d(out_channels),
            )

    def forward(self, x):
        # x: (N, C, T, V)
        A = self.A_base + self.PA
        n, c, t, v = x.shape
        y = self.conv_g(x)  # (N, out*K, T, V)
        y = y.view(n, A.size(0), -1, t, v)
        # spatial aggregate
        y = torch.einsum("nkctv,kvw->nctw", y, A)
        y = self.conv_t(y)
        y = self.bn(y)
        y = self.drop(y)
        return self.relu(y + self.residual(x))


class STGCN(nn.Module):
    def __init__(self, in_channels=3, num_classes=2, dropout=0.3):
        super().__init__()
        A = build_adjacency()
        self.data_bn = nn.BatchNorm1d(in_channels * NUM_NODES)
        self.layers = nn.Sequential(
            STGCNBlock(in_channels, 64, A, residual=False, dropout=0.1),
            STGCNBlock(64, 64, A, dropout=0.1),
            STGCNBlock(64, 64, A, dropout=0.1),
            STGCNBlock(64, 128, A, stride=2, dropout=0.2),
            STGCNBlock(128, 128, A, dropout=0.2),
            STGCNBlock(128, 256, A, stride=2, dropout=dropout),
            STGCNBlock(256, 256, A, dropout=dropout),
        )
        self.fc = nn.Linear(256, num_classes)

    def forward(self, x):
        # x: (N, C, T, V)
        n, c, t, v = x.shape
        x = x.permute(0, 3, 1, 2).contiguous().view(n, v * c, t)
        x = self.data_bn(x)
        x = x.view(n, v, c, t).permute(0, 2, 3, 1).contiguous()
        x = self.layers(x)
        x = x.mean(dim=(2, 3))
        return self.fc(x)
