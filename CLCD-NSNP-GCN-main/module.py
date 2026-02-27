import torch
import torch.nn as nn
from torch.nn import Parameter
import torch.nn.functional as F

class GraphConvLayer(nn.Module):
    def __init__(self, in_features, out_features):
        super(GraphConvLayer, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.act = nn.Tanh()
        self.weight = Parameter(torch.FloatTensor(out_features, in_features))
        torch.nn.init.xavier_uniform_(self.weight)

    def forward(self, features, adj, active=False):
        # 聚合邻居信息 (Aggregation)
        ax = torch.mm(adj, features)
        if active:
            ax = self.act(ax)
        # 线性变换 (Transformation)
        output = F.linear(ax, self.weight)
        return output

class NSNPGCN(nn.Module):
    def __init__(self, n_input, hidden_dim1, hidden_dim2, z_dim, n_clusters):
        super(NSNPGCN, self).__init__()
        self.gc1 = GraphConvLayer(n_input, hidden_dim1)
        self.gc2 = GraphConvLayer(hidden_dim1, hidden_dim2)
        self.gc3 = GraphConvLayer(hidden_dim2, z_dim)
        self.clu = nn.Sequential(
            nn.LeakyReLU(),
            nn.Linear(z_dim, n_clusters),
            nn.Softmax(dim=1)
        )

    def forward(self, x, adj):
        h_1 = self.gc1(x, adj, active=True)
        h_2 = self.gc2(h_1, adj, active=True)
        h_out = self.gc3(h_2, adj, active=True)
        c_out = self.clu(h_out)
        return h_out, c_out