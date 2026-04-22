import torch
import torch.nn as nn
import torch.nn.functional as F
from models.snn_layers import LIFLayer


# ============================================================
# KNN
# ============================================================

def knn(x, k):

    inner = -2 * torch.matmul(x.transpose(2,1), x)
    xx = torch.sum(x**2, dim=1, keepdim=True)

    pairwise = -xx - inner - xx.transpose(2,1)

    idx = pairwise.topk(k=k, dim=-1)[1]

    return idx


# ============================================================
# Edge feature construction
# ============================================================

def get_graph_feature(x, k=10):

    B, C, N = x.shape

    idx = knn(x, k)

    device = x.device

    idx_base = torch.arange(0, B, device=device).view(-1,1,1)*N

    idx = idx + idx_base
    idx = idx.view(-1)

    x = x.transpose(2,1).contiguous()

    feature = x.view(B*N, -1)[idx, :]
    feature = feature.view(B, N, k, C)

    x = x.view(B, N, 1, C).repeat(1,1,k,1)

    feature = torch.cat((feature-x, x), dim=3)

    return feature.permute(0,3,1,2).contiguous()


# ============================================================
# ANN EdgeConv block
# ============================================================

class EdgeConv(nn.Module):

    def __init__(self, in_channels, out_channels):

        super().__init__()

        self.conv = nn.Sequential(
            nn.Conv2d(in_channels*2, out_channels, 1),
            nn.BatchNorm2d(out_channels),
            nn.LeakyReLU(negative_slope=0.2)
        )

    def forward(self, x, k):
        feature = get_graph_feature(x, k)

        feature = self.conv(feature)

        x = feature.max(dim=-1)[0]

        del feature

        return x


# ============================================================
# SNN EdgeConv
# ============================================================

class SNN_EdgeConv(nn.Module):

    def __init__(self, in_channels, out_channels, lif=LIFLayer):

        super().__init__()

        self.conv = nn.Conv2d(in_channels*2, out_channels, 1)
        self.bn = nn.BatchNorm2d(out_channels)

        self.lif = lif(out_channels)

    def reset_state(self, batch_size, device=None, collect_spikes=False):

        self.lif.reset_state(batch_size, device, collect_spikes)

    def forward(self, x, k, collect_spikes=False):

        feature = get_graph_feature(x, k)

        feature = self.conv(feature)
        feature = self.bn(feature)

        feature, _ = self.lif(feature, collect_spikes)

        x = feature.max(dim=-1)[0]

        del feature

        return x


# ============================================================
# Reset helper
# ============================================================

def reset_snn_states(module, batch_size, device, collect_spikes=False):

    for m in module.modules():
        if hasattr(m, "reset_state") and m is not module:
            # Check if reset_state accepts collect_spikes
            import inspect
            sig = inspect.signature(m.reset_state)
            if 'collect_spikes' in sig.parameters:
                m.reset_state(batch_size, device, collect_spikes=collect_spikes)
            else:
                m.reset_state(batch_size, device)


# ============================================================
# ORIGINAL DGCNN (ANN)
# ============================================================

class DGCNN_ANN(nn.Module):

    def __init__(self, num_classes=40, k=20):

        super().__init__()

        self.k = k

        self.ec1 = EdgeConv(3,64)
        self.ec2 = EdgeConv(64,64)
        self.ec3 = EdgeConv(64,128)
        self.ec4 = EdgeConv(128,256)

        self.conv = nn.Sequential(
            nn.Conv1d(512,1024,1),
            nn.BatchNorm1d(1024),
            nn.LeakyReLU(0.2)
        )

        self.classifier = nn.Sequential(
            nn.Linear(1024*2,512),
            nn.BatchNorm1d(512),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.5),

            nn.Linear(512,256),
            nn.BatchNorm1d(256),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.5),

            nn.Linear(256,num_classes)
        )

    def forward(self, pts):

        x = pts.permute(0,2,1)

        x1 = self.ec1(x,self.k)
        x2 = self.ec2(x1,self.k)
        x3 = self.ec3(x2,self.k)
        x4 = self.ec4(x3,self.k)

        x = torch.cat((x1,x2,x3,x4), dim=1)

        x = self.conv(x)

        x1 = F.adaptive_max_pool1d(x,1).view(x.size(0),-1)
        x2 = F.adaptive_avg_pool1d(x,1).view(x.size(0),-1)

        x = torch.cat((x1,x2),1)

        return self.classifier(x)

    def forward_step(self, pts):
        return self.forward(pts)

    def forward_full(self, pts):
        return self.forward(pts)


# ============================================================
# SNN BASE
# ============================================================

class DGCNN_SNN_Base(nn.Module):

    def reset_state(self, batch_size, device, collect_spikes=False):

        reset_snn_states(self, batch_size, device, collect_spikes=collect_spikes)
        if hasattr(self, 'fc'):
            num_classes = self.fc.out_features
            self.accum_logits = torch.zeros(batch_size, num_classes, device=device)
        else:
            self.accum_logits = None

    def forward_full(self, pts, collect_spikes=False):

        B = pts.size(0)

        self.reset_state(B, pts.device, collect_spikes=collect_spikes)

        return self.forward(pts, collect_spikes=collect_spikes)

    def forward_step(self, pts, collect_spikes=False):
        logits = self.forward(pts, collect_spikes=collect_spikes)
        if getattr(self, 'accum_logits', None) is not None:
            self.accum_logits = self.accum_logits + logits
            return self.accum_logits
        return logits


# ============================================================
# SNN SMALL
# ============================================================

class DGCNN_SNN_Small(DGCNN_SNN_Base):

    def __init__(self, num_classes=40, k=10, lif=LIFLayer):

        super().__init__()

        self.k = k

        self.ec1 = SNN_EdgeConv(3,32,lif)
        self.ec2 = SNN_EdgeConv(32,32,lif)
        self.ec3 = SNN_EdgeConv(32,64,lif)
        self.ec4 = SNN_EdgeConv(64,128,lif)

        self.conv = nn.Conv1d(256,512,1)

        self.lif = lif(512)

        self.fc = nn.Linear(512*2, num_classes)

    def forward(self, pts, collect_spikes=False):

        x = pts.permute(0,2,1)

        x1 = self.ec1(x,self.k, collect_spikes=collect_spikes)
        x2 = self.ec2(x1,self.k, collect_spikes=collect_spikes)
        x3 = self.ec3(x2,self.k, collect_spikes=collect_spikes)
        x4 = self.ec4(x3,self.k, collect_spikes=collect_spikes)

        x = torch.cat((x1,x2,x3,x4), dim=1)

        x = self.conv(x)

        x,_ = self.lif(x, collect_spikes=collect_spikes)

        x1 = F.adaptive_max_pool1d(x,1).view(x.size(0),-1)
        x2 = F.adaptive_avg_pool1d(x,1).view(x.size(0),-1)

        x = torch.cat((x1,x2),1)

        return self.fc(x)


# ============================================================
# SNN MEDIUM (same size as ANN)
# ============================================================

class DGCNN_SNN_Medium(DGCNN_SNN_Base):

    def __init__(self, num_classes=40, k=10, lif=LIFLayer):

        super().__init__()

        self.k = k

        self.ec1 = SNN_EdgeConv(3,64,lif)
        self.ec2 = SNN_EdgeConv(64,64,lif)
        self.ec3 = SNN_EdgeConv(64,128,lif)
        self.ec4 = SNN_EdgeConv(128,256,lif)

        self.conv = nn.Conv1d(512,1024,1)

        self.lif = lif(1024)

        self.fc = nn.Linear(1024*2, num_classes)

    def forward(self, pts, collect_spikes=False):

        x = pts.permute(0,2,1)

        x1 = self.ec1(x,self.k, collect_spikes=collect_spikes)
        x2 = self.ec2(x1,self.k, collect_spikes=collect_spikes)
        x3 = self.ec3(x2,self.k, collect_spikes=collect_spikes)
        x4 = self.ec4(x3,self.k, collect_spikes=collect_spikes)

        x = torch.cat((x1,x2,x3,x4), dim=1)

        x = self.conv(x)

        x,_ = self.lif(x, collect_spikes=collect_spikes)

        x1 = F.adaptive_max_pool1d(x,1).view(x.size(0),-1)
        x2 = F.adaptive_avg_pool1d(x,1).view(x.size(0),-1)

        x = torch.cat((x1,x2),1)

        return self.fc(x)


# ============================================================
# SNN LARGE
# ============================================================

class DGCNN_SNN_Large(DGCNN_SNN_Base):

    def __init__(self, num_classes=40, k=10, lif=LIFLayer):

        super().__init__()

        self.k = k

        self.ec1 = SNN_EdgeConv(3,96,lif)
        self.ec2 = SNN_EdgeConv(96,96,lif)
        self.ec3 = SNN_EdgeConv(96,192,lif)
        self.ec4 = SNN_EdgeConv(192,384,lif)

        self.conv = nn.Conv1d(768,1536,1)

        self.lif = lif(1536)

        self.fc = nn.Linear(1536*2, num_classes)

    def forward(self, pts, collect_spikes=False):

        x = pts.permute(0,2,1)

        x1 = self.ec1(x,self.k, collect_spikes=collect_spikes)
        x2 = self.ec2(x1,self.k, collect_spikes=collect_spikes)
        x3 = self.ec3(x2,self.k, collect_spikes=collect_spikes)
        x4 = self.ec4(x3,self.k, collect_spikes=collect_spikes)

        x = torch.cat((x1,x2,x3,x4), dim=1)

        x = self.conv(x)

        x,_ = self.lif(x, collect_spikes=collect_spikes)

        x1 = F.adaptive_max_pool1d(x,1).view(x.size(0),-1)
        x2 = F.adaptive_avg_pool1d(x,1).view(x.size(0),-1)

        x = torch.cat((x1,x2),1)

        return self.fc(x)