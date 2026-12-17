# From PUMA's agent/utils/ranking_losses.py (after https://github.com/adambielski/siamese-triplet/blob/master/losses.py)
import torch
import torch.nn as nn
import torch.nn.functional as F

cosine_loss = torch.nn.CosineSimilarity(dim=1)


def great_circle_distance(a, b):
    cosine = torch.clamp(cosine_loss(a, b), -0.99999, 0.99999)  # clamp necessary to avoid nans
    return torch.acos(cosine)


class TripletLoss(nn.Module):
    """Triplet loss with the squared Euclidean distance."""

    def __init__(self, margin):
        super().__init__()
        self.margin = margin

    def forward(self, anchor, positive, negative):
        distance_positive = (anchor - positive).pow(2).sum(1)
        distance_negative = (anchor - negative).pow(2).sum(1)
        return F.relu(distance_positive + self.margin - distance_negative).mean()


class TripletAngleLoss(nn.Module):
    """Triplet loss with the great-circle distance."""

    def __init__(self, margin):
        super().__init__()
        self.margin = margin

    def forward(self, anchor, positive, negative):
        distance_positive = great_circle_distance(anchor, positive)
        distance_negative = great_circle_distance(anchor, negative)
        return F.relu(distance_positive + self.margin - distance_negative).mean()
