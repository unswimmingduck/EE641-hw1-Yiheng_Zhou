import torch
import torch.nn as nn
from typing import List


def _conv_bn_relu(cin, cout, k=3, s=1, p=1):
    return nn.Sequential(
        nn.Conv2d(cin, cout, k, s, p, bias=False),
        nn.BatchNorm2d(cout),
        nn.ReLU(inplace=True),
    )


class DetectionHead(nn.Module):
    def __init__(self, c_in: int, num_anchors: int, num_classes: int):
        super().__init__()
        self.conv3 = _conv_bn_relu(c_in, c_in, k=3, s=1, p=1)
        self.pred = nn.Conv2d(c_in, num_anchors * (5 + num_classes), kernel_size=1)
        self.num_anchors = num_anchors
        self.num_classes = num_classes

    def forward(self, x):
        x = self.conv3(x)
        x = self.pred(x)  
        return x


class MultiScaleDetector(nn.Module):
    def __init__(self, num_classes: int = 3, num_anchors: int = 3):
        super().__init__()
        self.num_classes = num_classes
        self.num_anchors = num_anchors
        self.stem = nn.Sequential(
            _conv_bn_relu(3, 32, k=3, s=1, p=1),
            _conv_bn_relu(32, 64, k=3, s=2, p=1),  # 224->112
        )
        self.block2 = nn.Sequential(
            _conv_bn_relu(64, 128, k=3, s=2, p=1),  # 112->56 (Scale 1)
        )
        self.block3 = nn.Sequential(
            _conv_bn_relu(128, 256, k=3, s=2, p=1),  # 56->28 (Scale 2)
        )
        self.block4 = nn.Sequential(
            _conv_bn_relu(256, 512, k=3, s=2, p=1),  # 28->14 (Scale 3)
        )
        self.head1 = DetectionHead(128, num_anchors, num_classes)
        self.head2 = DetectionHead(256, num_anchors, num_classes)
        self.head3 = DetectionHead(512, num_anchors, num_classes)

    def forward(self, x) -> List[torch.Tensor]:
        x = self.stem(x)
        f1 = self.block2(x)   
        f2 = self.block3(f1)  
        f3 = self.block4(f2)  
        p1 = self.head1(f1)
        p2 = self.head2(f2)
        p3 = self.head3(f3)
        return [p1, p2, p3]
