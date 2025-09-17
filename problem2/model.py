import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBlock(nn.Module):
    def __init__(self, c_in, c_out):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(c_in, c_out, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(c_out),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = ConvBlock(1, 32)
        self.conv2 = ConvBlock(32, 64)
        self.conv3 = ConvBlock(64, 128)
        self.conv4 = ConvBlock(128, 256)
        self.pool = nn.MaxPool2d(2, 2)

    def forward(self, x):
        x1 = self.conv1(x)  # [B,32,128,128]
        p1 = self.pool(x1)  # [B,32,64,64]
        x2 = self.conv2(p1) # [B,64,64,64]
        p2 = self.pool(x2)  # [B,64,32,32]
        x3 = self.conv3(p2) # [B,128,32,32]
        p3 = self.pool(x3)  # [B,128,16,16]
        x4 = self.conv4(p3) # [B,256,16,16]
        p4 = self.pool(x4)  # [B,256,8,8]
        return x1, x2, x3, x4, p4



class HeatmapNet(nn.Module):
    def __init__(self, num_keypoints: int = 5, use_skip: bool = True):
        super().__init__()
        self.num_keypoints = num_keypoints
        self.encoder = Encoder()
        self.use_skip = use_skip

        self.deconv4 = nn.Sequential(
            nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
        )
        self.conv_up3 = ConvBlock(128 + (256 if use_skip else 0), 128)

        self.deconv3 = nn.Sequential(
            nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
        )
        self.conv_up2 = ConvBlock(64 + (128 if use_skip else 0), 64)

        self.deconv2 = nn.Sequential(
            nn.ConvTranspose2d(64, 32, kernel_size=2, stride=2),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        )
        self.conv_up1 = ConvBlock(32 + (64 if use_skip else 0), 32)

        self.final = nn.Conv2d(32, num_keypoints, kernel_size=1)

    def forward(self, x):
        x1, x2, x3, x4, p4 = self.encoder(x)  

        y = self.deconv4(p4)  
        if self.use_skip:
            y = torch.cat([y, x4], dim=1)  
        y = self.conv_up3(y)  

        y = self.deconv3(y)   
        if self.use_skip:
            y = torch.cat([y, x3], dim=1)  
        y = self.conv_up2(y)  

        y = self.deconv2(y)   
        if self.use_skip:
            y = torch.cat([y, x2], dim=1)  
        y = self.conv_up1(y)  

        out = self.final(y)   
        return out
class RegressionNet(nn.Module):
    def __init__(self, num_keypoints: int = 5):
        super().__init__()
        self.num_keypoints = num_keypoints
        self.encoder = Encoder()
        self.gap = nn.AdaptiveAvgPool2d((1, 1))

        self.fc1 = nn.Linear(256, 128)
        self.drop1 = nn.Dropout(p=0.5)
        self.fc2 = nn.Linear(128, 64)
        self.drop2 = nn.Dropout(p=0.5)
        self.fc3 = nn.Linear(64, num_keypoints * 2)
        self.act = nn.Sigmoid()

    def forward(self, x):
        _, _, _, x4, p4 = self.encoder(x)  
        g = self.gap(p4).flatten(1)         
        g = F.relu(self.fc1(g))
        g = self.drop1(g)
        g = F.relu(self.fc2(g))
        g = self.drop2(g)
        g = self.fc3(g)                    
        out = self.act(g)                 
        return out