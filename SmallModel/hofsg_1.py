import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

class OpticalFlowNetwork(nn.Module):
    def __init__(self, in_channels=6, out_channels=2):
        super(OpticalFlowNetwork, self).__init__()

    def forward(self, x1, x2):
        x1_np = x1.permute(0, 2, 3, 1).cpu().numpy()
        x2_np = x2.permute(0, 2, 3, 1).cpu().numpy()

        optical_flows = []
        for img1, img2 in zip(x1_np, x2_np):
            img1_gray = cv2.cvtColor(img1, cv2.COLOR_RGB2GRAY)
            img2_gray = cv2.cvtColor(img2, cv2.COLOR_RGB2GRAY)

            lk_params = dict(winSize=(15, 15), maxLevel=2, criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 0.03))
            p0 = cv2.goodFeaturesToTrack(img1_gray, maxCorners=100, qualityLevel=0.3, minDistance=7, blockSize=7)
            p1, st, err = cv2.calcOpticalFlowPyrLK(img1_gray, img2_gray, p0, None, **lk_params)

            flow = np.zeros_like(img1_gray)
            for i, (new, old) in enumerate(zip(p1, p0)):
                a, b = new.ravel()
                c, d = old.ravel()
                flow[int(b), int(a)] = np.sqrt((a - c) ** 2 + (b - d) ** 2)

            optical_flows.append(flow)

        optical_flows = np.stack(optical_flows, axis=0)
        optical_flows = torch.from_numpy(optical_flows).unsqueeze(1).to(x1.device)

        return optical_flows

class SemanticSegmentationNetwork(nn.Module):
    def __init__(self, in_channels=3, num_classes=32):
        super(SemanticSegmentationNetwork, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, 64, kernel_size=7, stride=2, padding=3)
        self.conv2 = nn.Conv2d(64, 128, kernel_size=5, stride=2, padding=2)
        self.conv3 = nn.Conv2d(128, 256, kernel_size=5, stride=2, padding=2)
        self.conv4 = nn.Conv2d(256, 512, kernel_size=3, stride=2, padding=1)
        self.conv5 = nn.Conv2d(512, 512, kernel_size=3, stride=2, padding=1)
        self.conv6 = nn.Conv2d(512, 1024, kernel_size=3, stride=2, padding=1)
        
        self.deconv5 = nn.ConvTranspose2d(1024, 512, kernel_size=4, stride=2, padding=1)
        self.deconv4 = nn.ConvTranspose2d(1024, 512, kernel_size=4, stride=2, padding=1)
        self.deconv3 = nn.ConvTranspose2d(1024, 256, kernel_size=4, stride=2, padding=1)
        self.deconv2 = nn.ConvTranspose2d(512, 128, kernel_size=4, stride=2, padding=1)
        self.deconv1 = nn.ConvTranspose2d(256, num_classes, kernel_size=4, stride=2, padding=1)
        
    def forward(self, x):
        conv1 = F.relu(self.conv1(x))
        conv2 = F.relu(self.conv2(conv1))
        conv3 = F.relu(self.conv3(conv2))
        conv4 = F.relu(self.conv4(conv3))
        conv5 = F.relu(self.conv5(conv4))
        conv6 = F.relu(self.conv6(conv5))
        
        deconv5 = F.relu(self.deconv5(conv6))
        deconv4 = F.relu(self.deconv4(torch.cat([deconv5, conv5], dim=1)))
        deconv3 = F.relu(self.deconv3(torch.cat([deconv4, conv4], dim=1)))
        deconv2 = F.relu(self.deconv2(torch.cat([deconv3, conv3], dim=1)))
        deconv1 = self.deconv1(torch.cat([deconv2, conv2], dim=1))
        
        return F.interpolate(deconv1, size=(256, 256), mode='bilinear', align_corners=True)

class HOFSG(nn.Module):
    def __init__(self, in_channels=3, num_classes=32):
        super(HOFSG, self).__init__()
        self.optical_flow_network = OpticalFlowNetwork(in_channels=6)
        self.semantic_segmentation_network = SemanticSegmentationNetwork(in_channels=in_channels, num_classes=num_classes)
        
    def forward(self, x1, x2):
        # Compute optical flow using Lucas-Kanade method
        optical_flow = self.optical_flow_network(x1, x2)
        
        # Use one of the input images for semantic segmentation
        semantic_segmentation = self.semantic_segmentation_network(x1)
        
        return optical_flow, semantic_segmentation

if __name__ == "__main__":
    # Example usage
    model = HOFSG(in_channels=3, num_classes=32)
    input_tensor1 = torch.rand(1, 3, 256, 256)  # Batch size 1, 3 color channels, 256x256 image
    input_tensor2 = torch.rand(1, 3, 256, 256)  # Batch size 1, 3 color channels, 256x256 image
    optical_flow, semantic_segmentation = model(input_tensor1, input_tensor2)
    print(optical_flow.size())  # Should be [1, 2, 256, 256]
    print(semantic_segmentation.size())  # Should be [1, 32, 256, 256]
