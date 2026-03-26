import torch
import torch.nn as nn
import torch.nn.functional as F

class ConvBlock(nn.Module):
    """A simple convolutional block with Conv, BatchNorm, ReLU."""
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1):
        super(ConvBlock, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding)
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        print(f"ConvBlock input shape: {x.shape}")
        x = self.conv(x)
        print(f"ConvBlock after conv shape: {x.shape}")
        x = self.bn(x)
        x = self.relu(x)
        return x

class AttentionBlock(nn.Module):
    """A more memory-efficient attention block with spatial downsampling."""
    def __init__(self, in_channels, reduction_ratio=8):
        super(AttentionBlock, self).__init__()
        self.reduction_ratio = reduction_ratio
        self.query_conv = nn.Conv2d(in_channels, in_channels // 8, kernel_size=1)
        self.key_conv = nn.Conv2d(in_channels, in_channels // 8, kernel_size=1)
        self.value_conv = nn.Conv2d(in_channels, in_channels, kernel_size=1)
        self.gamma = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        print(f"AttentionBlock input shape: {x.shape}")
        batch_size, C, width, height = x.size()
        
        # Downsample the input for attention computation
        reduced_width, reduced_height = width // self.reduction_ratio, height // self.reduction_ratio
        x_downsampled = F.interpolate(x, size=(reduced_width, reduced_height), mode='bilinear', align_corners=True)
        
        query = self.query_conv(x_downsampled).view(batch_size, -1, reduced_width * reduced_height).permute(0, 2, 1)  # B x (W*H) x C
        key = self.key_conv(x_downsampled).view(batch_size, -1, reduced_width * reduced_height)  # B x C x (W*H)
        print(f"query shape: {query.shape}, key shape: {key.shape}")
        attention = torch.bmm(query, key)  # B x (W*H) x (W*H)
        attention = F.softmax(attention, dim=-1)
        value = self.value_conv(x_downsampled).view(batch_size, -1, reduced_width * reduced_height)  # B x C x (W*H)
        out = torch.bmm(value, attention.permute(0, 2, 1))  # B x C x (W*H)
        
        # Upsample the output to match the original input size
        out = out.view(batch_size, C, reduced_width, reduced_height)
        out = F.interpolate(out, size=(width, height), mode='bilinear', align_corners=True)
        
        out = self.gamma * out + x
        return out

class SEAT(nn.Module):
    def __init__(self, num_classes=32, in_channels=35):  # Updated to match combined channels
        super(SEAT, self).__init__()
        self.conv1 = ConvBlock(in_channels, 64)
        self.conv2 = ConvBlock(64, 128)
        self.conv3 = ConvBlock(128, 256)
        self.attention = AttentionBlock(256, reduction_ratio=4)  # Use modified AttentionBlock with downsampling
        self.conv4 = ConvBlock(256, 128)
        self.conv5 = ConvBlock(128, 64)
        self.conv6 = nn.Conv2d(64, num_classes, kernel_size=1)

    def forward(self, semantic_labels, initial_states):
        x = torch.cat((semantic_labels, initial_states), dim=1)
        print(f"Concatenated input shape: {x.shape}")
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x = self.attention(x)
        x = self.conv4(x)
        x = self.conv5(x)
        out = self.conv6(x)
        return out


if __name__ == "__main__":
    # Example usage
    model = SEAT(num_classes=32, in_channels=35)  # Updated to match combined channels
    semantic_labels = torch.rand(1, 32, 256, 256)  # Batch size 1, 32 semantic label channels, 256x256 image
    initial_states = torch.rand(1, 3, 256, 256)  # Batch size 1, 3 initial state channels, 256x256 image
    output = model(semantic_labels, initial_states)
    print(output.size())  # Should be [1, 32, 256, 256]
