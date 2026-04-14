"""Biomedical Imaging AI - Tumor Detection & Segmentation"""
import torch
import torch.nn as nn


class AttentionUNet(nn.Module):
    """U-Net with attention for medical image segmentation"""
    def __init__(self, in_channels=1, out_channels=1):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(in_channels, 64, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(64, out_channels, 2, stride=2),
            nn.Sigmoid()
        )
    
    def forward(self, x):
        features = self.encoder(x)
        output = self.decoder(features)
        return output


class TumorDetector:
    def __init__(self):
        self.model = AttentionUNet()
        self.criterion = nn.BCELoss()
    
    def train_step(self, images, masks):
        predictions = self.model(images)
        loss = self.criterion(predictions, masks)
        return loss
    
    def predict(self, image):
        with torch.no_grad():
            return self.model(image)


if __name__ == "__main__":
    detector = TumorDetector()
    dummy_input = torch.randn(1, 1, 256, 256)
    output = detector.predict(dummy_input)
    print(f"Segmentation shape: {output.shape}")
