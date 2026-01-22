import json
import torch.nn as nn
from torchvision import models
from torch.utils.data import Dataset
from PIL import Image


#--space to add other model helpers and custom dataset helper functions--

# VGG16 model for binary classification
class VGG16_BinaryClassifier(nn.Module):
    def __init__(self, pretrained=True):
        super(VGG16_BinaryClassifier, self).__init__()
        # Load VGG16 model
        self.vgg = models.vgg16(weights=models.VGG16_Weights.DEFAULT if pretrained else None)
        self.vgg.classifier[6] = nn.Sequential(
            nn.Linear(self.vgg.classifier[6].in_features, 1),
            nn.Sigmoid()
        )
        self.vgg.avgpool = nn.AdaptiveAvgPool2d((7, 7))

    def forward(self, x):
        return self.vgg(x)

# VGG11 model for binary classification
class VGG11_BinaryClassifier(nn.Module):
    def __init__(self, pretrained=True):
        super(VGG11_BinaryClassifier, self).__init__()
        # Load VGG11 model
        self.vgg = models.vgg11(weights=models.VGG11_Weights.DEFAULT if pretrained else None)
        self.vgg.classifier[6] = nn.Sequential(
            nn.Linear(self.vgg.classifier[6].in_features, 1),
            nn.Sigmoid()
        )
        self.vgg.avgpool = nn.AdaptiveAvgPool2d((7, 7))

    def forward(self, x):
        return self.vgg(x)

# ResNet50 model for binary classification
class ResNet50_BinaryClassifier(nn.Module):
    def __init__(self, pretrained=True):
        super(ResNet50_BinaryClassifier, self).__init__()
        # Load ResNet50 model
        self.resnet = models.resnet50(weights=models.ResNet50_Weights.DEFAULT if pretrained else None)
        self.resnet.avgpool = nn.AdaptiveAvgPool2d((1, 1)) 
        self.resnet.fc = nn.Sequential(
            nn.Linear(self.resnet.fc.in_features, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        return self.resnet(x)


# ResNet18 model for binary classification
class ResNet18_BinaryClassifier(nn.Module):
    def __init__(self, pretrained=True):
        super(ResNet18_BinaryClassifier, self).__init__()
        # Load ResNet18 model
        self.resnet = models.resnet18(weights=models.ResNet18_Weights.DEFAULT if pretrained else None)
        self.resnet.avgpool = nn.AdaptiveAvgPool2d((1, 1))  
        self.resnet.fc = nn.Sequential(
            nn.Linear(self.resnet.fc.in_features, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        return self.resnet(x)


# ConvNeXt-Tiny model for binary classification
class ConvNextTiny_BinaryClassifier(nn.Module):
    def __init__(self, pretrained=True):
        super(ConvNextTiny_BinaryClassifier, self).__init__()
        # Load ConvNeXt-Tiny model
        self.convnext = models.convnext_tiny(weights=models.ConvNeXt_Tiny_Weights.DEFAULT if pretrained else None)
        self.convnext.classifier[2] = nn.Sequential(
            nn.Linear(self.convnext.classifier[2].in_features, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        return self.convnext(x)


