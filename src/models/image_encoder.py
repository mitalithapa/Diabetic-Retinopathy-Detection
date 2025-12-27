import torch
import torch.nn as nn
from torchvision import models

class ClinicalImageEncoder(nn.Module):
    def __init__(self, pretrained=True):
        super(ClinicalImageEncoder, self).__init__()
        
        # Use MobileNetV3 Small for CPU efficiency
        # In a real scenario without internet, we might need a blank model, 
        # but 'pretrained=True' is standard for these projects. 
        # If it fails due to no internet, we can set pretrained=False.
        try:
            weights = models.MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
            self.model = models.mobilenet_v3_small(weights=weights)
        except Exception:
            # Fallback for older torch versions or connection issues
            self.model = models.mobilenet_v3_small(pretrained=pretrained)
            
        # Freeze weights purely for academic demo (simulating "transfer learning")
        for param in self.model.parameters():
            param.requires_grad = False
            
        # Replace classifier to return embeddings instead of logits
        # MobileNetV3 classifier: Linear -> Hardswish -> Dropout -> Linear
        # We just want the features. 
        # The 'classifier' part is:
        # (0): Linear(in_features=576, out_features=1024, bias=True)
        # (1): Hardswish()
        # (2): Dropout(p=0.2, inplace=True)
        # (3): Linear(in_features=1024, out_features=1000, bias=True)
        
        # We will strip the last layer to get a 1024-dim embedding
        # Or better, just use the backbone directly? 
        # Let's keep it simple: Use the full model but chop the last Linear.
        
        self.feature_extractor = nn.Sequential(
            *list(self.model.classifier.children())[:-1] 
        )
        # The input to classifier is 576 dim (avg pooled). 
        # The output of feature_extractor (up to dropout) is 1024.
        
    def forward(self, x):
        # MobileNetV3 Forward: features -> avgpool -> classifier
        x = self.model.features(x)
        x = self.model.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.feature_extractor(x)
        return x # (Batch, 1024)

if __name__ == "__main__":
    # Test
    try:
        model = ClinicalImageEncoder(pretrained=False) # False to avoid download in test
        dummy_img = torch.randn(2, 3, 224, 224)
        out = model(dummy_img)
        print("Image Embedding Shape:", out.shape) # Should be (2, 1024)
    except Exception as e:
        print(f"Error: {e}")
