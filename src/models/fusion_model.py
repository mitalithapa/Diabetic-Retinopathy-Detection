import torch
import torch.nn as nn
from .text_encoder import ClinicalTextEncoder
from .image_encoder import ClinicalImageEncoder

class MultimodalDRModel(nn.Module):
    def __init__(self, tokenizer_path, num_classes=5):
        super(MultimodalDRModel, self).__init__()
        
        # Encoders
        self.text_encoder = ClinicalTextEncoder(tokenizer_path, embedding_dim=64, hidden_dim=64)
        self.image_encoder = ClinicalImageEncoder(pretrained=True) 
        
        # Fusion Dimensions
        # Text output: 32 (from the Linear layer in TextEncoder) -> Wait, let's check text_encoder.py
        # TextEncoder.fc outputs 32. 
        # ImageEncoder outputs 1024.
        
        self.fusion_dim = 32 + 1024
        
        # Classifier
        self.classifier = nn.Sequential(
            nn.Linear(self.fusion_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, num_classes)
        )
        
    def forward(self, text_input, image_input):
        # Get Embeddings
        text_emb = self.text_encoder(text_input)      # (Batch, 32)
        image_emb = self.image_encoder(image_input)   # (Batch, 1024)
        
        # Fusion (Late Fusion / Concatenation)
        fused = torch.cat((text_emb, image_emb), dim=1) # (Batch, 1056)
        
        # Classification
        logits = self.classifier(fused)
        return logits

# Note: In a real training script, image_input would be loaded from disk. 
# Here we will simulate it with tensors.
