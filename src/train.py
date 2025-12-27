import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, classification_report
from models.fusion_model import MultimodalDRModel
import os
import time

# --- Dataset Wrapper ---
class MultimodalDataset(Dataset):
    def __init__(self, texts, labels, image_sim_shape=(3, 224, 224)):
        self.texts = texts
        self.labels = labels
        self.image_sim_shape = image_sim_shape
        
    def __len__(self):
        return len(self.texts)
    
    def __getitem__(self, idx):
        text = self.texts[idx]
        label = int(self.labels[idx])
        image = torch.randn(*self.image_sim_shape) 
        return text, image, label

def collate_fn(batch):
    texts, images, labels = zip(*batch)
    images = torch.stack(images)
    labels = torch.tensor(labels, dtype=torch.long)
    return list(texts), images, labels

# --- Training Loop ---
def train():
    # Config
    EPOCHS = 5
    BATCH_SIZE = 16
    LR = 5e-4 # Lower LR for stability
    DATA_PATH = r"c:\Users\MITALI\OneDrive\Desktop\nlp\DR_Multimodal_System\data\clinical_reports.csv"
    TOKENIZER_PATH = r"c:\Users\MITALI\OneDrive\Desktop\nlp\DR_Multimodal_System\src\models\clinical_tokenizer.json"
    MODEL_SAVE_PATH = r"c:\Users\MITALI\OneDrive\Desktop\nlp\DR_Multimodal_System\models\dr_multimodal_model.pth"
    METRICS_PATH = r"c:\Users\MITALI\OneDrive\Desktop\nlp\DR_Multimodal_System\models\metrics.txt"
    
    if not os.path.exists(DATA_PATH):
        print("Data not found!")
        return

    # Data Loading & Splitting
    df = pd.read_csv(DATA_PATH)
    X_text = df['text'].tolist()
    y = df['label_idx'].tolist()
    
    # 80/20 Split
    X_train, X_val, y_train, y_val = train_test_split(X_text, y, test_size=0.2, random_state=42, stratify=y)
    
    train_dataset = MultimodalDataset(X_train, y_train)
    val_dataset = MultimodalDataset(X_val, y_val)
    
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate_fn)
    
    model = MultimodalDRModel(tokenizer_path=TOKENIZER_PATH)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=LR)
    
    best_val_loss = float('inf')
    
    print(f"Starting Training: {len(X_train)} Train, {len(X_val)} Val")
    
    for epoch in range(EPOCHS):
        # TRAIN
        model.train()
        train_loss = 0
        for texts, images, labels in train_loader:
            optimizer.zero_grad()
            outputs = model(texts, images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
            
        # VALIDATE
        model.eval()
        val_loss = 0
        all_preds = []
        all_labels = []
        
        with torch.no_grad():
            for texts, images, labels in val_loader:
                outputs = model(texts, images)
                loss = criterion(outputs, labels)
                val_loss += loss.item()
                
                _, preds = torch.max(outputs, 1)
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
        
        avg_train_loss = train_loss / len(train_loader)
        avg_val_loss = val_loss / len(val_loader)
        val_acc = accuracy_score(all_labels, all_preds)
        val_f1 = f1_score(all_labels, all_preds, average='weighted')
        
        print(f"Epoch {epoch+1}: Train Loss={avg_train_loss:.4f}, Val Loss={avg_val_loss:.4f}, Val Acc={val_acc:.4f}, Val F1={val_f1:.4f}")
        
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            torch.save(model.state_dict(), MODEL_SAVE_PATH)
            print("  -> Saved Best Model")
            
            # Save metrics
            with open(METRICS_PATH, "w") as f:
                f.write(f"Best Epoch: {epoch+1}\n")
                f.write(f"Accuracy: {val_acc:.4f}\n")
                f.write(f"F1 Score: {val_f1:.4f}\n")
                f.write("\nClassification Report:\n")
                f.write(classification_report(all_labels, all_preds))

if __name__ == "__main__":
    train()
