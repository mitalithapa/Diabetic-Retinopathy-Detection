import torch
from models.fusion_model import MultimodalDRModel
from tokenizers import Tokenizer
import os

# --- Config ---
TOKENIZER_PATH = r"c:\Users\MITALI\OneDrive\Desktop\nlp\DR_Multimodal_System\src\models\clinical_tokenizer.json"
MODEL_PATH = r"c:\Users\MITALI\OneDrive\Desktop\nlp\DR_Multimodal_System\models\dr_multimodal_model.pth"
CLASSES = ["No DR", "Mild", "Moderate", "Severe", "Proliferative"]

def predict(text_input):
    print(f"\n--- Predicting for Input: ---\n'{text_input}'")
    
    # 1. Load Model
    if not os.path.exists(MODEL_PATH):
        print("Model not found. Please run train.py first.")
        return

    model = MultimodalDRModel(tokenizer_path=TOKENIZER_PATH)
    model.load_state_dict(torch.load(MODEL_PATH))
    model.eval()
    
    # 2. Prepare Data
    # Text
    # Note: TextEncoder expects a list of strings
    
    # Image (Dummy)
    # In a real app, you would load an image here.
    image_input = torch.randn(1, 3, 224, 224)
    
    # 3. Predict
    with torch.no_grad():
        logits = model([text_input], image_input)
        probs = torch.softmax(logits, dim=1)
        pred_idx = torch.argmax(probs, dim=1).item()
        
    print(f"Prediction: [{CLASSES[pred_idx]}]")
    print("Probabilities:")
    for i, cls in enumerate(CLASSES):
        print(f"  {cls}: {probs[0][i].item():.4f}")

if __name__ == "__main__":
    # Test cases
    samples = [
        "Patient presents with mild nonproliferative changes and no hard exudates.",
        "Severe hemorrhages and neovascularization observed in the optic disc."
    ]
    
    for s in samples:
        predict(s)
