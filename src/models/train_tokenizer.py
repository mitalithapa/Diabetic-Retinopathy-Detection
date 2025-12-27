from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.trainers import BpeTrainer
from tokenizers.pre_tokenizers import Whitespace
import pandas as pd
import os

# --- Configurations ---
DATA_PATH = r"c:\Users\MITALI\OneDrive\Desktop\nlp\DR_Multimodal_System\data\clinical_reports.csv"
TOKENIZER_PATH = r"c:\Users\MITALI\OneDrive\Desktop\nlp\DR_Multimodal_System\src\models\clinical_tokenizer.json"
VOCAB_SIZE = 1000  # Small vocab to force subword splitting on rare medical terms

def train_tokenizer():
    print("Loading dataset for tokenizer training...")
    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(f"Data file not found at {DATA_PATH}. Run data generation first.")
        
    df = pd.read_csv(DATA_PATH)
    texts = df['text'].tolist()

    # Initialize BPE Tokenizer
    tokenizer = Tokenizer(BPE(unk_token="[UNK]"))
    tokenizer.pre_tokenizer = Whitespace()

    # Trainer
    trainer = BpeTrainer(
        vocab_size=VOCAB_SIZE, 
        special_tokens=["[UNK]", "[CLS]", "[SEP]", "[PAD]", "[MASK]"],
        min_frequency=2
    )

    print("Training BPE tokenizer...")
    tokenizer.train_from_iterator(texts, trainer)

    # Save
    os.makedirs(os.path.dirname(TOKENIZER_PATH), exist_ok=True)
    tokenizer.save(TOKENIZER_PATH)
    print(f"✅ Tokenizer saved to: {TOKENIZER_PATH}")
    
    # Quick Test
    test_sentence = "Microaneurysms and intraretinal hemorrhages observed."
    encoded = tokenizer.encode(test_sentence)
    print("\n--- Test Tokenization ---")
    print(f"Input: {test_sentence}")
    print(f"Tokens: {encoded.tokens}")
    print(f"IDs: {encoded.ids}")

if __name__ == "__main__":
    train_tokenizer()
