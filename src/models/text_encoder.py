import torch
import torch.nn as nn
from tokenizers import Tokenizer

class ClinicalTextEncoder(nn.Module):
    def __init__(self, tokenizer_path, embedding_dim=64, hidden_dim=32):
        super(ClinicalTextEncoder, self).__init__()
        
        # Load custom tokenizer
        self.tokenizer = Tokenizer.from_file(tokenizer_path)
        self.vocab_size = self.tokenizer.get_vocab_size()
        
        # Layers
        self.embedding = nn.Embedding(self.vocab_size, embedding_dim, padding_idx=0)
        self.lstm = nn.LSTM(embedding_dim, hidden_dim, batch_first=True)
        self.fc = nn.Linear(hidden_dim, 32) # Output dimension for fusion
        self.relu = nn.ReLU()

    def forward(self, text_list):
        # 1. Tokenize on the fly (CPU-friendly for this scale)
        # In a real heavy loop, pre-tokenization is better, but this demonstrates the pipeline.
        encoded_batch = self.tokenizer.encode_batch(text_list)
        
        # 2. Pad and convert to Tensor
        max_len = max([len(e.ids) for e in encoded_batch])
        
        # Basic padding logic
        padded_ids = []
        for e in encoded_batch:
            ids = e.ids
            pad_len = max_len - len(ids)
            ids = ids + [0] * pad_len # Assuming 0 is PAD (check tokenizer config if diff)
            padded_ids.append(ids)
            
        input_tensor = torch.tensor(padded_ids, dtype=torch.long)
        
        # 3. Forward Pass
        embedded = self.embedding(input_tensor) # (Batch, Seq, Emb)
        
        # LSTM output: (output, (h_n, c_n))
        # We take the final hidden state h_n
        _, (h_n, _) = self.lstm(embedded)
        
        # h_n shape: (1, Batch, Hidden) -> Squeeze to (Batch, Hidden)
        feature_vector = h_n.squeeze(0)
        
        out = self.relu(self.fc(feature_vector))
        return out

if __name__ == "__main__":
    # Test block
    path = r"c:\Users\MITALI\OneDrive\Desktop\nlp\DR_Multimodal_System\src\models\clinical_tokenizer.json"
    try:
        model = ClinicalTextEncoder(path)
        dummy_input = ["Mild nonproliferative diabetic retinopathy.", "Severe hemorrhages."]
        output = model(dummy_input)
        print("Output shape:", output.shape) # Should be (2, 32)
    except Exception as e:
        print(f"Skipping test run (files might not exist yet): {e}")
