from tokenizers import Tokenizer
import pandas as pd

TOKENIZER_PATH = r"c:\Users\MITALI\OneDrive\Desktop\nlp\DR_Multimodal_System\src\models\clinical_tokenizer.json"

def demo_tokenization():
    print("--- Subword Tokenization Demonstration ---")
    
    try:
        tokenizer = Tokenizer.from_file(TOKENIZER_PATH)
    except:
        print("Tokenizer not found. Please train it first.")
        return

    # Medical terms that typically break word-level tokenizers or become OOV
    complex_terms = [
        "Microaneurysms",
        "Neovascularization",
        "Nonproliferative",
        "Intraretinal",
        "Hemorrhages",
        "Panretinal"
    ]

    print(f"{'Original Term':<25} | {'Subword Tokens':<40}")
    print("-" * 70)

    for term in complex_terms:
        encoded = tokenizer.encode(term)
        tokens = encoded.tokens
        print(f"{term:<25} | {str(tokens):<40}")

    print("\n--- Why this matters? ---")
    print("1. 'Neovascularization' is rare. A word-level tokenizer might see it as [UNK].")
    print("2. Subword tokenizers break it down (e.g., 'Neo', 'vascular', 'ization').")
    print("3. The model learns from the roots: 'vascular' connects to blood vessels, regardless of the prefix/suffix.")

if __name__ == "__main__":
    demo_tokenization()
