# Multimodal Vision System for Early Detection of Diabetic Retinopathy 👁️

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-Lightweight-orange)](https://pytorch.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Demo-red)](https://streamlit.io/)

An academic demonstration of a **Multimodal AI System** (Text + Vision) for the automated grading of Diabetic Retinopathy (DR). The core technical contribution is the application of **Subword Tokenization (BPE)** to specifically handle rare and complex clinical ophthalmology terminology.

## 📌 Project Overview
This system fuses clinical text reports (processed via a custom BPE tokenizer) with retinal image features (MobileNetV3 backbone) to predict DR severity on a 5-class scale.

**Key Features:**
- **NLP**: Custom Byte-Pair Encoding (BPE) tokenizer trained on clinical text to handle terms like `microaneurysms` and `neovascularization`.
- **CV**: Lightweight MobileNetV3 encoder for image feature extraction.
- **Fusion**: Late fusion architecture combining multimodal embeddings.
- **Interactive UI**: Complete Streamlit dashboard for real-time diagnosis and interpretability.

> **Note**: This project uses highly realistic *synthetic* textual data and simulated image tensors for academic demonstration purposes, ensuring execution on standard student hardware (CPU-only).

## 📂 Repository Structure
```
DR_Multimodal_System/
├── data/                   # Synthetic clinical dataset (generated)
├── docs/                   # Methodology and academic documentation
├── models/                 # Saved model weights and tokenizer files
├── src/                    # Source code
│   ├── data/               # Data generation scripts
│   ├── models/             # Model architectures (Text, Image, Fusion)
│   ├── app.py              # Streamlit Web App
│   ├── train.py            # Training loop with validation
│   └── inference.py        # CLI Inference script
├── requirements.txt        # Project dependencies
└── README.md               # Project documentation
```

## 🚀 Getting Started

### 1. Installation
Clone the repository and install dependencies:
```bash
git clone https://github.com/yourusername/DR_Multimodal_System.git
cd DR_Multimodal_System
pip install -r requirements.txt
```

### 2. Data Generation & Setup
Run the initialization scripts to generate the synthetic dataset and train the custom tokenizer:
```bash
# Generate 2500 synthetic clinical reports
python src/data/generate_data.py

# Train the BPE Tokenizer on the new data
python src/models/train_tokenizer.py
```

### 3. Training the Model
Train the multimodal network. This script will automatically save the model with the best validation F1-score.
```bash
python src/train.py
```

### 4. Run the Interface
Launch the interactive dashboard to test the system:
```bash
streamlit run src/app.py
```

## 🧠 Why Subword Tokenization?
Standard word-level tokenizers fail on complex medical morphology.
- **Input**: "Neovascularization"
- **Word-level**: `[UNK]` (Unknown token)
- **Our BPE**: `['Neo', '##vascular', '##ization']`
*This allows the model to leverage root, prefix, and suffix semantics for better generalization.*

## 📜 License
This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
