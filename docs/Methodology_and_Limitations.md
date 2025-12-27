# Methodology & Limitations

## Methodology

### 1. Data Generation (Synthetic)
Due to privacy constraints and the unavailability of public labeled report-image pairs, we generated a synthetic dataset:
- **Text**: 500 clinical notes generated using templates derived from standard DR severity scales (ICDR).
- **Images**: Simulated using random Gaussian noise tensors passed through a pre-trained backbone to generate valid embedding shapes `(1, 1024)`.
- **Labels**: 5-class severity scale (0: No DR, 1: Mild, 2: Moderate, 3: Severe, 4: Proliferative).

### 2. Subword Tokenization Strategy
We utilized **Byte-Pair Encoding (BPE)** to address the "Long-Tail" problem in medical NLP.
- **Vocab Size**: Restricted to 1000 to force aggressive splitting of compound terms.
- **Benefit**: Enables the model to represent rare terms like "intraretinal" as `["intra", "##retinal"]`, leveraging semantic knowledge of common medical prefixes/suffixes.

### 3. Model Architecture
- **Text Encoder**: Custom BPE Tokenizer -> Embedding `(64-dim)` -> LSTM -> Linear `(32-dim)`.
- **Image Encoder**: MobileNetV3-Small (Frozen) -> Feature Extractor `(1024-dim)`.
- **Fusion**: Concatenation `[Text_Emb; Image_Emb]` -> Dense Layer -> Softmax Classifier.

---

## Limitations (Academic Disclaimer)
1. **Synthetic Data Validity**: The clinical text, while terminologically accurate, lacks the linguistic nuance of real doctor's notes. The "images" are random noise and hold no diagnostic value; the image branch serves only to demonstrate architectural fusion capability.
2. **Dataset Size**: 500 samples is insufficient for training a robust deep learning model from scratch. Overfitting is expected.
3. ** frozen encoders**: To enable CPU execution, the Image Encoder is frozen. In a real deployment, fine-tuning would be necessary.

## Future Work
- Acquire real-world data (e.g., MIMIC-CXR or localized hospital data) to validate performance.
- Implement Attention-based fusion (e.g., Cross-Attention) to align specific text findings with image regions.
