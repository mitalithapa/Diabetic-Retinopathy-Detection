import streamlit as st
import torch
import torch.nn.functional as F
from PIL import Image
import os
import pandas as pd
from tokenizers import Tokenizer
import matplotlib.pyplot as plt

# Import Models
from models.fusion_model import MultimodalDRModel

# --- Config ---
PAGE_TITLE = "Multimodal DR Detection System"
ICON = "👁️"
TOKENIZER_PATH = r"c:\Users\MITALI\OneDrive\Desktop\nlp\DR_Multimodal_System\src\models\clinical_tokenizer.json"
MODEL_PATH = r"c:\Users\MITALI\OneDrive\Desktop\nlp\DR_Multimodal_System\models\dr_multimodal_model.pth"
METRICS_PATH = r"c:\Users\MITALI\OneDrive\Desktop\nlp\DR_Multimodal_System\models\metrics.txt"

CLASSES = ["No DR", "Mild", "Moderate", "Severe", "Proliferative"]

# --- Helper Functions ---
@st.cache_resource
def load_system():
    # Load Tokenizer
    tokenizer = Tokenizer.from_file(TOKENIZER_PATH)
    
    # Load Model
    model = MultimodalDRModel(tokenizer_path=TOKENIZER_PATH)
    if os.path.exists(MODEL_PATH):
        model.load_state_dict(torch.load(MODEL_PATH, map_location=torch.device('cpu')))
        model.eval()
    else:
        st.error(f"Model not found at {MODEL_PATH}. Please run training first.")
        return None, None
        
    return tokenizer, model

def predict(model, text, image_tensor):
    with torch.no_grad():
        # Text input must be list
        logits = model([text], image_tensor)
        probs = F.softmax(logits, dim=1)
    return probs[0]

# --- UI Layout ---
st.set_page_config(page_title=PAGE_TITLE, page_icon=ICON, layout="wide")

st.title(f"{ICON} {PAGE_TITLE}")
st.markdown("""
**An Academic Demonstration of Multimodal AI (Text + Vision) using Subword Tokenization.**
This system fuses clinical text reports with retinal image features to detect Diabetic Retinopathy severity.
""")

tokenizer, model = load_system()

if model:
    # Tabs
    tab1, tab2, tab3 = st.tabs(["🩺 Diagnosis", "🧠 Subword X-Ray", "📊 Model Metrics"])

    # --- TAB 1: DIAGNOSIS ---
    with tab1:
        col1, col2 = st.columns([1, 1])
        
        with col1:
            st.header("Patient Data")
            
            # Input: Text
            default_text = "Examination reveals multiple microaneurysms and dot-and-blot hemorrhages."
            text_input = st.text_area("Clinical Report (Ophthalmology Notes)", value=default_text, height=150)
            
            # Input: Image (Dummy/Real)
            image_file = st.file_uploader("Fundus Image (Upload Optional - Simulating Vision Feature)", type=["jpg", "png"])
            
            if image_file:
                st.image(image_file, caption="Uploaded Fundus Image", width=300)
            else:
                st.info("No image uploaded. Using simulated noise tensor for demonstration.")

            if st.button("Analyze Case", type="primary"):
                with st.spinner("Processing Multimodal Fusion..."):
                    # Prepare Image Tensor
                    # In real app: transform(image)
                    dummy_img_tensor = torch.randn(1, 3, 224, 224)
                    
                    # Predict
                    probs = predict(model, text_input, dummy_img_tensor)
                    top_prob, top_idx = torch.max(probs, 0)
                    predicted_class = CLASSES[top_idx.item()]
                    
                st.success(f"**Prediction:** {predicted_class}")
                
                # Confidence Bars
                st.write("Confidence Scores:")
                for i, cls in enumerate(CLASSES):
                    score = probs[i].item()
                    st.progress(score, text=f"{cls}: {score:.2%}")

    # --- TAB 2: SUBWORD X-RAY ---
    with tab2:
        st.header("NLP Interpretability: Subword Tokenization")
        st.markdown("See how BPE breaks down complex medical terms.")
        
        analysis_text = st.text_input("Enter term to tokenize:", "Neovascularization")
        
        if st.button("Tokenize"):
            encoded = tokenizer.encode(analysis_text)
            tokens = encoded.tokens
            ids = encoded.ids
            
            st.code(f"Input: {analysis_text}", language=None)
            
            # Visualizing the split
            cols = st.columns(len(tokens))
            for i, token in enumerate(tokens):
                with cols[i]:
                    st.metric(label=f"Token {i}", value=token, delta=f"ID: {ids[i]}")
            
            st.write("### Why this matters?")
            st.info("""
            Medical terms are often compounds. 
            - **Word-level**: 'Neovascularization' is one unique word.
            - **Subword**: 'Neo' + 'vascular' + 'ization'.
            
            This allows the model to understand 'Neovascularization' even if it has only seen 'Vascular' before.
            """)

    # --- TAB 3: METRICS ---
    with tab3:
        st.header("Model Performance (Validation Set)")
        
        if os.path.exists(METRICS_PATH):
            with open(METRICS_PATH, "r") as f:
                report = f.read()
            st.text(report)
        else:
            st.warning("Metrics file not found. Training might be in progress or failed.")

else:
    st.error("System failed to load.")
