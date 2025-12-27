import pandas as pd
import random
import os

# --- Configurations ---
OUTPUT_PATH = r"c:\Users\MITALI\OneDrive\Desktop\nlp\DR_Multimodal_System\data\clinical_reports.csv"
NUM_SAMPLES = 2500  # Increased from 500

# --- Vocabulary Banks (Simple -> Complex) ---
SEVERITY_LEVELS = ["No DR", "Mild", "Moderate", "Severe", "Proliferative"]

# Templates: {Key Term} will be inserted
SENTENCE_TEMPLATES = [
    "Examination reveals {finding}.",
    "Patient presents with {finding}.",
    "Funduscopy demonstrates {finding}.",
    "The retina shows {finding}.",
    "Significant {finding} noted in the macula.",
    "Observed {finding} during examination."
]

NEGATION_TEMPLATES = [
    "No evidence of {finding}.",
    "Absence of {finding}.",
    "Patient is negative for {finding}.",
    "Clear of {finding}.",
    "History of DR but currently no {finding}."
]

# Findings Mapped to Severity (True Positives)
POSITIVE_FINDINGS = {
    "No DR": [
        "abnormalities", "vascular changes", "retinal pathology", 
        "hemorrhages", "exudates", "macular edema"
    ], # Used with NEGATION primarily

    "Mild": [
        "scattered microaneurysms", "mild vascular changes", 
        "early NPDR signs", "rare dot hemorrhages"
    ],

    "Moderate": [
        "multiple microaneurysms", "dot-and-blot hemorrhages", 
        "cotton wool spots", "venous beading", "hard exudates"
    ],

    "Severe": [
        "diffuse intraretinal hemorrhages", "severe venous beading",
        "IRMA (intraretinal microvascular abnormalities)", 
        "ischemic changes", "severe NPDR features"
    ],

    "Proliferative": [
        "neovascularization (NVD)", "neovascularization elsewhere (NVE)", 
        "vitreous hemorrhage", "preretinal hemorrhage", 
        "fibrovascular proliferation", "high-risk PDR"
    ]
}

# Clinical Actions
ACTIONS = {
    "No DR": "Rescreen in 1 year.",
    "Mild": "Monitor yearly.",
    "Moderate": "Refer to specialist.",
    "Severe": "Urgent referral.",
    "Proliferative": "Immediate laser therapy."
}

def generate_complex_report(label):
    sentences = []
    
    # 1. Primary Finding (Positive)
    if label == "No DR":
        # For No DR, we often Negate a higher severity finding
        finding = random.choice(POSITIVE_FINDINGS["Proliferative"] + POSITIVE_FINDINGS["Severe"])
        template = random.choice(NEGATION_TEMPLATES)
        sentences.append(template.format(finding=finding))
        sentences.append("Macula is flat and dry.")
    else:
        # Positive finding for current severity
        finding = random.choice(POSITIVE_FINDINGS[label])
        template = random.choice(SENTENCE_TEMPLATES)
        sentences.append(template.format(finding=finding))
        
        # 2. Add specificity or secondary finding
        if random.random() > 0.5:
            # Maybe negate a WORSE condition (e.g., Moderate but NO Neovascularization)
            if label in ["Mild", "Moderate"]:
                worse_finding = random.choice(POSITIVE_FINDINGS["Proliferative"])
                sentences.append(f"However, no {worse_finding} seen.")
    
    # 3. Action
    sentences.append(ACTIONS[label])
    
    return " ".join(sentences)

def main():
    data = []
    
    # Specific weights to make it harder (imbalanced)
    # No DR (40%), Mild (20%), Moderate (20%), Severe (10%), Proliferative (10%)
    weights = [0.40, 0.20, 0.20, 0.10, 0.10]
    
    for _ in range(NUM_SAMPLES):
        label = random.choices(SEVERITY_LEVELS, weights=weights)[0]
        text = generate_complex_report(label)
        
        # Add some noise/typos occasionally? (Skipping for now to keep reliable)
        
        label_map = {lvl: i for i, lvl in enumerate(SEVERITY_LEVELS)}
        
        data.append({
            "text": text,
            "label_name": label,
            "label_idx": label_map[label],
            "image_path": f"dummy_images/img_{random.randint(10000,99999)}.jpg"
        })
        
    df = pd.DataFrame(data)
    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
    df.to_csv(OUTPUT_PATH, index=False)
    print(f"✅ Generated {NUM_SAMPLES} Enhanced samples at: {OUTPUT_PATH}")
    print(df['label_name'].value_counts())

if __name__ == "__main__":
    main()
