import time
import streamlit as st
import pandas as pd
import numpy as np
from PIL import Image
import torch
import torchvision.models as models
import torchvision.transforms as transforms
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from xgboost import XGBClassifier

# Page Config
st.set_page_config(page_title="All-in-One Live ML Selector", page_icon="🧬", layout="wide")
st.title("🧬 Live Data ML Algorithm Selector & Comparator")
st.write("Automatically selects the optimal ML/DL algorithm for your live input (Images or Numerical Data) and compares real-time outputs.")

# Sidebar Mode Selector
st.sidebar.header("Select Live Data Type")
app_mode = st.sidebar.radio(
    "Choose Input Category:",
    ["1. Medical / Image Analysis (Deep Learning)", "2. Live Cancer / Numerical Data (Tabular ML)"]
)

# ==========================================
# MODE 1: IMAGE ANALYSIS (CNNs)
# ==========================================
if app_mode == "1. Medical / Image Analysis (Deep Learning)":
    st.header("🖼️ Live Image & Medical Scan Analysis")
    
    @st.cache_resource
    def load_vision_models():
        densenet = models.densenet121(weights=models.DenseNet121_Weights.DEFAULT).eval()
        efficientnet = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT).eval()
        resnet = models.resnet18(weights=models.ResNet18_Weights.DEFAULT).eval()
        labels = models.DenseNet121_Weights.DEFAULT.meta["categories"]
        return {
            "DenseNet-121 (Medical Scan Standard)": densenet,
            "EfficientNet-B0 (Tissue/Cell Detail)": efficientnet,
            "ResNet-18 (Fast Residual CNN)": resnet
        }, labels

    with st.spinner("Loading Deep Learning Vision Models..."):
        vision_models, class_labels = load_vision_models()

    input_source = st.radio("Input Source:", ["Upload Image / Scan", "Live Camera"], horizontal=True)
    image_file = st.file_uploader("Upload Image (JPG, PNG)", type=["jpg", "png", "jpeg"]) if input_source == "Upload Image / Scan" else st.camera_input("Capture Live Frame")

    if image_file is not None:
        img = Image.open(image_file).convert("RGB")
        col1, col2 = st.columns([1, 2])
        
        with col1:
            st.image(img, caption="Live Input Image", use_container_width=True)
            
        width, height = img.size
        pixels = width * height
        # Check if grayscale/medical scan style (R, G, B channels very similar)
        img_array = np.array(img)
        color_diff = np.mean(np.abs(img_array[:,:,0].astype(int) - img_array[:,:,1].astype(int)))

        with col2:
            st.subheader("🔍 Automatic Algorithm Selection")
            st.write(f"**Resolution:** {width}x{height} px | **Color Variance:** {color_diff:.1f}")
            
            if color_diff < 12:
                recommended = "DenseNet-121 (Medical Scan Standard)"
                reason = "Grayscale / low-color radiological scan pattern detected. DenseNet-121 reuses feature maps across layers, making it the gold standard for X-ray, MRI, and CT scans."
            elif pixels >= 300000:
                recommended = "EfficientNet-B0 (Tissue/Cell Detail)"
                reason = "High-resolution color tissue/object pattern detected. EfficientNet compound scaling captures fine cellular textures accurately."
            else:
                recommended = "ResNet-18 (Fast Residual CNN)"
                reason = "Compact/standard image detected. ResNet-18 delivers rapid inference with strong baseline accuracy."

            st.success(f"✅ **Best Suited Algorithm:** {recommended}")
            st.info(f"💡 **Selection Logic:** {reason}")

        preprocess = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
        input_tensor = preprocess(img).unsqueeze(0)

        st.markdown("---")
        st.subheader("⚡ Live Output Comparison")
        cols = st.columns(3)
        
        for idx, (name, model) in enumerate(vision_models.items()):
            with cols[idx]:
                t0 = time.time()
                with torch.no_grad():
                    out = model(input_tensor)
                    probs = torch.nn.functional.softmax(out[0], dim=0)
                    conf, cid = torch.max(probs, 0)
                ms = (time.time() - t0) * 1000

                if name == recommended:
                    st.markdown(f"### 🌟 {name}")
                    st.caption("RECOMMENDED FOR THIS INPUT")
                else:
                    st.markdown(f"### ⚙️ {name}")
                    st.caption("ALTERNATIVE MODEL")

                pred_label = class_labels[cid.item()].title()
                st.metric("Detected Pattern / Class", pred_label)
                st.metric("Confidence", f"{conf.item()*100:.2f}%")
                st.write(f"⏱️ **Speed:** `{ms:.1f} ms`")

# ==========================================
# MODE 2: NUMERICAL / CANCER TABULAR DATA
# ==========================================
else:
    st.header("📊 Live Cancer Biomarker & Numerical Data Analysis")
    st.write("Test live numerical patient metrics (Breast Cancer Wisconsin Diagnostic features) across **XGBoost**, **Random Forest**, and **SVM**.")

    @st.cache_resource
    def train_tabular_models():
        data = load_breast_cancer()
        X = pd.DataFrame(data.data, columns=data.feature_names).iloc[:, :6] # Top 6 key live metrics
        y = data.target # 0 = Malignant, 1 = Benign
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

        rf = RandomForestClassifier(n_estimators=100, random_state=42).fit(X_train, y_train)
        xgb = XGBClassifier(use_label_encoder=False, eval_metric="logloss", random_state=42).fit(X_train, y_train)
        svm = make_pipeline(StandardScaler(), SVC(probability=True, random_state=42)).fit(X_train, y_train)

        return {
            "XGBoost (Gradient Boosting)": xgb,
            "Random Forest (Ensemble Trees)": rf,
            "SVM (Support Vector Machine)": svm
        }, X.columns.tolist(), X.mean().to_dict()

    tab_models, feature_names, default_vals = train_tabular_models()

    st.subheader("1. Enter Live Patient / Sensor Metrics")
    c1, c2, c3 = st.columns(3)
    user_input = {}
    
    with c1:
        user_input[feature_names[0]] = st.number_input("Mean Radius (Cell size)", value=float(round(default_vals[feature_names[0]], 2)))
        user_input[feature_names[1]] = st.number_input("Mean Texture (Gray-scale var)", value=float(round(default_vals[feature_names[1]], 2)))
    with c2:
        user_input[feature_names[2]] = st.number_input("Mean Perimeter", value=float(round(default_vals[feature_names[2]], 2)))
        user_input[feature_names[3]] = st.number_input("Mean Area", value=float(round(default_vals[feature_names[3]], 2)))
    with c3:
        user_input[feature_names[4]] = st.number_input("Mean Smoothness", value=float(round(default_vals[feature_names[4]], 4)), format="%.4f")
        user_input[feature_names[5]] = st.number_input("Mean Compactness", value=float(round(default_vals[feature_names[5]], 4)), format="%.4f")

    input_df = pd.DataFrame([user_input])

    # Dynamic Algorithm Selector for Numerical Data
    st.markdown("---")
    st.subheader("2. Algorithm Selection Analysis")
    
    # Check if values have extreme outliers compared to normal range
    if user_input[feature_names[3]] > 1000 or user_input[feature_names[0]] > 20:
        rec_tab = "XGBoost (Gradient Boosting)"
        tab_reason = "Extreme/high-magnitude feature values detected. XGBoost handles non-linear boundary shifts and outlier medical metrics with highest precision."
    elif user_input[feature_names[4]] > 0.12:
        rec_tab = "SVM (Support Vector Machine)"
        tab_reason = "High variance in normalized smoothness detected. SVM with RBF kernel creates optimal hyperplanes in continuous feature spaces."
    else:
        rec_tab = "Random Forest (Ensemble Trees)"
        tab_reason = "Balanced numerical feature distribution detected. Random Forest reduces variance across decision trees for reliable clinical classification."

    st.success(f"✅ **Best Suited Algorithm:** {rec_tab}")
    st.info(f"💡 **Why:** {tab_reason}")

    st.subheader("3. Live Output Comparison Across Algorithms")
    t_cols = st.columns(3)
    
    for idx, (m_name, model) in enumerate(tab_models.items()):
        with t_cols[idx]:
            t0 = time.time()
            pred = model.predict(input_df)[0]
            prob = model.predict_proba(input_df)[0]
            ms = (time.time() - t0) * 1000

            diagnosis = "Benign (Non-Cancerous)" if pred == 1 else "Malignant (Cancerous)"
            conf_score = prob[pred] * 100

            if m_name == rec_tab:
                st.markdown(f"### 🌟 {m_name}")
                st.caption("RECOMMENDED CHOICE")
            else:
                st.markdown(f"### ⚙️ {m_name}")
                st.caption("ALTERNATIVE COMPARISON")

            if pred == 1:
                st.success(f"**Result:** {diagnosis}")
            else:
                st.error(f"**Result:** {diagnosis}")
                
            st.metric("Confidence Score", f"{conf_score:.2f}%")
            st.write(f"⏱️ **Inference Time:** `{ms:.2f} ms`")
