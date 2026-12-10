import time
import streamlit as st
from PIL import Image
import torch
import torchvision.models as models
import torchvision.transforms as transforms

# Page Configuration
st.set_page_config(page_title="Live ML Algorithm Selector", page_icon="🧠", layout="wide")

st.title("🧠 Live Data ML Algorithm Selector & Comparator")
st.write("Upload a live image or capture via camera. The system automatically selects the best ML algorithm for your input and compares outputs across different algorithms.")

# Load Lightweight Pre-trained Models (Optimized for Free Cloud Hosting)
@st.cache_resource
def load_models():
    resnet = models.resnet18(weights=models.ResNet18_Weights.DEFAULT).eval()
    mobilenet = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.DEFAULT).eval()
    shufflenet = models.shufflenet_v2_x1_0(weights=models.ShuffleNet_V2_X1_0_Weights.DEFAULT).eval()
    return {
        "ResNet-18 (Deep CNN)": resnet,
        "MobileNetV3 (Fast Mobile)": mobilenet,
        "ShuffleNetV2 (Ultra-Light)": shufflenet
    }

with st.spinner("Loading ML Models into memory..."):
    available_models = load_models()

# Live Input Section
st.sidebar.header("1. Live Input Source")
input_mode = st.sidebar.radio("Choose how to provide live data:", ["Upload Image", "Use Live Camera"])

if input_mode == "Upload Image":
    image_file = st.file_uploader("Upload an image (JPG, PNG, JPEG)", type=["jpg", "png", "jpeg"])
else:
    image_file = st.camera_input("Take a live picture")

if image_file is not None:
    img = Image.open(image_file).convert("RGB")
    
    col_img, col_info = st.columns([1, 2])
    with col_img:
        st.image(img, caption="Live Input Image", use_container_width=True)
    
    # Smart Algorithm Selection Logic based on Image Properties
    width, height = img.size
    total_pixels = width * height
    
    with col_info:
        st.subheader("2. Algorithm Selection Analysis")
        st.write(f"**Image Resolution:** {width} x {height} pixels")
        
        if total_pixels >= 400000:
            recommended = "ResNet-18 (Deep CNN)"
            reason = "High-resolution input detected. ResNet-18 uses deep residual blocks to capture fine spatial details and complex textures accurately."
        elif total_pixels >= 100000:
            recommended = "MobileNetV3 (Fast Mobile)"
            reason = "Medium-resolution input detected. MobileNetV3 provides optimal accuracy with low latency using depthwise separable convolutions."
        else:
            recommended = "ShuffleNetV2 (Ultra-Light)"
            reason = "Low-resolution / compact input detected. ShuffleNetV2 prevents overfitting and delivers instant predictions."

        st.success(f"✅ **Best Suited Algorithm:** {recommended}")
        st.info(f"💡 **Why this algorithm?** {reason}")

    # Preprocess Image
    preprocess = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    input_tensor = preprocess(img).unsqueeze(0)

    # Run Inference Across All Algorithms
    st.markdown("---")
    st.subheader("3. Live Output Comparison Across Algorithms")
    
    cols = st.columns(len(available_models))
    
    for idx, (algo_name, model) in enumerate(available_models.items()):
        with cols[idx]:
            start_time = time.time()
            with torch.no_grad():
                output = model(input_tensor)
                probabilities = torch.nn.functional.softmax(output[0], dim=0)
                confidence, class_id = torch.max(probabilities, 0)
            elapsed_ms = (time.time() - start_time) * 1000

            if algo_name == recommended:
                st.markdown(f"### 🌟 {algo_name}")
                st.caption("RECOMMENDED CHOICE")
            else:
                st.markdown(f"### ⚙️ {algo_name}")
                st.caption("ALTERNATIVE COMPARISON")

            st.metric("Predicted Class ID", f"Class #{class_id.item()}")
            st.metric("Confidence Score", f"{confidence.item() * 100:.2f}%")
            st.write(f"⏱️ **Processing Time:** `{elapsed_ms:.1f} ms`")