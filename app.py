import os

import streamlit as st
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image

# Page configuration
st.set_page_config(
    page_title="AgroVision AI",
    page_icon="🍎",
    layout="wide"
)

# Classes
fruit_classes = [
    "Apple", "Banana", "Guava", "Lemon",
    "Lime", "Orange", "Pomegranate"
]

quality_classes = ["Bad", "Good", "Mixed"]

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Model architecture
class AgroVisionAI(nn.Module):
    def __init__(self):
        super().__init__()

        backbone = models.mobilenet_v3_small(weights=None)

        self.features = backbone.features
        self.avgpool = backbone.avgpool

        self.fruit_head = nn.Sequential(
            nn.Linear(576, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 7)
        )

        self.quality_head = nn.Sequential(
            nn.Linear(576, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 3)
        )

    def forward(self, x):
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)

        fruit_output = self.fruit_head(x)
        quality_output = self.quality_head(x)

        return fruit_output, quality_output


# Load trained model
@st.cache_resource
def load_model():
    model = AgroVisionAI()

    checkpoint = torch.load(
        os.path.join(os.path.dirname(__file__), "agrovision_model.pth"),
        map_location=device,
        weights_only=True
    )

    model.load_state_dict(checkpoint)
    model.to(device)
    model.eval()

    return model


model = load_model()

# Image preprocessing
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# Application title
st.title("🍎 AgroVision AI")
st.subheader("AI-Powered Indian Fruit Recognition & Quality Assessment")

st.write(
    "Upload a fruit image to identify its category "
    "and assess its quality using deep learning."
)

st.divider()

uploaded_file = st.file_uploader(
    "Upload a fruit image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    col1, col2 = st.columns(2)

    with col1:
        st.image(image, caption="Uploaded Fruit Image",
                 use_container_width=True)

    with col2:

        if st.button("Analyse Fruit", type="primary"):

            input_tensor = transform(image).unsqueeze(0).to(device)

            with torch.no_grad():
                fruit_output, quality_output = model(input_tensor)

                fruit_probs = torch.softmax(fruit_output, dim=1)
                quality_probs = torch.softmax(quality_output, dim=1)

                fruit_idx = torch.argmax(fruit_probs, dim=1).item()
                quality_idx = torch.argmax(quality_probs, dim=1).item()

                fruit_confidence = fruit_probs[0][fruit_idx].item() * 100
                quality_confidence = quality_probs[0][quality_idx].item() * 100

            fruit_name = fruit_classes[fruit_idx]
            quality_name = quality_classes[quality_idx]

            st.success("Analysis completed!")

            st.subheader("Prediction Results")

            st.metric("Detected Fruit", fruit_name)
            st.metric("Predicted Quality", quality_name)

            st.write("Fruit Recognition Confidence")
            st.progress(int(fruit_confidence))
            st.write(f"{fruit_confidence:.2f}%")

            st.write("Quality Classification Confidence")
            st.progress(int(quality_confidence))
            st.write(f"{quality_confidence:.2f}%")

            if fruit_name == "Lemon":
                st.warning(
                    "Dataset limitation: Lemon was available only "
                    "in the Mixed quality category during training. "
                    "Its Good/Bad quality predictions are not validated."
                )

st.divider()

st.caption("AgroVision AI | B.Tech Biotechnology Major Project")
