import os
from io import BytesIO
from datetime import datetime

import streamlit as st
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle


# ---------------------------------------------------------
# PAGE CONFIGURATION
# ---------------------------------------------------------
st.set_page_config(
    page_title="AgroVision AI",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ---------------------------------------------------------
# THEME / CUSTOM CSS
# ---------------------------------------------------------
st.markdown("""
<style>
    .stApp {
        background: linear-gradient(135deg, #07130f 0%, #0b1d17 55%, #10251c 100%);
        color: #eef7f0;
    }
    [data-testid="stSidebar"] {
        background: #091711;
        border-right: 1px solid #1e3a2b;
    }
    .hero {
        padding: 26px 28px;
        border: 1px solid #28543b;
        border-radius: 18px;
        background: linear-gradient(120deg, #10291d, #102019);
        margin-bottom: 20px;
    }
    .hero h1 {
        color: #eaffef;
        margin-bottom: 6px;
        font-size: 2.25rem;
    }
    .hero p {
        color: #b8d4c1;
        margin-bottom: 0;
        font-size: 1.02rem;
    }
    .section-card {
        background: #102219;
        border: 1px solid #244532;
        border-radius: 14px;
        padding: 18px;
        margin-bottom: 12px;
    }
    .small-muted {
        color: #a9c3b1;
        font-size: 0.9rem;
    }
    div.stButton > button[kind="primary"] {
        background: #39a96b;
        border: 1px solid #39a96b;
        color: white;
        font-weight: 700;
        border-radius: 10px;
        min-height: 46px;
    }
    div.stButton > button[kind="primary"]:hover {
        background: #2d8d58;
        border-color: #2d8d58;
        color: white;
    }
    div[data-testid="stMetric"] {
        background: #102219;
        border: 1px solid #244532;
        padding: 14px;
        border-radius: 12px;
    }
    h1, h2, h3 {
        color: #eaffef;
    }
    .stTabs [data-baseweb="tab"] {
        color: #cce5d3;
    }
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------
# MODEL CLASSES - KEEP IN SYNC WITH TRAINING
# ---------------------------------------------------------
fruit_classes = [
    "Apple", "Banana", "Guava", "Lemon",
    "Lime", "Orange", "Pomegranate"
]
quality_classes = ["Bad", "Good", "Mixed"]

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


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


@st.cache_resource
def load_model():
    model_path = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "agrovision_model.pth"
    )

    if not os.path.exists(model_path):
        raise FileNotFoundError(
            "agrovision_model.pth was not found. Keep it in the same folder as app.py."
        )

    model = AgroVisionAI()
    checkpoint = torch.load(
        model_path,
        map_location=device,
        weights_only=True
    )
    model.load_state_dict(checkpoint)
    model.to(device)
    model.eval()
    return model


# ---------------------------------------------------------
# IMAGE PREPROCESSING - SAME AS ORIGINAL APP
# ---------------------------------------------------------
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# ---------------------------------------------------------
# FRUIT REFERENCE INFORMATION
# ---------------------------------------------------------
fruit_info = {
    "Apple": {
        "emoji": "🍎",
        "about": "A widely consumed fruit that provides dietary fibre and vitamin C.",
        "nutrients": "Fibre, vitamin C and potassium",
        "storage": "Keep in the refrigerator for longer freshness. Store away from easily bruised produce."
    },
    "Banana": {
        "emoji": "🍌",
        "about": "A soft, energy-providing fruit that contains potassium and vitamin B6.",
        "nutrients": "Potassium, vitamin B6 and carbohydrates",
        "storage": "Keep unripe bananas at room temperature. Refrigerate ripe bananas if needed; the peel may darken."
    },
    "Guava": {
        "emoji": "🍈",
        "about": "A fruit known for its vitamin C and dietary fibre content.",
        "nutrients": "Vitamin C, fibre and folate",
        "storage": "Allow unripe guavas to ripen at room temperature. Refrigerate ripe fruit."
    },
    "Lemon": {
        "emoji": "🍋",
        "about": "A citrus fruit commonly used for its juice and flavour.",
        "nutrients": "Vitamin C and small amounts of potassium",
        "storage": "Store at room temperature for short periods or refrigerate to help retain freshness."
    },
    "Lime": {
        "emoji": "🟢",
        "about": "A small citrus fruit used in drinks, cooking and flavouring.",
        "nutrients": "Vitamin C and citric acid",
        "storage": "Refrigerate in a suitable container to help slow moisture loss."
    },
    "Orange": {
        "emoji": "🍊",
        "about": "A citrus fruit that is a source of vitamin C and water.",
        "nutrients": "Vitamin C, folate and fibre",
        "storage": "Keep in a cool place for short-term use or refrigerate for longer storage."
    },
    "Pomegranate": {
        "emoji": "❤️",
        "about": "A fruit containing edible juicy arils and naturally occurring plant compounds.",
        "nutrients": "Fibre, vitamin C, vitamin K and polyphenols",
        "storage": "Store whole fruit in a cool place or refrigerator. Refrigerate separated arils in a covered container."
    }
}


# ---------------------------------------------------------
# PDF REPORT
# ---------------------------------------------------------
def create_pdf_report(result):
    buffer = BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=18 * mm,
        leftMargin=18 * mm,
        topMargin=18 * mm,
        bottomMargin=18 * mm
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "AgroTitle",
        parent=styles["Title"],
        textColor=colors.HexColor("#176b3a"),
        fontSize=22,
        spaceAfter=12
    )
    body_style = ParagraphStyle(
        "AgroBody",
        parent=styles["BodyText"],
        leading=16,
        spaceAfter=8
    )

    story = [
        Paragraph("AgroVision AI", title_style),
        Paragraph("Fruit Recognition & Quality Assessment Report", styles["Heading2"]),
        Spacer(1, 8),
        Paragraph(
            "Generated on: " + result["timestamp"],
            body_style
        ),
        Spacer(1, 8)
    ]

    quality_text = result["quality"]
    if result["fruit"] == "Lemon":
        quality_text = "Not validated for Lemon (dataset limitation)"

    rows = [
        ["Analysis Field", "Result"],
        ["Detected fruit", result["fruit"]],
        ["Fruit confidence", f'{result["fruit_confidence"]:.2f}%'],
        ["Predicted quality", quality_text],
    ]

    table = Table(rows, colWidths=[65 * mm, 95 * mm])
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#176b3a")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#b7c9bd")),
        ("BACKGROUND", (0, 1), (-1, -1), colors.HexColor("#f3f8f4")),
        ("TEXTCOLOR", (0, 1), (-1, -1), colors.HexColor("#183326")),
        ("PADDING", (0, 0), (-1, -1), 9),
    ]))
    story.append(table)
    story.append(Spacer(1, 16))

    story.append(Paragraph("Top 3 fruit predictions", styles["Heading2"]))
    for item in result["top3"]:
        story.append(
            Paragraph(
                f'{item["name"]}: {item["confidence"]:.2f}%',
                body_style
            )
        )

    story.append(Spacer(1, 10))
    story.append(Paragraph("Important note", styles["Heading2"]))
    story.append(Paragraph(
        "Confidence is the model's confidence score, not a guarantee of real-world accuracy. "
        "This report is an educational project output and should not be treated as a certified "
        "food-safety inspection. Lemon quality predictions are not validated because the "
        "training dataset contained Lemon images only in the Mixed quality category.",
        body_style
    ))
    story.append(Spacer(1, 10))
    story.append(Paragraph(
        "AgroVision AI | B.Tech Biotechnology Major Project",
        body_style
    ))

    doc.build(story)
    buffer.seek(0)
    return buffer.getvalue()


# ---------------------------------------------------------
# SESSION STATE
# ---------------------------------------------------------
if "scan_history" not in st.session_state:
    st.session_state.scan_history = []

if "latest_result" not in st.session_state:
    st.session_state.latest_result = None


# ---------------------------------------------------------
# SIDEBAR
# ---------------------------------------------------------
with st.sidebar:
    st.markdown("## 🌿 AgroVision AI")
    st.caption("AI-powered fruit analysis")
    page = st.radio(
        "Navigation",
        [
            "Home & Scanner",
            "Analytics",
            "Fruit Library",
            "Scan History",
            "About Project"
        ]
    )
    st.divider()
    st.caption(f"Device: {'GPU' if torch.cuda.is_available() else 'CPU'}")
    st.caption("Model: MobileNetV3 Small")
    st.caption("Supported fruits: 7")


# ---------------------------------------------------------
# HEADER
# ---------------------------------------------------------
st.markdown("""
<div class="hero">
    <h1>🌿 AgroVision AI</h1>
    <p>AI-Powered Indian Fruit Recognition & Quality Assessment</p>
    <p class="small-muted">Upload a fruit image, explore model predictions and review the analysis.</p>
</div>
""", unsafe_allow_html=True)


# ---------------------------------------------------------
# HOME & SCANNER
# ---------------------------------------------------------
if page == "Home & Scanner":
    total_scans = len(st.session_state.scan_history)
    c1, c2, c3 = st.columns(3)
    c1.metric("Supported Fruits", "7")
    c2.metric("Total Scans This Session", total_scans)
    c3.metric("Model Architecture", "MobileNetV3")

    st.subheader("🍏 Smart Fruit Scanner")
    st.write("Upload a clear image containing one fruit for analysis.")

    uploaded_file = st.file_uploader(
        "Choose a fruit image",
        type=["jpg", "jpeg", "png"],
        help="Supported formats: JPG, JPEG and PNG"
    )

    if uploaded_file is not None:
        try:
            image = Image.open(uploaded_file).convert("RGB")
            left, right = st.columns([1, 1])

            with left:
                st.image(
                    image,
                    caption="Uploaded fruit image",
                    use_container_width=True
                )

            with right:
                st.markdown("### Ready to analyse?")
                st.write("The model will return fruit predictions and a quality classification.")
                analyse_clicked = st.button(
                    "🔍 Analyse Fruit",
                    type="primary",
                    use_container_width=True
                )

            if analyse_clicked:
                with st.spinner("Analysing image with AgroVision AI..."):
                    model = load_model()
                    input_tensor = transform(image).unsqueeze(0).to(device)

                    with torch.no_grad():
                        fruit_output, quality_output = model(input_tensor)
                        fruit_probs = torch.softmax(fruit_output, dim=1)[0]
                        quality_probs = torch.softmax(quality_output, dim=1)[0]

                    top_values, top_indices = torch.topk(fruit_probs, k=3)
                    top3 = [
                        {
                            "name": fruit_classes[index],
                            "confidence": float(value) * 100
                        }
                        for value, index in zip(
                            top_values.cpu().tolist(),
                            top_indices.cpu().tolist()
                        )
                    ]

                    fruit_idx = int(torch.argmax(fruit_probs).item())
                    quality_idx = int(torch.argmax(quality_probs).item())
                    fruit_name = fruit_classes[fruit_idx]

                    result = {
                        "fruit": fruit_name,
                        "fruit_confidence": float(fruit_probs[fruit_idx].item()) * 100,
                        "quality": quality_classes[quality_idx],
                        "quality_confidence": float(quality_probs[quality_idx].item()) * 100,
                        "top3": top3,
                        "timestamp": datetime.now().strftime("%d %b %Y, %I:%M:%S %p")
                    }

                    st.session_state.latest_result = result
                    st.session_state.scan_history.append(result)

            result = st.session_state.latest_result
            if result is not None:
                st.divider()
                st.subheader("📊 Prediction Results")
                st.success("Image analysis completed.")

                r1, r2 = st.columns(2)
                r1.metric(
                    "Detected Fruit",
                    result["fruit"],
                    f'{result["fruit_confidence"]:.2f}% confidence'
                )

                if result["fruit"] == "Lemon":
                    r2.metric("Quality Assessment", "Not validated")
                    st.warning(
                        "Lemon limitation: the training dataset contained Lemon images "
                        "only in the Mixed quality category. Good/Bad quality predictions "
                        "for Lemon are not validated, so this app does not display a "
                        "quality label for this prediction."
                    )
                else:
                    r2.metric(
                        "Predicted Quality",
                        result["quality"],
                        f'{result["quality_confidence"]:.2f}% confidence'
                    )

                st.markdown("### Top 3 Fruit Predictions")
                for item in result["top3"]:
                    st.write(
                        f'**{item["name"]}** — {item["confidence"]:.2f}%'
                    )
                    st.progress(min(100, max(0, int(item["confidence"]))))

                st.caption(
                    "Confidence is the model's score for this image. It is not the same as "
                    "verified real-world accuracy."
                )

                info = fruit_info[result["fruit"]]
                st.markdown("### Fruit Information")
                st.write(f'{info["emoji"]} **{result["fruit"]}**')
                st.write(info["about"])
                st.write(f'**Nutrients:** {info["nutrients"]}')
                st.write(f'**Storage tip:** {info["storage"]}')

                pdf_bytes = create_pdf_report(result)
                st.download_button(
                    "📄 Download Analysis Report (PDF)",
                    data=pdf_bytes,
                    file_name="AgroVision_AI_Report.pdf",
                    mime="application/pdf"
                )

        except Exception as error:
            st.error(f"Could not process this image: {error}")
            st.info("Please try another clear JPG or PNG image.")

    else:
        st.info("Upload an image to begin fruit analysis.")


# ---------------------------------------------------------
# ANALYTICS
# ---------------------------------------------------------
elif page == "Analytics":
    st.subheader("📈 Scan Analytics")
    history = st.session_state.scan_history

    if not history:
        st.info("No scans yet. Analyse a fruit image first to see analytics.")
    else:
        total = len(history)
        fruit_counts = {}
        quality_counts = {}

        for record in history:
            fruit_counts[record["fruit"]] = fruit_counts.get(record["fruit"], 0) + 1
            if record["fruit"] != "Lemon":
                quality_counts[record["quality"]] = quality_counts.get(record["quality"], 0) + 1

        a, b, c = st.columns(3)
        a.metric("Total Scans", total)
        a.metric("Different Fruits Detected", len(fruit_counts))
        b.metric("Most Detected Fruit", max(fruit_counts, key=fruit_counts.get))
        c.metric("Quality Categories", len(quality_counts))

        left, right = st.columns(2)
        with left:
            st.markdown("### Fruit-wise Scan Count")
            st.bar_chart(fruit_counts)
        with right:
            st.markdown("### Quality Prediction Count")
            if quality_counts:
                st.bar_chart(quality_counts)
            else:
                st.info("No validated quality predictions available yet.")


# ---------------------------------------------------------
# FRUIT LIBRARY
# ---------------------------------------------------------
elif page == "Fruit Library":
    st.subheader("📚 Fruit Library")
    st.write("Basic reference information for the seven fruits supported by this model.")

    selected_fruit = st.selectbox("Select a fruit", fruit_classes)
    info = fruit_info[selected_fruit]

    st.markdown(f"## {info['emoji']} {selected_fruit}")
    st.write(info["about"])
    st.markdown("**Key nutrients**")
    st.write(info["nutrients"])
    st.markdown("**General storage tip**")
    st.write(info["storage"])
    st.caption("Nutrition information is general reference content, not a laboratory analysis of the uploaded fruit.")


# ---------------------------------------------------------
# SCAN HISTORY
# ---------------------------------------------------------
elif page == "Scan History":
    st.subheader("🕘 Scan History")
    history = st.session_state.scan_history

    if not history:
        st.info("No scan history in this session yet.")
    else:
        for number, record in enumerate(reversed(history), start=1):
            with st.expander(
                f'{number}. {record["fruit"]} — {record["timestamp"]}'
            ):
                st.write(
                    f'Fruit confidence: {record["fruit_confidence"]:.2f}%'
                )
                if record["fruit"] == "Lemon":
                    st.write("Quality: Not validated for Lemon")
                else:
                    st.write(
                        f'Quality: {record["quality"]} '
                        f'({record["quality_confidence"]:.2f}%)'
                    )
                st.write("Top 3 predictions:")
                for item in record["top3"]:
                    st.write(f'- {item["name"]}: {item["confidence"]:.2f}%')

        if st.button("Clear Session History"):
            st.session_state.scan_history = []
            st.session_state.latest_result = None
            st.rerun()

        csv_rows = ["Timestamp,Fruit,Fruit Confidence,Quality,Quality Confidence"]
        for record in history:
            quality = "Not validated for Lemon" if record["fruit"] == "Lemon" else record["quality"]
            quality_conf = "" if record["fruit"] == "Lemon" else f'{record["quality_confidence"]:.2f}'
            csv_rows.append(
                f'{record["timestamp"]},{record["fruit"]},'
                f'{record["fruit_confidence"]:.2f},{quality},{quality_conf}'
            )
        st.download_button(
            "⬇️ Download History (CSV)",
            data="\n".join(csv_rows),
            file_name="AgroVision_AI_Scan_History.csv",
            mime="text/csv"
        )
        st.caption("History is stored only for the current Streamlit session. It resets when the session ends.")


# ---------------------------------------------------------
# ABOUT PROJECT
# ---------------------------------------------------------
elif page == "About Project":
    st.subheader("🧪 About AgroVision AI")
    st.write(
        "AgroVision AI is an educational B.Tech Biotechnology major project "
        "that uses deep learning to recognise selected fruit categories and "
        "estimate visual quality classes from uploaded images."
    )

    st.markdown("### Model Details")
    details = {
        "Model architecture": "MobileNetV3 Small",
        "Learning framework": "PyTorch",
        "Application framework": "Streamlit",
        "Input image size": "224 × 224 pixels",
        "Fruit classes": "Apple, Banana, Guava, Lemon, Lime, Orange, Pomegranate",
        "Quality classes": "Bad, Good, Mixed",
        "Inference device": str(device).upper()
    }
    for key, value in details.items():
        st.write(f"**{key}:** {value}")

    st.markdown("### Dataset and Model Limitations")
    st.write(
        "The model was trained using the FruitNet dataset. The reported training "
        "and validation metrics should be presented with their evaluation method "
        "and must not be treated as a guarantee of performance on every real-world image."
    )
    st.warning(
        "Lemon is a known dataset limitation: the training data available for Lemon "
        "contained only the Mixed quality category. Therefore, Good/Bad quality "
        "predictions for Lemon are not validated."
    )
    st.info(
        "This application provides an educational image-based estimate. It does not "
        "measure taste, internal spoilage, pesticide residues, microbes or food safety."
    )

    st.markdown("### Project Footer")
    st.caption("AgroVision AI | B.Tech Biotechnology ")
