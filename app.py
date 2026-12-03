import streamlit as st
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import pandas as pd
import io
import csv
from datetime import datetime
from collections import Counter

# =========================================================
# AgroVision AI | Fruit Recognition & Visual Quality Assessment
# =========================================================

st.set_page_config(
    page_title="AgroVision AI",
    page_icon="🍃",
    layout="wide",
    initial_sidebar_state="expanded"
)

MODEL_PATH = "agrovision_model.pth"
UNKNOWN_THRESHOLD = 90.0

FRUIT_CLASSES = [
    "Apple", "Banana", "Guava", "Lemon",
    "Lime", "Orange", "Pomegranate"
]
QUALITY_CLASSES = ["Bad", "Good", "Mixed"]

FRUIT_INFO = {
    "Apple": {
        "description": "A widely consumed fruit containing dietary fibre and vitamin C.",
        "nutrition": "Fibre, vitamin C and polyphenols",
        "storage": "Store in a cool place or refrigerate for longer freshness."
    },
    "Banana": {
        "description": "A soft fruit and source of carbohydrates and potassium.",
        "nutrition": "Carbohydrates, potassium and vitamin B6",
        "storage": "Keep at room temperature until ripe."
    },
    "Guava": {
        "description": "A tropical fruit known for its vitamin C and dietary fibre.",
        "nutrition": "Vitamin C, fibre and antioxidants",
        "storage": "Keep at room temperature to ripen; refrigerate when ripe."
    },
    "Lemon": {
        "description": "A citrus fruit commonly used for its acidic juice and flavour.",
        "nutrition": "Vitamin C and citric acid",
        "storage": "Refrigerate to help retain freshness."
    },
    "Lime": {
        "description": "A small citrus fruit used in beverages and cooking.",
        "nutrition": "Vitamin C and citric acid",
        "storage": "Store in a cool place or refrigerate."
    },
    "Orange": {
        "description": "A citrus fruit and a familiar source of vitamin C.",
        "nutrition": "Vitamin C, fibre and folate",
        "storage": "Refrigerate for longer storage."
    },
    "Pomegranate": {
        "description": "A fruit containing edible juicy seeds called arils.",
        "nutrition": "Fibre and polyphenol antioxidants",
        "storage": "Store whole fruit in a cool place or refrigerate."
    }
}

# ------------------------- Styling -------------------------

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background: linear-gradient(135deg, #071b16, #0b2920, #102f25);
    color: #f4fff6;
}

[data-testid="stHeader"] {
    background: rgba(7, 27, 22, 0.95);
}

[data-testid="stSidebar"] {
    background: #081f19;
    min-width: 260px;
    border-right: 1px solid #315b45;
}

[data-testid="stSidebar"] * {
    color: #f2fff5 !important;
    font-size: 15px;
}

h1, h2, h3, h4 {
    color: #f4fff5 !important;
    font-weight: 800 !important;
    line-height: 1.35 !important;
}

p, label, .stMarkdown, .stCaption {
    color: #e1f0e5 !important;
    font-size: 16px !important;
    line-height: 1.65 !important;
}

.hero {
    padding: 34px;
    border: 1px solid #477d5b;
    border-radius: 22px;
    background: linear-gradient(120deg, #176b43, #0b3023);
    margin-bottom: 28px;
    box-shadow: 0 8px 28px rgba(0,0,0,.22);
}

.hero-kicker {
    color: #c6f5d1;
    font-size: 14px;
    font-weight: 700;
    letter-spacing: 2px;
    text-transform: uppercase;
}

.hero-title {
    font-size: 42px;
    font-weight: 800;
    margin: 10px 0;
    color: #ffffff;
}

.hero-sub {
    color: #e0f4e5;
    font-size: 18px;
}

.metric-card, .info-card {
    background: #153e2d;
    border: 1px solid #477d5b;
    border-radius: 16px;
    padding: 20px;
    margin: 10px 0;
}

.metric-label {
    color: #c4e6ce;
    font-size: 14px;
    font-weight: 700;
}

.metric-value {
    color: #ffffff;
    font-size: 30px;
    font-weight: 800;
    margin-top: 8px;
}

.small-muted {
    color: #d1e8d7;
    font-size: 14px;
}

div.stButton > button,
div.stDownloadButton > button {
    background: #a7edb6;
    color: #082719 !important;
    border: none;
    border-radius: 12px;
    min-height: 48px;
    font-size: 16px;
    font-weight: 800;
    padding: 10px 20px;
    width: 100%;
}

div.stButton > button:hover,
div.stDownloadButton > button:hover {
    background: #d0f8d8;
    color: #082719 !important;
    border: 1px solid #ffffff;
}

[data-testid="stFileUploader"] {
    background: #153e2d;
    border: 2px dashed #8bd9a0;
    border-radius: 16px;
    padding: 18px;
}

[data-testid="stFileUploader"] * {
    color: #ffffff !important;
    font-size: 15px !important;
}

[data-testid="stMetric"] {
    background: #153e2d;
    border: 1px solid #477d5b;
    border-radius: 14px;
    padding: 16px;
}

[data-testid="stMetricLabel"] {
    color: #d5eddb !important;
    font-size: 15px !important;
}

[data-testid="stMetricValue"] {
    color: #ffffff !important;
    font-size: 28px !important;
}

[data-testid="stImage"] img {
    border-radius: 16px;
}

.stAlert {
    border-radius: 12px;
}

hr {
    border-color: #477d5b;
    margin: 25px 0;
}

@media (max-width: 768px) {
    .hero {
        padding: 22px;
    }

    .hero-title {
        font-size: 30px;
    }

    .hero-sub {
        font-size: 15px;
    }

    h1 {
        font-size: 28px !important;
    }

    h2 {
        font-size: 24px !important;
    }
}
</style>
""", unsafe_allow_html=True)


# ------------------------- Model -------------------------

class AgroVisionModel(nn.Module):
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
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = AgroVisionModel().to(device)
    checkpoint = torch.load(MODEL_PATH, map_location=device)
    if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        state_dict = checkpoint["state_dict"]
    elif isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
    else:
        state_dict = checkpoint

    # Handle checkpoints saved from DataParallel.
    state_dict = {
        key.replace("module.", "", 1) if key.startswith("module.") else key: value
        for key, value in state_dict.items()
    }
    model.load_state_dict(state_dict, strict=True)
    model.eval()
    return model, device

TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

def analyse_image(image, model, device):
    image = image.convert("RGB")
    tensor = TRANSFORM(image).unsqueeze(0).to(device)

    with torch.no_grad():
        fruit_logits, quality_logits = model(tensor)
        fruit_probs = torch.softmax(fruit_logits, dim=1)[0]
        quality_probs = torch.softmax(quality_logits, dim=1)[0]

    fruit_values, fruit_indices = torch.topk(fruit_probs, k=3)
    top_fruit = FRUIT_CLASSES[int(fruit_indices[0])]
    fruit_confidence = float(fruit_values[0]) * 100
    is_unknown = fruit_confidence < UNKNOWN_THRESHOLD

    quality_values, quality_indices = torch.topk(quality_probs, k=3)
    quality_name = QUALITY_CLASSES[int(quality_indices[0])]
    quality_confidence = float(quality_values[0]) * 100

    return {
        "fruit": "Unknown / Unsupported Fruit" if is_unknown else top_fruit,
        "predicted_fruit": top_fruit,
        "fruit_confidence": fruit_confidence,
        "quality": None if is_unknown else quality_name,
        "quality_confidence": None if is_unknown else quality_confidence,
        "is_unknown": is_unknown,
        "top_fruits": [
            (FRUIT_CLASSES[int(i)], float(v) * 100)
            for v, i in zip(fruit_values, fruit_indices)
        ],
        "top_qualities": [
            (QUALITY_CLASSES[int(i)], float(v) * 100)
            for v, i in zip(quality_values, quality_indices)
        ],
        "timestamp": datetime.now().strftime("%d %b %Y, %I:%M %p")
    }

# ------------------------- Session state -------------------------

if "history" not in st.session_state:
    st.session_state.history = []

# ------------------------- PDF report -------------------------

def create_pdf_report(result):
    try:
        from reportlab.lib.pagesizes import A4
        from reportlab.lib import colors
        from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
        from reportlab.lib.units import mm
        from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
    except ImportError:
        return None

    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer, pagesize=A4,
        rightMargin=18 * mm, leftMargin=18 * mm,
        topMargin=18 * mm, bottomMargin=18 * mm
    )
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "AgroTitle", parent=styles["Title"],
        textColor=colors.HexColor("#176b43"),
        fontSize=22, leading=28, spaceAfter=8
    )
    subtitle_style = ParagraphStyle(
        "AgroSubtitle", parent=styles["Normal"],
        textColor=colors.HexColor("#4b6355"),
        fontSize=9, leading=13
    )
    story = [
        Paragraph("AgroVision AI", title_style),
        Paragraph("Fruit Recognition & Visual Quality Assessment Report", subtitle_style),
        Spacer(1, 12)
    ]

    rows = [
        ["Report field", "Result"],
        ["Date and time", result["timestamp"]],
        ["Fruit prediction", result["fruit"]],
        ["Fruit confidence", f'{result["fruit_confidence"]:.2f}%']
    ]
    if result["is_unknown"]:
        rows.append(["Quality assessment", "Not generated for unsupported/low-confidence image"])
    else:
        rows.extend([
            ["Visual quality category", result["quality"]],
            ["Quality confidence", f'{result["quality_confidence"]:.2f}%']
        ])
        if result["predicted_fruit"] == "Lemon":
            rows.append(["Lemon limitation", "Quality output is not validated; training data contained only Mixed Lemon samples."])

    table = Table(rows, colWidths=[58 * mm, 105 * mm])
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#176b43")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#c8d8cd")),
        ("BACKGROUND", (0, 1), (-1, -1), colors.HexColor("#f4f8f5")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("PADDING", (0, 0), (-1, -1), 8)
    ]))
    story.extend([table, Spacer(1, 16)])
    story.append(Paragraph("Top fruit predictions", styles["Heading2"]))
    for name, confidence in result["top_fruits"]:
        story.append(Paragraph(f"{name}: {confidence:.2f}%", styles["Normal"]))
    story.append(Spacer(1, 12))
    story.append(Paragraph(
        "Disclaimer: AgroVision AI is an academic prototype that classifies visible image patterns. "
        "It does not certify food safety, detect chemical contamination, or replace expert inspection.",
        subtitle_style
    ))
    doc.build(story)
    buffer.seek(0)
    return buffer.getvalue()

# ------------------------- Sidebar and header -------------------------

with st.sidebar:
    st.markdown("## 🍃 AgroVision AI")
    st.caption("Smart fruit recognition system")
    page = st.radio(
        "NAVIGATION",
        ["Home & Scanner", "Analytics", "Fruit Library", "Scan History", "About Project"]
    )
    st.markdown("---")
    st.markdown("**Model information**")
    st.caption("Architecture: MobileNetV3 Small")
    st.caption("Fruit classes: 7")
    st.caption("Quality classes: 3")
    st.caption(f"Unknown threshold: {UNKNOWN_THRESHOLD:.0f}%")
    st.markdown("---")
    st.caption("B.Tech Biotechnology | Academic Prototype")

st.markdown("""
<div class="hero">
  <div class="hero-kicker">AI-powered agriculture technology</div>
  <div class="hero-title">AgroVision AI</div>
  <div class="hero-sub">Fruit Recognition & Visual Quality Assessment</div>
</div>
""", unsafe_allow_html=True)

# ------------------------- Load model -------------------------

try:
    model, device = load_model()
    model_ready = True
except FileNotFoundError:
    model_ready = False
    st.error(f"Model file not found: {MODEL_PATH}. Please ensure it exists in the GitHub repository.")
except Exception as error:
    model_ready = False
    st.error("The model could not be loaded. Check that agrovision_model.pth matches the current model architecture.")
    st.exception(error)

if model_ready:
    st.caption(f"Model status: Ready  •  Device: {str(device).upper()}")

# ------------------------- Home & Scanner -------------------------

if page == "Home & Scanner":
    st.subheader("🍎 Fruit Scanner")
    st.write("Upload a clear image of one fruit. The model will predict the fruit category and its visual quality class.")

    uploaded_file = st.file_uploader(
        "Upload fruit image",
        type=["jpg", "jpeg", "png", "webp"],
        help="Use a clear image with one fruit visible."
    )

    if uploaded_file is not None and model_ready:
        try:
            image = Image.open(uploaded_file).convert("RGB")
            left, right = st.columns([1, 1.15], gap="large")
            with left:
                st.image(image, caption="Uploaded fruit image", use_container_width=True)
                analyse_button = st.button("Analyse Fruit", type="primary", use_container_width=True)
            with right:
                st.markdown("### Analysis result")
                if analyse_button:
                    with st.spinner("Analysing image..."):
                        result = analyse_image(image, model, device)
                    st.session_state.latest_result = result
                    st.session_state.history.append(result)

                result = st.session_state.get("latest_result")
                if result:
                    if result["is_unknown"]:
                        st.warning("Unknown / Unsupported Fruit")
                        st.metric("Top fruit match", result["predicted_fruit"])
                        st.metric("Model confidence", f'{result["fruit_confidence"]:.2f}%')
                        st.info("The top prediction is below the 90% confidence threshold. Quality assessment has been withheld.")
                    else:
                        st.success(f'Predicted fruit: {result["fruit"]}')
                        c1, c2 = st.columns(2)
                        c1.metric("Fruit confidence", f'{result["fruit_confidence"]:.2f}%')
                        c2.metric("Visual quality", result["quality"])
                        st.metric("Quality confidence", f'{result["quality_confidence"]:.2f}%')

                        if result["predicted_fruit"] == "Lemon":
                            st.warning("Lemon limitation: the training data contained only Mixed Lemon samples. Lemon quality predictions are not validated.")

                    with st.expander("View top 3 fruit predictions"):
                        for name, confidence in result["top_fruits"]:
                            st.write(f"**{name}** — {confidence:.2f}%")
                    if not result["is_unknown"]:
                        with st.expander("View quality class scores"):
                            for name, confidence in result["top_qualities"]:
                                st.write(f"**{name}** — {confidence:.2f}%")

                    pdf_data = create_pdf_report(result)
                    if pdf_data:
                        st.download_button(
                            "📄 Download PDF Report",
                            data=pdf_data,
                            file_name="AgroVision_AI_Report.pdf",
                            mime="application/pdf",
                            use_container_width=True
                        )
                    else:
                        st.info("PDF export needs the reportlab package. Add reportlab to requirements.txt if it is missing.")
        except Exception as error:
            st.error("The uploaded image could not be processed.")
            st.exception(error)
    elif uploaded_file is not None and not model_ready:
        st.error("Model is not ready. Resolve the model-loading error shown above.")

    st.markdown("---")
    st.markdown("### Supported fruit categories")
    cols = st.columns(7)
    for col, fruit in zip(cols, FRUIT_CLASSES):
        with col:
            st.markdown(f"<div class='metric-card'><div class='metric-value' style='font-size:15px'>{fruit}</div></div>", unsafe_allow_html=True)

# ------------------------- Analytics -------------------------

elif page == "Analytics":
    st.subheader("📊 Scan Analytics")
    history = st.session_state.history

    if not history:
        st.info("No scans yet. Analyse a fruit image in Home & Scanner to populate analytics.")
    else:
        total = len(history)
        unknown_count = sum(1 for item in history if item["is_unknown"])
        known = [item for item in history if not item["is_unknown"]]
        fruit_counts = Counter(item["fruit"] for item in history)
        quality_counts = Counter(item["quality"] for item in known if item["quality"] is not None)

        c1, c2, c3 = st.columns(3)
        c1.markdown(f"<div class='metric-card'><div class='metric-label'>Total scans</div><div class='metric-value'>{total}</div></div>", unsafe_allow_html=True)
        c2.markdown(f"<div class='metric-card'><div class='metric-label'>Supported predictions</div><div class='metric-value'>{len(known)}</div></div>", unsafe_allow_html=True)
        c3.markdown(f"<div class='metric-card'><div class='metric-label'>Unknown / unsupported</div><div class='metric-value'>{unknown_count}</div></div>", unsafe_allow_html=True)

        st.markdown("### Fruit prediction distribution")
        fruit_df = pd.DataFrame(fruit_counts.items(), columns=["Fruit", "Scans"]).sort_values("Scans", ascending=False)
        st.bar_chart(fruit_df.set_index("Fruit"))

        st.markdown("### Visual quality distribution")
        if quality_counts:
            quality_df = pd.DataFrame(quality_counts.items(), columns=["Quality", "Scans"])
            st.bar_chart(quality_df.set_index("Quality"))
        else:
            st.info("No supported quality predictions available yet.")

        st.caption("Analytics are based only on scans in this browser session; they are not stored in a permanent database.")

# ------------------------- Fruit Library -------------------------

elif page == "Fruit Library":
    st.subheader("📚 Fruit Library")
    st.write("Explore the fruit categories supported by the current model.")
    for fruit in FRUIT_CLASSES:
        info = FRUIT_INFO[fruit]
        with st.expander(f"🍃 {fruit}"):
            st.write(info["description"])
            st.write(f"**Nutritional highlights:** {info['nutrition']}")
            st.write(f"**Storage tip:** {info['storage']}")
            if fruit == "Lemon":
                st.warning("Dataset limitation: Lemon samples were available only in the Mixed quality class. Lemon quality predictions are not validated.")

# ------------------------- Scan History -------------------------

elif page == "Scan History":
    st.subheader("🕘 Scan History")
    history = st.session_state.history
    if not history:
        st.info("Your scan history will appear here after you analyse images.")
    else:
        history_rows = []
        for index, item in enumerate(history, start=1):
            history_rows.append({
                "Scan": index,
                "Date & Time": item["timestamp"],
                "Fruit Prediction": item["fruit"],
                "Fruit Confidence (%)": round(item["fruit_confidence"], 2),
                "Quality": item["quality"] if item["quality"] else "Not assessed",
                "Quality Confidence (%)": round(item["quality_confidence"], 2) if item["quality_confidence"] is not None else "—"
            })
        history_df = pd.DataFrame(history_rows)
        st.dataframe(history_df, use_container_width=True, hide_index=True)

        csv_buffer = io.StringIO()
        history_df.to_csv(csv_buffer, index=False, quoting=csv.QUOTE_MINIMAL)
        st.download_button(
            "⬇️ Export Scan History (CSV)",
            data=csv_buffer.getvalue(),
            file_name="AgroVision_AI_Scan_History.csv",
            mime="text/csv"
        )

        if st.button("Clear session scan history"):
            st.session_state.history = []
            if "latest_result" in st.session_state:
                del st.session_state.latest_result
            st.rerun()

# ------------------------- About Project -------------------------

elif page == "About Project":
    st.subheader("ℹ️ About AgroVision AI")
    st.markdown("""
    **AgroVision AI** is an academic prototype developed to demonstrate how deep learning can be used
    for fruit recognition and image-based visual quality classification.

    **Technology stack**
    - Python
    - PyTorch
    - MobileNetV3 Small
    - Torchvision
    - Streamlit
    - Pillow
    - ReportLab for PDF reports

    **Model design**
    - Shared MobileNetV3 Small feature extractor
    - Fruit classification head: 7 classes
    - Visual quality classification head: 3 classes (Bad, Good, Mixed)

    **Supported fruit classes**
    Apple, Banana, Guava, Lemon, Lime, Orange and Pomegranate.
    """)

    st.markdown("### Important limitations")
    st.warning("""
    - This application predicts visual patterns from an image; it does not test chemical composition or food safety.
    - The 90% threshold is a basic confidence filter, not a guaranteed unknown-object detector. Unsupported images may still receive high confidence, and valid fruit images may be rejected.
    - Lemon quality predictions are not validated because the dataset contained only Mixed Lemon samples.
    - Scan history and analytics are session-based and are cleared when the session resets.
    - Results should not replace expert inspection, laboratory testing or food-safety certification.
    """)

st.markdown("---")
st.markdown(
    "<div style='text-align:center;color:#a9cdb3;font-size:12px'>"
    "AgroVision AI • Academic Project Prototype • Built with Python, PyTorch & Streamlit"
    "</div>",
    unsafe_allow_html=True
)
