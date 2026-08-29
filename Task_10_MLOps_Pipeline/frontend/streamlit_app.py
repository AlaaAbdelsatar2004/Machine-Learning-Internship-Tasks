import streamlit as st
import requests
from PIL import Image, ImageDraw, ImageFont
import io


# ============================================================
# Configuration
# ============================================================

API_URL = "http://127.0.0.1:8000/predict"


# ============================================================
# Page Configuration
# ============================================================

st.set_page_config(
    page_title="Traffic Sign Detection",
    page_icon="🚦",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ============================================================
# Custom CSS
# ============================================================

st.markdown(
    """
    <style>

    /* =========================
       Main Background
       ========================= */

    .stApp {
        background:
            linear-gradient(
                135deg,
                #0f172a 0%,
                #111827 50%,
                #172554 100%
            );
        color: #f8fafc;
    }


    /* =========================
       Main Container
       ========================= */

    .block-container {
        padding-top: 2rem;
        padding-bottom: 3rem;
        max-width: 1200px;
    }


    /* =========================
       Main Title
       ========================= */

    .main-title {
        font-size: 42px;
        font-weight: 800;
        color: #f8fafc;
        margin-bottom: 5px;
    }

    .subtitle {
        font-size: 17px;
        color: #cbd5e1;
        margin-bottom: 30px;
    }


    /* =========================
       Cards
       ========================= */

    .info-card {
        background: rgba(30, 41, 59, 0.85);
        border: 1px solid rgba(148, 163, 184, 0.2);
        border-radius: 16px;
        padding: 20px;
        margin-bottom: 20px;
        box-shadow: 0 8px 25px rgba(0, 0, 0, 0.25);
    }


    .stat-card {
        background:
            linear-gradient(
                135deg,
                #1e3a8a,
                #2563eb
            );
        border-radius: 16px;
        padding: 20px;
        text-align: center;
        color: white;
        box-shadow: 0 8px 25px rgba(37, 99, 235, 0.25);
    }

    .stat-number {
        font-size: 34px;
        font-weight: 800;
    }

    .stat-label {
        font-size: 14px;
        color: #dbeafe;
    }


    /* =========================
       Section Titles
       ========================= */

    .section-title {
        font-size: 24px;
        font-weight: 700;
        color: #e0f2fe;
        margin-top: 25px;
        margin-bottom: 15px;
    }


    /* =========================
       Upload Area
       ========================= */

    [data-testid="stFileUploader"] {
        background: rgba(30, 41, 59, 0.75);
        border: 2px dashed #38bdf8;
        border-radius: 16px;
        padding: 15px;
    }


    /* =========================
       Predict Button
       ========================= */

    .stButton > button {
        width: 100%;
        border-radius: 12px;
        border: none;
        padding: 12px 20px;
        font-size: 17px;
        font-weight: 700;

        background:
            linear-gradient(
                90deg,
                #2563eb,
                #06b6d4
            );

        color: white;

        box-shadow:
            0 6px 20px
            rgba(6, 182, 212, 0.25);

        transition: all 0.2s ease;
    }

    .stButton > button:hover {
        transform: translateY(-2px);

        box-shadow:
            0 10px 25px
            rgba(6, 182, 212, 0.35);
    }


    /* =========================
       Expander
       ========================= */

    [data-testid="stExpander"] {
        background: rgba(30, 41, 59, 0.75);
        border: 1px solid rgba(148, 163, 184, 0.2);
        border-radius: 12px;
        margin-bottom: 10px;
    }


    /* =========================
       Sidebar
       ========================= */

    [data-testid="stSidebar"] {
        background:
            linear-gradient(
                180deg,
                #0f172a,
                #172554
            );
    }

    [data-testid="stSidebar"] * {
        color: #e2e8f0;
    }


    /* =========================
       Success / Info messages
       ========================= */

    .success-box {
        background: rgba(16, 185, 129, 0.12);
        border: 1px solid rgba(16, 185, 129, 0.35);
        color: #a7f3d0;
        padding: 15px;
        border-radius: 12px;
        margin: 15px 0;
    }

    </style>
    """,
    unsafe_allow_html=True
)


# ============================================================
# Sidebar
# ============================================================

with st.sidebar:

    st.markdown(
        """
        <div style="
            text-align:center;
            font-size:55px;
            margin-bottom:10px;
        ">
            🚦
        </div>
        """,
        unsafe_allow_html=True
    )

    st.markdown(
        """
        <h2 style="text-align:center;">
            Traffic Sign AI
        </h2>
        """,
        unsafe_allow_html=True
    )

    st.markdown("---")

    st.markdown("### 🧠 Model")

    st.write("YOLO Traffic Sign Detector")

    st.markdown("### ⚡ API")

    st.code(
        "POST /predict",
        language="text"
    )

    st.markdown("### 📁 Supported Images")

    st.write("JPG")
    st.write("JPEG")
    st.write("PNG")

    st.markdown("---")

    st.caption(
        "End-to-End MLOps Pipeline"
    )

    st.caption(
        "FastAPI + Docker + YOLO + Streamlit"
    )


# ============================================================
# Header
# ============================================================

st.markdown(
    '<div class="main-title">🚦 Traffic Sign Detection</div>',
    unsafe_allow_html=True
)

st.markdown(
    """
    <div class="subtitle">
        Upload a road image and let the YOLO model detect
        traffic signs automatically.
    </div>
    """,
    unsafe_allow_html=True
)


# ============================================================
# Upload Section
# ============================================================

st.markdown(
    '<div class="section-title">📤 Upload Image</div>',
    unsafe_allow_html=True
)

uploaded_file = st.file_uploader(
    "Choose a road image",
    type=["jpg", "jpeg", "png"],
    help="Upload a JPG, JPEG, or PNG image."
)


# ============================================================
# Main Logic
# ============================================================

if uploaded_file is not None:

    # --------------------------------------------------------
    # Read Image
    # --------------------------------------------------------

    image_bytes = uploaded_file.getvalue()

    try:

        original_image = Image.open(
            io.BytesIO(image_bytes)
        ).convert("RGB")

    except Exception:

        st.error(
            "❌ Invalid image file."
        )

        st.stop()


    # --------------------------------------------------------
    # Image Information
    # --------------------------------------------------------

    width, height = original_image.size

    col1, col2, col3 = st.columns(3)

    with col1:

        st.markdown(
            f"""
            <div class="stat-card">
                <div class="stat-number">
                    🖼️
                </div>
                <div class="stat-label">
                    Image Uploaded
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

    with col2:

        st.markdown(
            f"""
            <div class="stat-card">
                <div class="stat-number">
                    {width}
                </div>
                <div class="stat-label">
                    Image Width
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

    with col3:

        st.markdown(
            f"""
            <div class="stat-card">
                <div class="stat-number">
                    {height}
                </div>
                <div class="stat-label">
                    Image Height
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )


    # --------------------------------------------------------
    # Original Image
    # --------------------------------------------------------

    st.markdown(
        '<div class="section-title">🖼️ Original Image</div>',
        unsafe_allow_html=True
    )

    st.image(
        original_image,
        use_container_width=True
    )


    # --------------------------------------------------------
    # Predict Button
    # --------------------------------------------------------

    st.markdown("<br>", unsafe_allow_html=True)

    if st.button(
        "🔍 Detect Traffic Signs",
        type="primary"
    ):

        with st.spinner(
            "🤖 Running YOLO object detection..."
        ):

            try:

                response = requests.post(
                    API_URL,
                    files={
                        "file": (
                            uploaded_file.name,
                            image_bytes,
                            uploaded_file.type
                        )
                    },
                    timeout=120
                )

            except requests.exceptions.ConnectionError:

                st.error(
                    "❌ Could not connect to FastAPI."
                )

                st.info(
                    "Make sure the Docker container "
                    "is running on port 8000."
                )

                st.stop()

            except requests.exceptions.Timeout:

                st.error(
                    "⏳ Request timed out."
                )

                st.stop()

            except requests.exceptions.RequestException as e:

                st.error(
                    f"❌ Request failed: {e}"
                )

                st.stop()


        # ====================================================
        # Successful Response
        # ====================================================

        if response.status_code == 200:

            result = response.json()

            detections = result.get(
                "detections",
                []
            )

            num_detections = result.get(
                "num_detections",
                0
            )


            # ------------------------------------------------
            # Success Message
            # ------------------------------------------------

            st.markdown(
                """
                <div class="success-box">
                    ✅ Prediction completed successfully!
                </div>
                """,
                unsafe_allow_html=True
            )


            # ------------------------------------------------
            # Detection Count
            # ------------------------------------------------

            st.markdown(
                f"""
                <div class="stat-card">
                    <div class="stat-number">
                        {num_detections}
                    </div>
                    <div class="stat-label">
                        🚦 Traffic Signs Detected
                    </div>
                </div>
                """,
                unsafe_allow_html=True
            )


            # ------------------------------------------------
            # Create Annotated Image
            # ------------------------------------------------

            annotated_image = original_image.copy()

            draw = ImageDraw.Draw(
                annotated_image
            )


            # Font

            try:

                font = ImageFont.truetype(
                    "arial.ttf",
                    20
                )

            except Exception:

                font = ImageFont.load_default()


            # ------------------------------------------------
            # Draw Bounding Boxes
            # ------------------------------------------------

            for detection in detections:

                bbox = detection.get("bbox")

                if not bbox or len(bbox) != 4:
                    continue

                x1, y1, x2, y2 = bbox

                class_name = detection.get(
                    "class_name",
                    "unknown"
                )

                confidence = detection.get(
                    "confidence",
                    0
                )


                # Bounding box

                draw.rectangle(
                    [x1, y1, x2, y2],
                    outline="#ef4444",
                    width=5
                )


                # Label

                label = (
                    f"{class_name} "
                    f"{confidence * 100:.1f}%"
                )


                # Text size

                text_bbox = draw.textbbox(
                    (x1, y1),
                    label,
                    font=font
                )

                text_width = (
                    text_bbox[2]
                    - text_bbox[0]
                )

                text_height = (
                    text_bbox[3]
                    - text_bbox[1]
                )


                # Label position

                label_y = max(
                    0,
                    y1 - text_height - 8
                )


                # Label background

                draw.rounded_rectangle(
                    [
                        x1,
                        label_y,
                        x1 + text_width + 12,
                        label_y + text_height + 8
                    ],
                    radius=5,
                    fill="#ef4444"
                )


                # Label text

                draw.text(
                    (
                        x1 + 6,
                        label_y + 4
                    ),
                    label,
                    fill="white",
                    font=font
                )


            # =================================================
            # Detection Result
            # =================================================

            st.markdown(
                '<div class="section-title">🎯 Detection Result</div>',
                unsafe_allow_html=True
            )

            st.image(
                annotated_image,
                use_container_width=True
            )


            # =================================================
            # Detection Details
            # =================================================

            if detections:

                st.markdown(
                    '<div class="section-title">📊 Detection Details</div>',
                    unsafe_allow_html=True
                )


                for i, detection in enumerate(
                    detections,
                    start=1
                ):

                    class_id = detection.get(
                        "class_id"
                    )

                    class_name = detection.get(
                        "class_name",
                        "unknown"
                    )

                    confidence = detection.get(
                        "confidence",
                        0
                    )

                    bbox = detection.get(
                        "bbox"
                    )


                    with st.expander(
                        f"🚦 Detection {i} — {class_name}"
                    ):

                        col1, col2 = st.columns(2)

                        with col1:

                            st.write(
                                f"**Class ID:** {class_id}"
                            )

                            st.write(
                                f"**Class Name:** {class_name}"
                            )

                        with col2:

                            st.write(
                                f"**Confidence:** "
                                f"{confidence * 100:.2f}%"
                            )

                            st.write(
                                f"**Bounding Box:** {bbox}"
                            )

            else:

                st.info(
                    "🔎 No traffic signs were detected "
                    "in this image."
                )


        # ====================================================
        # API Error
        # ====================================================

        else:

            st.error(
                f"❌ API returned status code "
                f"{response.status_code}"
            )

            try:

                error_details = response.json()

                st.json(
                    error_details
                )

            except Exception:

                st.write(
                    response.text
                )


# ============================================================
# Footer
# ============================================================

st.markdown(
    """
    <br><br>
    <hr>

    <div style="
        text-align:center;
        color:#94a3b8;
        font-size:13px;
    ">

        🚦 Traffic Sign Detection API
        <br>
        FastAPI • Docker • YOLO • Streamlit

    </div>
    """,
    unsafe_allow_html=True
)