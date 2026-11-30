
import streamlit as st
import cv2
import os
import base64
import tempfile
import io

from pathlib import Path
from PIL import Image
from ultralytics import YOLO


# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="WILDGUARD AI | Wildlife Detection",
    page_icon="🐾",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "best.pt"
BACKGROUND_PATH = BASE_DIR / "wildlife_bg.jpg"


# ==========================================
# 2. WILDLIFE BACKGROUND THEME
# ==========================================

if BACKGROUND_PATH.exists():

    with open(BACKGROUND_PATH, "rb") as image_file:

        encoded_image = base64.b64encode(
            image_file.read()
        ).decode()

    background_css = f"""
        background:
            linear-gradient(
                rgba(3, 25, 17, 0.48),
                rgba(5, 35, 24, 0.58)
            ),
            url("data:image/jpeg;base64,{encoded_image}");

        background-size: cover;
        background-position: center;
        background-attachment: fixed;
        background-repeat: no-repeat;
    """

else:

    background_css = """
        background: linear-gradient(
            135deg,
            #071F18,
            #123D2E,
            #1B4935
        );
    """


# ==========================================
# 3. CUSTOM CSS
# ==========================================

st.markdown(f"""
<style>

/* Main background */

.stApp {{
    {background_css}
    color: #FFFFFF;
}}

/* Sidebar */

[data-testid="stSidebar"] {{
    background: linear-gradient(
        180deg,
        #09271E,
        #174331
    );

    border-right: 1px solid #477B54;
}}

/* Main headings */

h1, h2, h3 {{
    color: #D5F5D1 !important;
}}

/* Application title */

.main-title {{
    text-align: center;
    color: #C8F7B8;
    font-size: 46px;
    font-weight: 900;
    letter-spacing: 4px;
    text-shadow: 2px 2px 12px #000000;
}}

/* Subtitle */

.sub-title {{
    text-align: center;
    color: #FFFFFF;
    font-size: 18px;
    margin-bottom: 25px;
    text-shadow: 1px 1px 8px #000000;
}}

/* Buttons */

.stButton > button {{
    background: linear-gradient(
        90deg,
        #176B42,
        #35A765
    );

    color: #FFFFFF !important;
    border: 1px solid #A5D6A7;
    border-radius: 10px;
    font-weight: bold;
    padding: 10px 20px;
}}

.stButton > button:hover {{
    background: #43A66A;
    color: #FFFFFF !important;
    border: 1px solid white;
}}

/* Download buttons */

.stDownloadButton > button {{
    background: #218C50;
    color: #FFFFFF !important;
    border-radius: 10px;
    border: 1px solid #A5D6A7;
    font-weight: bold;
}}

/* =====================================
   UPLOAD AREA - WHITE BACKGROUND
===================================== */

[data-testid="stFileUploader"] {{
    background-color: #FFFFFF !important;
    border: 2px solid #A5D6A7 !important;
    border-radius: 15px !important;
    padding: 20px !important;
}}

/* Upload label - BLACK */

[data-testid="stFileUploader"] label,
[data-testid="stFileUploader"] label *,
[data-testid="stFileUploader"] p {{
    color: #000000 !important;
    font-weight: bold !important;
}}

/* Drag and drop area */

[data-testid="stFileUploaderDropzone"] {{
    background-color: #FFFFFF !important;
    border: 2px dashed #2E7D32 !important;
    border-radius: 12px !important;
}}

/* Upload instructions - BLACK */

[data-testid="stFileUploaderDropzoneInstructions"],
[data-testid="stFileUploaderDropzoneInstructions"] *,
[data-testid="stFileUploaderDropzone"] span,
[data-testid="stFileUploaderDropzone"] small,
[data-testid="stFileUploaderDropzone"] p {{
    color: #000000 !important;
    opacity: 1 !important;
}}

/* Browse files button - GREEN */

[data-testid="stFileUploader"] button {{
    background-color: #176B42 !important;
    color: #FFFFFF !important;
    border: 1px solid #176B42 !important;
    border-radius: 8px !important;
    font-weight: bold !important;
}}

[data-testid="stFileUploader"] button:hover {{
    background-color: #35A765 !important;
    color: #FFFFFF !important;
}}

/* Uploaded filename - BLACK */

[data-testid="stFileUploaderFileName"],
[data-testid="stFileUploader"] small,
[data-testid="stFileUploader"] span {{
    color: #000000 !important;
}}

/* General text */

.stApp p,
.stApp label {{
    color: #FFFFFF;
}}

/* Divider */

hr {{
    border-color: #65976A;
}}

</style>
""", unsafe_allow_html=True)


# ==========================================
# 4. APPLICATION TITLE
# ==========================================

st.markdown("""
<div class="main-title">
    🐾 WILDGUARD AI 🌿
</div>

<div class="sub-title">
    Intelligent Wildlife Detection System
    <br>
    AI-Powered Animal Detection from Images & Videos
</div>
""", unsafe_allow_html=True)


# ==========================================
# 5. LOAD TRAINED YOLO MODEL
# ==========================================

@st.cache_resource
def load_model(model_path):

    return YOLO(str(model_path))


if not MODEL_PATH.exists():

    st.error(
        "Trained model not found! "
        "Please place best.pt in the project folder."
    )

    st.stop()


try:

    model = load_model(MODEL_PATH)
    # st.write("YOLO Model Classes:", model.names)

except Exception as e:

    st.error(f"Model loading failed: {e}")

    st.stop()


# ==========================================
# 6. SIDEBAR - BUSINESS INFORMATION
# ==========================================

st.sidebar.markdown(
    "<h2 style='text-align:center;color:#C8F7B8;'>"
    "🐾 Wildlife Detection</h2>",
    unsafe_allow_html=True
)

st.sidebar.markdown("---")

st.sidebar.subheader("🎯 Business Problem")

st.sidebar.write("""
Wildlife entering agricultural fields,
villages, and human settlements can cause
crop damage, property loss, and safety risks.

Manually monitoring large areas using cameras
or human observation is time-consuming and
difficult.
""")

st.sidebar.markdown("---")

st.sidebar.subheader("💡 Problem Statement")

st.sidebar.write("""
Develop an AI-powered wildlife detection
system using YOLO to automatically identify
wild animals in uploaded images and videos.

The system aims to support faster wildlife
monitoring and help identify potential
wildlife presence.
""")

st.sidebar.markdown("---")


# ==========================================
# 7. DETECTION SETTINGS
# ==========================================


confidence = st.sidebar.slider(
    "Confidence Threshold",
    min_value=0.0,
    max_value=1.0,
    value=0.25,
    step=0.05
)




# ==========================================
# 8. UPLOAD IMAGE OR VIDEO
# ==========================================

st.markdown("### 🐾 Upload Image or Video")

uploaded_file = st.file_uploader(
    "Choose an image or video to detect wildlife",
    type=["jpg", "jpeg", "png", "mp4", "avi", "mov", "mkv"],
    key="wildlife_upload"
)


# ==========================================
# 9. AUTOMATIC FILE TYPE DETECTION
# ==========================================

if uploaded_file is not None:

    file_extension = Path(uploaded_file.name).suffix.lower()

    image_extensions = [".jpg", ".jpeg", ".png"]
    video_extensions = [".mp4", ".avi", ".mov", ".mkv"]

    # ======================================
    # IMAGE DETECTION
    # ======================================

    if file_extension in image_extensions:

        st.subheader("📷 Wildlife Image Analysis")

        image = Image.open(uploaded_file).convert("RGB")

        if st.button(
            "🔍 Detect Wildlife",
            use_container_width=True
        ):

            with st.spinner("Analyzing image..."):

                results = model.predict(
                    source=image,
                    conf=confidence,
                    verbose=False
                )

                result = results[0]

                annotated_image = cv2.cvtColor(
                    result.plot(),
                    cv2.COLOR_BGR2RGB
                )

            # Display original and analysed images

            col1, col2 = st.columns(2, gap="large")

            with col1:

                st.markdown("### 🖼️ Original Image")

                st.image(
                    image,
                    use_container_width=True
                )

            with col2:

                st.markdown("### 🐾 Analysed Image")

                st.image(
                    annotated_image,
                    use_container_width=True
                )

            # Detection details

            st.markdown("---")
            st.subheader("📊 Detection Results")

            if result.boxes is not None and len(result.boxes) > 0:

                st.success(
                    f"{len(result.boxes)} animal detection(s) found!"
                )

                for box in result.boxes:

                    class_id = int(box.cls[0])
                    score = float(box.conf[0])

                    animal = model.names[class_id]

                    st.write(
                        f"🐾 **{animal}** "
                        f"— Confidence: **{score:.2%}**"
                    )

            else:

                st.warning("No wildlife detected.")

            # Download analysed image

            output = Image.fromarray(annotated_image)

            image_buffer = io.BytesIO()

            output.save(image_buffer, format="PNG")

            st.download_button(
                "⬇️ Download Analysed Image",
                data=image_buffer.getvalue(),
                file_name="wildlife_result.png",
                mime="image/png"
            )

    
    
    # ======================================
    # VIDEO DETECTION
    # ======================================

    elif file_extension in video_extensions:

        st.subheader("🎥 Wildlife Video Analysis")

        st.video(uploaded_file)

        if st.button(
            "🔍 Detect Wild animal in Video",
            use_container_width=True
        ):

            input_path = None
            output_path = None
            cap = None
            writer = None

            try:

                # Save uploaded video temporarily
                with tempfile.NamedTemporaryFile(
                    delete=False,
                    suffix=file_extension
                ) as temp_input:

                    temp_input.write(uploaded_file.getvalue())
                    input_path = temp_input.name

                # Open uploaded video
                cap = cv2.VideoCapture(input_path)

                if not cap.isOpened():
                    raise RuntimeError("Unable to open the uploaded video.")

                fps = cap.get(cv2.CAP_PROP_FPS)
                width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                total_frames = int(
                    cap.get(cv2.CAP_PROP_FRAME_COUNT)
                )

                if width <= 0 or height <= 0:
                    raise RuntimeError("The uploaded video has invalid dimensions.")

                if fps <= 0:
                    fps = 25

                # Create output video
                with tempfile.NamedTemporaryFile(
                    delete=False,
                    suffix=".mp4"
                ) as temp_output:

                    output_path = temp_output.name

                fourcc = cv2.VideoWriter_fourcc(*"mp4v")

                writer = cv2.VideoWriter(
                    output_path,
                    fourcc,
                    fps,
                    (width, height)
                )

                if not writer.isOpened():
                    raise RuntimeError("Unable to create the output video.")

                progress = st.progress(0)
                status = st.empty()

                frame_number = 0
                frames_with_detections = 0
                detection_counts = {}
                first_detection_preview = None

                # Process video frame by frame
                while True:

                    ret, frame = cap.read()

                    if not ret:
                        break

                    # YOLO prediction on the OpenCV video frame
                    results = model.predict(
                        source=frame,
                        conf=0.10,
                        imgsz=640,
                        verbose=False
                    )

                    result = results[0]

                    # Draw bounding boxes and class labels
                    annotated_frame = result.plot()

                    # Check and count detected animals
                    if result.boxes is not None and len(result.boxes) > 0:

                        frames_with_detections += 1

                        # Keep the first frame containing a detection for inspection
                        if first_detection_preview is None:
                            first_detection_preview = cv2.cvtColor(
                                annotated_frame,
                                cv2.COLOR_BGR2RGB
                            )

                        for box in result.boxes:

                            class_id = int(box.cls[0])
                            score = float(box.conf[0])
                            animal = model.names[class_id]

                            detection_counts[animal] = (
                                detection_counts.get(animal, 0) + 1
                            )

                    # Write annotated frame to output video
                    writer.write(annotated_frame)

                    frame_number += 1

                    if total_frames > 0:
                        progress.progress(
                            min(frame_number / total_frames, 1.0)
                        )

                    status.text(
                        f"Processing frame {frame_number} of {total_frames}"
                    )

                # Release video resources before reading output
                cap.release()
                cap = None

                writer.release()
                writer = None

                progress.progress(1.0)
                status.success("Video analysis completed!")

                # Diagnostic information
                st.markdown("### 🔎 Video Detection Diagnostics")
                st.write("Total frames processed:", frame_number)
                st.write(
                    "Frames containing animal detections:",
                    frames_with_detections
                )

                if first_detection_preview is not None:
                    st.success("YOLO detected an animal in the video.")
                    st.image(
                        first_detection_preview,
                        caption="First video frame containing a detection",
                        use_container_width=True
                    )
                else:
                    st.warning(
                        "YOLO did not detect any animals in the processed frames."
                    )

                # Read and display analysed video
                with open(output_path, "rb") as video_file:
                    video_bytes = video_file.read()

                st.markdown("### 🐾 Analysed Wildlife Video")
                st.video(video_bytes)

                # Detection results
                st.markdown("---")
                st.subheader("📊 Wildlife Detection Results")

                if detection_counts:

                    for animal, count in detection_counts.items():
                        st.write(
                            f"🐾 **{animal}**: "
                            f"{count} detection(s) across video frames"
                        )

                else:
                    st.warning("No wildlife detected in this video.")

                # Download analysed video
                st.download_button(
                    "⬇️ Download Analysed Video",
                    data=video_bytes,
                    file_name="wildlife_detection_result.mp4",
                    mime="video/mp4"
                )

            except Exception as e:
                st.error(f"Video processing failed: {e}")

            finally:

                if cap is not None:
                    cap.release()

                if writer is not None:
                    writer.release()

                if input_path and os.path.exists(input_path):
                    os.remove(input_path)

                if output_path and os.path.exists(output_path):
                    os.remove(output_path)
