#  Wildlife Detection Using YOLO

##  Project Overview

Wildlife Detection Using YOLO is a Deep Learning and Computer Vision project designed to detect and identify wild animals from images using the **YOLO (You Only Look Once)** object detection algorithm.

The system detects four different wildlife classes: 
- Elephant 
- Rhino 
- Zebra 
- Buffalo 

The model identifies animals in images by predicting their class labels, confidence scores, and bounding box coordinates.

##  Objectives

- Develop an AI-based wildlife object detection system.
- Detect and classify multiple animal species in a single image.
- Identify the location of animals using bounding boxes.
- Explore the application of deep learning in wildlife monitoring and conservation.

##  Technologies Used

- **Programming Language:** Python
- **Deep Learning:** YOLO
- **Computer Vision:** OpenCV
- **Framework:** Streamlit
- **Libraries:** NumPy, Pandas
- **Development Environment:** VS Code / Jupyter Notebook/ Kaggle
  

##  Project Workflow

1. **Dataset Collection:** Collected wildlife images belonging to four animal categories.
2. **Data Annotation:** Annotated images with bounding boxes and corresponding class labels.
3. **Data Preparation:** Organized and prepared the dataset in YOLO-compatible format.
4. **Model Training:** Trained the YOLO model using the prepared wildlife dataset.
5. **Object Detection:** Detected animals and generated bounding boxes with class labels and confidence scores.
6. **Deployment:** Integrated the trained model into a Streamlit application for image-based detection.

##  Detection Classes

| Class ID | Animal |
|---|---|
| 0 | Elephant |
| 1 | Rhino |
| 2 | Zebra |
| 3 | Buffalo |

##  Key Features

- Multi-class wildlife object detection.
- Detects multiple animals within an image.
- Bounding box visualization.
- Class label and confidence score prediction.
- Interactive image upload and detection interface.

##  Installation and Execution

### 1. Clone the Repository

```bash
git clone https://github.com/your-username/wildlife-detection.git
```

### 2. Navigate to the Project Directory

```bash
cd wildlife-detection
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Application

```bash
streamlit run app.py
```

##  Real-World Applications

- Wildlife monitoring and surveillance.
- Animal identification in forest areas.
- Biodiversity monitoring.
- Wildlife conservation support.
- Human-wildlife conflict prevention.

##  Future Enhancements

- Real-time wildlife detection using video streams.
- Integration with forest surveillance cameras.
- Detection of additional wildlife species.
- Improved detection accuracy under different lighting and environmental conditions.
- Integration with automated wildlife alert systems.

##  Author

**Keerthana Thurpati**

Deep Learning | Machine Learning | Computer Vision | Python


⭐ If you find this project interesting, consider giving the repository a star!

