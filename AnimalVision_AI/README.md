
# 🐾 AnimalVision AI

An AI-powered animal image classification application built using Deep Learning, TensorFlow, MobileNetV2 and Streamlit.

## About the Project

AnimalVision AI allows users to upload an image and identify the animal using a trained deep learning model.

The application displays a prediction only when the model confidence reaches the configured 90% threshold. Otherwise, it informs the user that the image cannot be identified confidently.

## Supported Animals

The model recognizes 10 animal categories:

- Butterfly
- Cat
- Cow
- Dog
- Elephant
- Hen
- Horse
- Sheep
- Spider
- Squirrel

## Technologies Used

- Python
- TensorFlow / Keras
- MobileNetV2
- NumPy
- Pillow
- Streamlit

## Model Performance

- Test Accuracy: 94.53%
- Validation Accuracy: 94.81%
- Architecture: MobileNetV2 Transfer Learning
- Input Image Size: 128 × 128

## Features

- Upload animal images
- AI-powered image classification
- Confidence-based prediction
- Top 3 predictions when confidence meets the threshold
- Interactive Streamlit interface
- User-friendly feedback for uncertain predictions

## Project Structure

```text
AnimalVision_AI/
│
├── app.py
├── animalvision_mobilenet_best.keras
├── class_mapping.json
├── requirements.txt
├── README.md
├── .gitignore
└── assets/
```

## Installation and Usage

1. Clone the repository:

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

2. Open the project folder:

```bash
cd AnimalVision_AI
```

3. Install dependencies:

```bash
pip install -r requirements.txt
```

4. Run the application:

```bash
streamlit run app.py
```

## Developer

**Meetkumar Chovatiya**

Built using Deep Learning.
