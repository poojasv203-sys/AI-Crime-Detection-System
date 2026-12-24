# AI-Based Crime Detection System Using CCTV Footage

## Project Overview

The **AI-Based Crime Detection System** is a deep learning project designed to detect suspicious and criminal activities from CCTV video footage.

The system analyzes video content to identify potential criminal activities such as chain snatching, fighting, shooting, robbery, and vandalism. It aims to support security monitoring by automating video analysis and identifying suspicious events.

## Features

- AI-based crime detection from video footage
- Detection and analysis of suspicious activities
- CCTV video processing
- Crime event identification
- Evidence frame generation
- Video analysis and output generation
- Deep learning-based activity classification

## Technologies Used

- Python
- Deep Learning
- PyTorch
- OpenCV
- Flask
- YOLO
- Computer Vision

## Project Structure

```text
AI_Crime_Detection/
│
├── input/          # Input CCTV videos
├── models/         # Model-related files and results
├── output/         # Detection results and processed videos
├── src/            # Core model and detection modules
│
├── app.py          # Application entry point
├── main.py         # Main processing script
├── prepare_dataset_v4.py
├── train_crime_model.py
├── test_models.py
├── .gitignore
└── README.md
```

## Crime Categories

- Chain Snatching
- Fighting
- Shooting
- Robbery
- Vandalism
- Suspicious Activities

## Installation

Clone the repository:

```bash
git clone https://github.com/poojasv203-sys/AI-Crime-Detection-System.git
```

Navigate to the project directory:

```bash
cd AI-Crime-Detection-System
```

Create a virtual environment:

```bash
python -m venv venv
```

Activate the virtual environment on Windows:

```bash
venv\Scripts\activate
```

Install the required dependencies:

```bash
pip install -r requirements.txt
```

## Execution

Run the application using the appropriate entry point:

```bash
python app.py
```

For model training or video testing, use the relevant training or testing scripts.

## Project Objective

The objective of this project is to explore the use of Artificial Intelligence and Deep Learning in automated CCTV surveillance, helping reduce the need for continuous manual video monitoring.

## Future Enhancements

- Real-time CCTV monitoring
- Automated emergency alerts
- Improved crime classification accuracy
- Integration with security monitoring systems
- Enhanced detection of suspicious human behavior

## Author

**Pooja S V**

MCA Final-Year Student

GitHub: [poojasv203-sys](https://github.com/poojasv203-sys)

---

*Academic project focused on AI, Deep Learning, and Computer Vision for intelligent security monitoring.*
