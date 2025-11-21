# Real-time Object Detection

This project implements real-time object detection using YOLOv3 and OpenCV. It can detect 80 different types of objects in real-time using your webcam.

## Features
- Real-time object detection from webcam feed
- Support for 80 different object classes
- Displays confidence scores for each detection
- Automatic downloading of required model files

## Setup
1. Install the required dependencies:
   ```
   pip install -r requirements.txt
   ```

2. Run the program:
   ```
   python object_detection.py
   ```

The program will automatically download the required YOLO files on first run.

## Usage
- The program will open your webcam and start detecting objects in real-time
- Press 'q' to quit the program

## Requirements
- Python 3.7+
- Webcam
- Internet connection (for first run to download model files)
