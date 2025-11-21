import cv2
import numpy as np
import requests
import os

def download_yolo_files():
    files = {
        'yolov4.weights': 'https://github.com/AlexeyAB/darknet/releases/download/darknet_yolo_v4_pre/yolov4.weights',
        'yolov4.cfg': 'https://raw.githubusercontent.com/AlexeyAB/darknet/master/cfg/yolov4.cfg',
        'coco.names': 'https://raw.githubusercontent.com/AlexeyAB/darknet/master/data/coco.names'
    }
    
    for filename, url in files.items():
        if not os.path.exists(filename):
            print(f"Downloading {filename}...")
            if filename == 'coco.names':
                response = requests.get(url)
                with open(filename, 'wb') as f:
                    f.write(response.content)
            else:
                response = requests.get(url, stream=True)
                with open(filename, 'wb') as f:
                    for chunk in response.iter_content(chunk_size=8192):
                        f.write(chunk)
            print(f"{filename} downloaded successfully!")

def load_yolo():
    # Load YOLO network
    net = cv2.dnn.readNet("yolov4.weights", "yolov4.cfg")
    # Use OpenCV's built-in optimizations
    net.setPreferableBackend(cv2.dnn.DNN_BACKEND_DEFAULT)
    net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
    
    # Load classes
    with open("coco.names", "r") as f:
        classes = [line.strip() for line in f.readlines()]
    
    # Get output layers
    layer_names = net.getLayerNames()
    output_layers = [layer_names[i - 1] for i in net.getUnconnectedOutLayers()]
    
    # Generate random colors for each class
    colors = np.random.uniform(0, 255, size=(len(classes), 3))
    
    return net, classes, colors, output_layers

def detect_objects(frame, net, output_layers, classes, colors):
    height, width, _ = frame.shape
    
    # Detecting objects
    blob = cv2.dnn.blobFromImage(frame, 1/255.0, (608, 608), swapRB=True, crop=False)
    net.setInput(blob)
    outs = net.forward(output_layers)
    
    # Information to display on screen
    class_ids = []
    confidences = []
    boxes = []
    
    # Showing information on the screen
    for out in outs:
        for detection in out:
            scores = detection[5:]
            class_id = np.argmax(scores)
            confidence = scores[class_id]
            if confidence > 0.3:  # Lower confidence threshold for more detections
                # Object detected
                center_x = int(detection[0] * width)
                center_y = int(detection[1] * height)
                w = int(detection[2] * width)
                h = int(detection[3] * height)
                
                # Rectangle coordinates
                x = int(center_x - w / 2)
                y = int(center_y - h / 2)
                
                boxes.append([x, y, w, h])
                confidences.append(float(confidence))
                class_ids.append(class_id)
    
    # Apply Non-Maximum Suppression to remove overlapping boxes
    indexes = cv2.dnn.NMSBoxes(boxes, confidences, 0.3, 0.2)
    
    # Draw boxes
    font = cv2.FONT_HERSHEY_SIMPLEX
    for i in range(len(boxes)):
        if i in indexes:
            x, y, w, h = boxes[i]
            label = str(classes[class_ids[i]])
            confidence = confidences[i]
            color = colors[class_ids[i]]
            
            # Draw rectangle and label
            cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
            cv2.putText(frame, f"{label} {confidence:.2f}", (x, y - 10), 
                       font, 0.5, color, 2)
    
    return frame

def enhance_frame(frame):
    # Enhance the frame for better detection
    # Apply slight sharpening
    kernel = np.array([[0, -1, 0],
                      [-1, 5, -1],
                      [0, -1, 0]])
    frame = cv2.filter2D(frame, -1, kernel)
    
    # Improve contrast
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8,8))
    cl = clahe.apply(l)
    enhanced = cv2.merge((cl,a,b))
    enhanced = cv2.cvtColor(enhanced, cv2.COLOR_LAB2BGR)
    return enhanced

def main():
    # Download YOLO files if they don't exist
    download_yolo_files()
    
    # Load YOLO network
    net, classes, colors, output_layers = load_yolo()
    
    # Start video capture
    cap = cv2.VideoCapture(0)
    
    while True:
        _, frame = cap.read()
        if frame is None:
            print("Error: Could not read from webcam")
            break
            
        # Detect objects
        # Enhance the frame
        enhanced_frame = enhance_frame(frame)
        
        # Detect objects on enhanced frame
        frame = detect_objects(enhanced_frame, net, output_layers, classes, colors)
        
        # Display FPS
        cv2.putText(frame, f"Press 'q' to quit", (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        
        # Show frame
        cv2.imshow("Object Detection", frame)
        
        # Break on 'q' press
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
