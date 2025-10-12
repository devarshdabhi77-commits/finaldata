import cv2
import numpy as np
import os


def simple_face_detection():
    """Simple face detection using only OpenCV"""
    print("Simple Face Detection")
    print("Press 'q' to quit")
    print("Press 's' to save snapshot")

    # Initialize camera
    cap = cv2.VideoCapture(0)

    # Set camera resolution
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    if not cap.isOpened():
        print("Error: Could not open camera")
        return

    print("Camera opened successfully!")

    # Load built-in face detector (always available with OpenCV)
    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
    )

    if face_cascade.empty():
        print("Error: Could not load face detector")
        return

    print("Face detector loaded successfully!")

    snapshot_count = 0

    while True:
        # Read frame from camera
        ret, frame = cap.read()
        if not ret:
            print("Error: Could not read frame")
            break

        # Convert to grayscale for face detection
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # Detect faces
        faces = face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(30, 30)
        )

        # Draw rectangles around faces
        for (x, y, w, h) in faces:
            # Draw green rectangle around face
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

            # Add face label
            cv2.putText(frame, 'Face', (x, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

        # Add info text
        info_text = f"Faces detected: {len(faces)}"
        cv2.putText(frame, info_text, (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        # Display the frame
        cv2.imshow('Simple Face Detection', frame)

        # Handle key presses
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('s'):
            # Save snapshot
            snapshot_count += 1
            filename = f"face_snapshot_{snapshot_count:03d}.jpg"
            cv2.imwrite(filename, frame)
            print(f"Snapshot saved: {filename}")

    # Cleanup
    cap.release()
    cv2.destroyAllWindows()
    print("Face detection ended")


if __name__ == "__main__":
    simple_face_detection()