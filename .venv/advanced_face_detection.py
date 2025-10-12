import cv2
import numpy as np
import time


class FaceDetector:
    def __init__(self):
        self.face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        )
        self.eye_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_eye.xml'
        )

    def detect_faces(self, frame):
        """Detect faces and eyes in frame"""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # Detect faces
        faces = self.face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(30, 30)
        )

        results = []
        for (x, y, w, h) in faces:
            # Extract face ROI
            face_roi_gray = gray[y:y + h, x:x + w]
            face_roi_color = frame[y:y + h, x:x + w]

            # Detect eyes within face region
            eyes = self.eye_cascade.detectMultiScale(face_roi_gray)

            results.append({
                'face': (x, y, w, h),
                'eyes': eyes,
                'face_roi': face_roi_color
            })

        return results

    def draw_detections(self, frame, detections):
        """Draw face and eye detections on frame"""
        for detection in detections:
            x, y, w, h = detection['face']
            eyes = detection['eyes']

            # Draw face rectangle
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.putText(frame, 'Face', (x, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

            # Draw eye rectangles
            for (ex, ey, ew, eh) in eyes:
                cv2.rectangle(frame, (x + ex, y + ey), (x + ex + ew, y + ey + eh), (255, 0, 0), 2)
                cv2.putText(frame, 'Eye', (x + ex, y + ey - 5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.3, (255, 0, 0), 1)


def main():
    print("Advanced Face Detection with Eye Detection")
    print("Press 'q' to quit")
    print("Press 's' to save snapshot")

    detector = FaceDetector()

    # Initialize camera
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    if not cap.isOpened():
        print("Error: Could not open camera")
        return

    fps_time = time.time()
    frame_count = 0
    snapshot_count = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Detect faces and eyes
        detections = detector.detect_faces(frame)

        # Draw detections
        detector.draw_detections(frame, detections)

        # Calculate FPS
        frame_count += 1
        current_time = time.time()
        if current_time - fps_time >= 1.0:
            fps = frame_count / (current_time - fps_time)
            frame_count = 0
            fps_time = current_time
        else:
            fps = frame_count / (current_time - fps_time) if frame_count > 0 else 0

        # Display info
        info_text = f"Faces: {len(detections)} | FPS: {fps:.1f}"
        cv2.putText(frame, info_text, (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        # Show frame
        cv2.imshow("Advanced Face Detection", frame)

        # Handle key presses
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('s'):
            snapshot_count += 1
            filename = f"advanced_face_{snapshot_count:03d}.jpg"
            cv2.imwrite(filename, frame)
            print(f"Snapshot saved: {filename}")

    cap.release()
    cv2.destroyAllWindows()
    print("Advanced face detection ended")


if __name__ == "__main__":
    main()