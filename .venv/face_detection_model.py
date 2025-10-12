import os
import cv2
import imutils
import time
import pickle
import numpy as np
from imutils.video import VideoStream
from imutils.video import FPS


class FaceRecognitionSystem:
    def __init__(self):
        self.detector = None
        self.embedder = None
        self.recognizer = None
        self.le = None
        self.models_loaded = False
        self.load_models()

    def load_models(self):
        """Load all required models"""
        print("[INFO] Loading models...")

        # Load face detection model
        try:
            protoPath = "face_detection_model/deploy.prototxt"
            modelPath = "face_detection_model/res10_300x300_ssd_iter_140000.caffemodel"

            # Check if files exist
            if not os.path.exists(protoPath):
                print(f"⚠ Warning: {protoPath} not found")
                print("Please download the face detection model files:")
                print("1. deploy.prototxt")
                print("2. res10_300x300_ssd_iter_140000.caffemodel")
                print("Place them in the 'face_detection_model' folder")
                return False

            if not os.path.exists(modelPath):
                print(f"⚠ Warning: {modelPath} not found")
                return False

            self.detector = cv2.dnn.readNetFromCaffe(protoPath, modelPath)
            print("✓ Face detection model loaded successfully")
        except Exception as e:
            print(f"✗ Error loading face detection model: {e}")
            return False

        # Load face embedding model (optional for detection only)
        try:
            embedder_path = "openface_nn4.small2.v1.t7"
            if os.path.exists(embedder_path):
                self.embedder = cv2.dnn.readNetFromTorch(embedder_path)
                print("✓ Face embedding model loaded successfully")
            else:
                print("⚠ Face embedding model not found (optional for detection)")
        except Exception as e:
            print(f"✗ Error loading face embedding model: {e}")

        # Load recognition model and label encoder (optional for detection only)
        try:
            recognizer_path = "output/recognizer.pickle"
            le_path = "output/le.pickle"

            if os.path.exists(recognizer_path) and os.path.exists(le_path):
                self.recognizer = pickle.loads(open(recognizer_path, "rb").read())
                self.le = pickle.loads(open(le_path, "rb").read())
                print("✓ Face recognition model loaded successfully")
            else:
                print("ℹ Recognition model not found (optional for detection)")
        except Exception as e:
            print(f"✗ Error loading recognition model: {e}")

        self.models_loaded = True
        return True

    def detect_faces(self, frame):
        """Detect faces in a frame"""
        if self.detector is None:
            print("Face detector not loaded!")
            return []

        (h, w) = frame.shape[:2]
        blob = cv2.dnn.blobFromImage(
            cv2.resize(frame, (300, 300)), 1.0, (300, 300),
            (104.0, 177.0, 123.0), swapRB=False, crop=False
        )

        self.detector.setInput(blob)
        detections = self.detector.forward()

        faces = []
        for i in range(0, detections.shape[2]):
            confidence = detections[0, 0, i, 2]
            if confidence > 0.5:  # Confidence threshold
                box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
                (startX, startY, endX, endY) = box.astype("int")

                # Ensure bounding boxes are within frame dimensions
                startX, startY = max(0, startX), max(0, startY)
                endX, endY = min(w, endX), min(h, endY)

                # Ensure we have a valid ROI
                if startX < endX and startY < endY:
                    face_roi = frame[startY:endY, startX:endX]
                    if face_roi.size > 0:
                        faces.append({
                            'box': (startX, startY, endX, endY),
                            'confidence': confidence,
                            'face_roi': face_roi
                        })

        return faces

    def recognize_face(self, face_roi):
        """Recognize a face from ROI"""
        if self.recognizer is None or self.embedder is None:
            return "Unknown", 0.0

        (fH, fW) = face_roi.shape[:2]
        if fW < 20 or fH < 20:
            return "Unknown", 0.0

        try:
            # Get face embedding
            face_blob = cv2.dnn.blobFromImage(
                face_roi, 1.0 / 255, (96, 96), (0, 0, 0),
                swapRB=True, crop=False
            )
            self.embedder.setInput(face_blob)
            vec = self.embedder.forward()

            # Perform recognition
            preds = self.recognizer.predict_proba(vec)[0]
            j = np.argmax(preds)
            proba = preds[j]
            name = self.le.classes_[j]

            return name, proba
        except Exception as e:
            print(f"Error in face recognition: {e}")
            return "Unknown", 0.0

    def run_face_detection_only(self):
        """Run only face detection without recognition"""
        if not self.models_loaded:
            print("❌ Models not loaded properly. Cannot start detection.")
            return

        print("[INFO] Starting video stream for face detection...")
        vs = VideoStream(src=0).start()
        time.sleep(2.0)

        fps = FPS().start()

        try:
            while True:
                frame = vs.read()
                if frame is None:
                    print("❌ Failed to grab frame")
                    break

                frame = imutils.resize(frame, width=600)
                faces = self.detect_faces(frame)

                # Draw bounding boxes and info
                for face in faces:
                    startX, startY, endX, endY = face['box']

                    # Draw bounding box
                    cv2.rectangle(frame, (startX, startY), (endX, endY), (0, 255, 0), 2)

                    # Display confidence
                    text = f"Face: {face['confidence'] * 100:.2f}%"
                    y = startY - 10 if startY - 10 > 10 else startY + 10
                    cv2.putText(frame, text, (startX, y),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 2)

                # Display FPS and face count
                fps.update()
                current_fps = fps._numFrames / (time.time() - fps._start)
                cv2.putText(frame, f"FPS: {current_fps:.2f}", (10, 20),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
                cv2.putText(frame, f"Faces: {len(faces)}", (10, 40),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

                cv2.imshow("Face Detection", frame)
                key = cv2.waitKey(1) & 0xFF

                if key == ord("q"):
                    break

        except Exception as e:
            print(f"❌ Error during face detection: {e}")
        finally:
            # Cleanup
            fps.stop()
            print(f"[INFO] Elapsed time: {fps.elapsed():.2f}")
            print(f"[INFO] Approx. FPS: {fps.fps():.2f}")
            cv2.destroyAllWindows()
            vs.stop()

    def run_live_recognition(self):
        """Run live face recognition"""
        if not self.models_loaded:
            print("❌ Models not loaded properly. Cannot start recognition.")
            return

        if self.recognizer is None:
            print("❌ Face recognition model not available.")
            print("Please train the model first or choose face detection only.")
            return

        print("[INFO] Starting video stream for face recognition...")
        vs = VideoStream(src=0).start()
        time.sleep(2.0)

        fps = FPS().start()

        try:
            while True:
                frame = vs.read()
                if frame is None:
                    print("❌ Failed to grab frame")
                    break

                frame = imutils.resize(frame, width=600)
                faces = self.detect_faces(frame)

                for face in faces:
                    startX, startY, endX, endY = face['box']
                    face_roi = face['face_roi']

                    # Draw bounding box
                    cv2.rectangle(frame, (startX, startY), (endX, endY), (0, 255, 0), 2)

                    # Recognize face
                    name, confidence = self.recognize_face(face_roi)
                    text = f"{name}: {confidence * 100:.2f}%"

                    # Display text
                    y = startY - 10 if startY - 10 > 10 else startY + 10
                    cv2.putText(frame, text, (startX, y),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 2)

                # Display FPS and face count
                fps.update()
                current_fps = fps._numFrames / (time.time() - fps._start)
                cv2.putText(frame, f"FPS: {current_fps:.2f}", (10, 20),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
                cv2.putText(frame, f"Faces: {len(faces)}", (10, 40),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

                cv2.imshow("Face Recognition", frame)
                key = cv2.waitKey(1) & 0xFF

                if key == ord("q"):
                    break

        except Exception as e:
            print(f"❌ Error during face recognition: {e}")
        finally:
            # Cleanup
            fps.stop()
            print(f"[INFO] Elapsed time: {fps.elapsed():.2f}")
            print(f"[INFO] Approx. FPS: {fps.fps():.2f}")
            cv2.destroyAllWindows()
            vs.stop()


def download_models_info():
    """Provide information about downloading required models"""
    print("\n" + "=" * 50)
    print("MODEL DOWNLOAD INFORMATION")
    print("=" * 50)
    print("1. Face Detection Model (Required):")
    print("   - Download 'deploy.prototxt' and 'res10_300x300_ssd_iter_140000.caffemodel'")
    print("   - From: https://github.com/opencv/opencv/tree/master/samples/dnn/face_detector")
    print("   - Create a folder named 'face_detection_model' and place files there")
    print()
    print("2. Face Embedding Model (Optional for recognition):")
    print("   - Download 'openface_nn4.small2.v1.t7'")
    print("   - From: https://github.com/opencv/opencv_3rdparty/tree/dnn_samples")
    print()
    print("3. Training Data:")
    print("   - Place training images in 'dataset/' folder")
    print("   - Run training script to generate 'recognizer.pickle' and 'le.pickle'")
    print("=" * 50 + "\n")


def main():
    """Main function"""
    print("=" * 50)
    print("       Face Recognition System")
    print("=" * 50)

    # Check if basic requirements are met
    if not os.path.exists("face_detection_model"):
        print("❌ 'face_detection_model' folder not found!")
        download_models_info()
        return

    print("1. Live Face Detection (Basic)")
    print("2. Live Face Recognition (Advanced)")
    print("3. Model Download Information")

    choice = input("\nEnter your choice (1, 2, or 3): ").strip()

    system = FaceRecognitionSystem()

    if choice == "1":
        # Just face detection
        system.run_face_detection_only()
    elif choice == "2":
        # Full face recognition
        system.run_live_recognition()
    elif choice == "3":
        # Show download information
        download_models_info()
    else:
        print("❌ Invalid choice!")


if __name__ == "__main__":
    main()