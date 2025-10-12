import os
import cv2
import time
import pickle
import numpy as np


class FaceRecognitionSystem:
    def __init__(self):
        self.detector = None
        self.embedder = None
        self.recognizer = None
        self.le = None
        self.models_loaded = False

    def load_models(self):
        print("[INFO] Loading models...")

        # Create face_detection_model folder if it doesn't exist
        if not os.path.exists("face_detection_model"):
            os.makedirs("face_detection_model")
            print("Created face_detection_model folder")

        # Download model files if they don't exist
        if not self.download_models():
            return False

        # Load face detection model
        try:
            protoPath = "face_detection_model/deploy.prototxt"
            modelPath = "face_detection_model/res10_300x300_ssd_iter_140000.caffemodel"

            self.detector = cv2.dnn.readNetFromCaffe(protoPath, modelPath)
            print("✓ Face detection model loaded successfully")
        except Exception as e:
            print(f"✗ Error loading face detection model: {e}")
            return False

        # Load face embedding model
        try:
            embedder_path = "face_detection_model/openface_nn4.small2.v1.t7"
            if os.path.exists(embedder_path):
                self.embedder = cv2.dnn.readNetFromTorch(embedder_path)
                print("✓ Face embedding model loaded successfully")
        except Exception as e:
            print(f"Error loading face embedding model: {e}")

        # Load recognition model
        try:
            recognizer_path = "output/recognizer.pickle"
            le_path = "output/le.pickle"

            if os.path.exists(recognizer_path) and os.path.exists(le_path):
                self.recognizer = pickle.loads(open(recognizer_path, "rb").read())
                self.le = pickle.loads(open(le_path, "rb").read())
                print("✓ Face recognition model loaded successfully")
            else:
                print("Training model files not found")
        except Exception as e:
            print(f"Error loading recognition model: {e}")

        self.models_loaded = True
        return True

    def download_models(self):
        import urllib.request

        model_urls = {
            "deploy.prototxt": "https://raw.githubusercontent.com/opencv/opencv/master/samples/dnn/face_detector/deploy.prototxt",
            "res10_300x300_ssd_iter_140000.caffemodel": "https://raw.githubusercontent.com/opencv/opencv_3rdparty/dnn_samples_face_detector_20170830/res10_300x300_ssd_iter_140000.caffemodel",
            "openface_nn4.small2.v1.t7": "https://storage.cmusatyalab.org/openface-models/nn4.small2.v1.t7"
        }

        downloaded = True

        for filename, url in model_urls.items():
            filepath = f"face_detection_model/{filename}"
            if not os.path.exists(filepath):
                print(f"Downloading {filename}...")
                try:
                    urllib.request.urlretrieve(url, filepath)
                    print(f"✓ Downloaded {filename}")
                except Exception as e:
                    print(f"✗ Failed to download {filename}: {e}")
                    downloaded = False

        return downloaded

    def detect_faces(self, frame):
        if self.detector is None:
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
            if confidence > 0.5:
                box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
                (startX, startY, endX, endY) = box.astype("int")

                startX, startY = max(0, startX), max(0, startY)
                endX, endY = min(w, endX), min(h, endY)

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
        if self.recognizer is None or self.embedder is None:
            return "Unknown", 0.0

        (fH, fW) = face_roi.shape[:2]
        if fW < 20 or fH < 20:
            return "Unknown", 0.0

        try:
            face_blob = cv2.dnn.blobFromImage(
                face_roi, 1.0 / 255, (96, 96), (0, 0, 0),
                swapRB=True, crop=False
            )
            self.embedder.setInput(face_blob)
            vec = self.embedder.forward()

            preds = self.recognizer.predict_proba(vec)[0]
            j = np.argmax(preds)
            proba = preds[j]
            name = self.le.classes_[j]

            return name, proba
        except Exception as e:
            return "Unknown", 0.0

    def run_face_detection_only(self):
        if not self.load_models():
            print("❌ Models not loaded properly.")
            return

        print("[INFO] Starting camera...")
        cap = cv2.VideoCapture(0)
        time.sleep(2.0)

        frame_count = 0
        start_time = time.time()

        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                frame = cv2.resize(frame, (600, int(frame.shape[0] * 600 / frame.shape[1])))
                faces = self.detect_faces(frame)

                for face in faces:
                    startX, startY, endX, endY = face['box']

                    cv2.rectangle(frame, (startX, startY), (endX, endY), (0, 255, 0), 2)

                    text = f"Face: {face['confidence'] * 100:.2f}%"
                    y = startY - 10 if startY - 10 > 10 else startY + 10
                    cv2.putText(frame, text, (startX, y),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 2)

                frame_count += 1
                current_time = time.time()
                fps = frame_count / (current_time - start_time)

                cv2.putText(frame, f"FPS: {fps:.2f}", (10, 20),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
                cv2.putText(frame, f"Faces: {len(faces)}", (10, 40),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

                cv2.imshow("Face Detection", frame)
                key = cv2.waitKey(1) & 0xFF

                if key == ord("q"):
                    break

        except Exception as e:
            print(f"Error: {e}")
        finally:
            cap.release()
            cv2.destroyAllWindows()

    def run_live_recognition(self):
        if not self.load_models():
            print("❌ Models not loaded properly.")
            return

        if self.recognizer is None:
            print("Training data not found. Running face detection only.")
            self.run_face_detection_only()
            return

        print("[INFO] Starting camera...")
        cap = cv2.VideoCapture(0)
        time.sleep(2.0)

        frame_count = 0
        start_time = time.time()

        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                frame = cv2.resize(frame, (600, int(frame.shape[0] * 600 / frame.shape[1])))
                faces = self.detect_faces(frame)

                for face in faces:
                    startX, startY, endX, endY = face['box']
                    face_roi = face['face_roi']

                    cv2.rectangle(frame, (startX, startY), (endX, endY), (0, 255, 0), 2)

                    name, confidence = self.recognize_face(face_roi)
                    text = f"{name}: {confidence * 100:.2f}%"

                    y = startY - 10 if startY - 10 > 10 else startY + 10
                    cv2.putText(frame, text, (startX, y),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 2)

                frame_count += 1
                current_time = time.time()
                fps = frame_count / (current_time - start_time)

                cv2.putText(frame, f"FPS: {fps:.2f}", (10, 20),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
                cv2.putText(frame, f"Faces: {len(faces)}", (10, 40),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

                cv2.imshow("Face Recognition", frame)
                key = cv2.waitKey(1) & 0xFF

                if key == ord("q"):
                    break

        except Exception as e:
            print(f"Error: {e}")
        finally:
            cap.release()
            cv2.destroyAllWindows()


def main():
    print("Face Recognition System")
    print("1. Live Face Detection (Basic)")
    print("2. Live Face Recognition (Advanced)")

    choice = input("Enter your choice (1 or 2): ").strip()

    system = FaceRecognitionSystem()

    if choice == "1":
        system.run_face_detection_only()
    elif choice == "2":
        system.run_live_recognition()
    else:
        print("Invalid choice!")


if __name__ == "__main__":
    main()
