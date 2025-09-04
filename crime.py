import cv2
import face_recognition
import os
import numpy as np

# Path to your dataset folder
dataset_path = "criminal image"

# Load dataset
known_encodings = []
known_names = []
known_images = {}   # To keep original dataset images

for file in os.listdir(dataset_path):
    if file.endswith(('.jpg', '.jpeg', '.png')):
        img_path = os.path.join(dataset_path, file)
        image = face_recognition.load_image_file(img_path)
        encoding = face_recognition.face_encodings(image)[0]

        known_encodings.append(encoding)
        name = os.path.splitext(file)[0]
        known_names.append(name)

        # Store the image in BGR format
        known_images[name] = cv2.imread(img_path)

print("[INFO] Dataset Loaded:", known_names)

# Start webcam
video_capture = cv2.VideoCapture(0)

while True:
    ret, frame = video_capture.read()
    if not ret:
        break

    # Resize for faster processing
    small_frame = cv2.resize(frame, (0, 0), fx=0.25, fy=0.25)
    rgb_small_frame = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)

    # Detect faces
    face_locations = face_recognition.face_locations(rgb_small_frame)
    face_encodings = face_recognition.face_encodings(rgb_small_frame, face_locations)

    for (top, right, bottom, left), face_encoding in zip(face_locations, face_encodings):
        matches = face_recognition.compare_faces(known_encodings, face_encoding)
        name = "Unknown"
        dataset_img = np.zeros((200, 200, 3), dtype=np.uint8)  # black placeholder

        # Find best match
        face_distances = face_recognition.face_distance(known_encodings, face_encoding)
        best_match_index = face_distances.argmin()

        if matches[best_match_index]:
            name = known_names[best_match_index]
            dataset_img = known_images[name]

        # Draw rectangle around detected face
        top, right, bottom, left = top*4, right*4, bottom*4, left*4
        cv2.rectangle(frame, (left, top), (right, bottom), (0, 255, 0), 2)
        cv2.putText(frame, name, (left, top-10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 0, 0), 2)

        # Crop the detected face from webcam
        detected_face = frame[top:bottom, left:right]
        if detected_face.size == 0:
            detected_face = np.zeros((200, 200, 3), dtype=np.uint8)
        else:
            detected_face = cv2.resize(detected_face, (200, 200))

        # Resize dataset image for comparison
        dataset_img = cv2.resize(dataset_img, (200, 200))

        # Combine both side by side
        comparison = np.hstack((detected_face, dataset_img))

        # Add labels
        cv2.putText(comparison, "Webcam Face", (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.putText(comparison, f"Matched: {name}", (210, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

        cv2.imshow("Face Comparison - Criminal Detection", comparison)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

video_capture.release()
cv2.destroyAllWindows()
