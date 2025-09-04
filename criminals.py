import cv2
import face_recognition
import os

# Load known criminal faces
known_faces = []
known_names = []

criminals_path = "criminal image"  

for filename in os.listdir(criminals_path):
    image_path = os.path.join(criminals_path, filename)
    image = face_recognition.load_image_file(image_path)
    encoding = face_recognition.face_encodings(image)[0]
    
    known_faces.append(encoding)
    known_names.append(os.path.splitext(filename)[0].lower())

# Criminal details database
criminal_database = {
    "ravi": {"age": 30, "crime": "Robbery", "location": "Chennai"},
    "arun": {"age": 25, "crime": "Drug Smuggling", "location": "Delhi"},
    "kumar": {"age": 40, "crime": "Murder", "location": "Mumbai"},
}

# Start webcam
video_capture = cv2.VideoCapture(0)

while True:
    ret, frame = video_capture.read()
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # Detect faces
    face_locations = face_recognition.face_locations(rgb_frame)
    face_encodings = face_recognition.face_encodings(rgb_frame, face_locations)

    for (top, right, bottom, left), face_encoding in zip(face_locations, face_encodings):
        matches = face_recognition.compare_faces(known_faces, face_encoding)
        name = "Unknown"
        details = ""

        if True in matches:
            match_index = matches.index(True)
            name = known_names[match_index]

            # Fetch criminal details
            if name in criminal_database:
                data = criminal_database[name]
                details = f"Age: {data['age']} | Crime: {data['crime']} | Location: {data['location']}"

        # Draw rectangle around face
        cv2.rectangle(frame, (left, top), (right, bottom), (0, 0, 255), 2)
        
        # Display name
        cv2.putText(frame, name, (left, top - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)

        # Display criminal details if found
        if details:
            cv2.putText(frame, details, (left, bottom + 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

    cv2.imshow("Criminal Detection System", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

video_capture.release()
cv2.destroyAllWindows()
