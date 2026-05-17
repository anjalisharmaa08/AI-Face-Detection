import cv2

# 1. Load the detector (This uses a built-in file)
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

# 2. Start your camera
video_capture = cv2.VideoCapture(0)

print("Look at the camera! Press 'q' to stop.")

while True:
    # Capture one frame
    ret, frame = video_capture.read()
    if not ret: break

    # Turn the image to gray (this helps the computer)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Search for faces
    faces = face_cascade.detectMultiScale(gray, 1.1, 4)

    # Draw a blue box around any face found
    for (x, y, w, h) in faces:
        cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 0, 0), 2)
        cv2.putText(frame, "HUMAN DETECTED", (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)

    # Show the window
    cv2.imshow('Super Easy Face Detector', frame)

    # Press 'q' to quit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Clean up
video_capture.release()
cv2.destroyAllWindows()