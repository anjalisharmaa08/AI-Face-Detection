import cv2

# This loads the 'Brain' for finding faces
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

# This opens your Camera
cap = cv2.VideoCapture(0)

print("AI is starting... Look at the camera! (Press 'q' to stop)")

while True:
    # 1. Capture a frame
    ret, frame = cap.read()
    
    # 2. Change color to Gray (Easier for AI to see)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    
    # 3. Look for faces
    faces = face_cascade.detectMultiScale(gray, 1.1, 4)
    
    # 4. Draw a Blue Box around every face found
    for (x, y, w, h) in faces:
        cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 0, 0), 2)
        cv2.putText(frame, 'Face Detected', (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255,0,0), 2)

    # 5. Show the window
    cv2.imshow('My First AI', frame)

    # 6. Stop if 'q' is pressed
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()