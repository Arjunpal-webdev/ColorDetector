import cv2
import numpy as np

# Open webcam using DirectShow backend (fixes MSMF error)
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Convert from BGR to HSV
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    # Define color ranges
    colors = {
        "Red":   ([0, 120, 70], [10, 255, 255]),
        "Green": ([35, 100, 100], [86, 255, 255]),
        "Blue":  ([94, 80, 2], [126, 255, 255]),
        "Yellow": ([22, 93, 0], [45, 255, 255]),
        "Black": ([0,0,0], [180,255,30])
    }

    detected_color = None

    # Loop through each color
    for color_name, (lower, upper) in colors.items():
        lower = np.array(lower)
        upper = np.array(upper)

        # Create mask
        mask = cv2.inRange(hsv, lower, upper)

        # Find contours of the detected color area
        contours, _ = cv2.findContours(mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)

        for contour in contours:
            area = cv2.contourArea(contour)
            if area > 1000:  # ignore tiny spots/noise
                x, y, w, h = cv2.boundingRect(contour)
                cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
                cv2.putText(frame, color_name, (x, y - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
                detected_color = color_name

    # Show final frame
    cv2.imshow("Color Detection", frame)

    # Press 'q' to exit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
