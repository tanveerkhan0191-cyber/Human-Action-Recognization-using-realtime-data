import cv2
import numpy as np
from sklearn.ensemble import RandomForestClassifier
import pickle

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Camera not working")
    exit()

data = []
labels = []

print("Training Started...")
print("10 sec WALKING → 10 sec STANDING → 10 sec SITTING")

prev = None
count = 0

while count < 150:
    ret, frame = cap.read()

    if not ret or frame is None:
        continue

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    if prev is not None:
        diff = cv2.absdiff(prev, gray)
        movement = np.sum(diff)

        edges = cv2.Canny(gray, 50, 150)
        edge_count = np.sum(edges)

        feature = [movement, edge_count]

      
        if count < 50:
            label = "Walking"
        elif count < 100:
            label = "Standing"
        else:
            label = "Sitting"

        data.append(feature)
        labels.append(label)

        count += 1

        cv2.putText(frame, f"{label} ({count})", (20,50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)

    prev = gray

    cv2.imshow("Training", frame)

    if cv2.waitKey(1) == 27:
        break

cap.release()
cv2.destroyAllWindows()


model = RandomForestClassifier()
model.fit(data, labels)


pickle.dump(model, open("predictor/action_model.pkl", "wb"))

print(" Model trained & saved")