import ultralytics

from ultralytics import YOLO
import cv2
from google.colab.patches import cv2_imshow
from torch import classes

model=YOLO("yolo11n.pt")

from google.colab import files
uploaded=files.upload()
image_path=list(uploaded.keys())[0]
print("uploaded file",image_path)

results=model.predict(source=image_path,classes=[2])
car_boxes=results[0].boxes
car_count=len(car_boxes)

print("number of cars:",car_count)
annotated_frame=results[0].plot()
cv2_imshow(annotated_frame)