from ultralytics import YOLO

model = YOLO('models/best (1).pt')
results = model.predict('input/08fd33_4.mp4', save=True)
print(results[0])
print('########################"')
for box in results[0].boxes:
    print(box)