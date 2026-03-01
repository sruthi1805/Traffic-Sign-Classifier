from flask import Flask, render_template, request
import tensorflow as tf
import numpy as np
from PIL import Image
import os

app = Flask(__name__)

# Load trained model
model = tf.keras.models.load_model("traffic_sign_classifier.h5")

# GTSRB class names (43)
class_names = [
    'Speed limit (20km/h)','Speed limit (30km/h)','Speed limit (50km/h)',
    'Speed limit (60km/h)','Speed limit (70km/h)','Speed limit (80km/h)',
    'End of speed limit (80km/h)','Speed limit (100km/h)','Speed limit (120km/h)',
    'No passing','No passing for vehicles over 3.5 metric tons',
    'Right-of-way at the next intersection','Priority road','Yield','Stop',
    'No vehicles','Vehicles over 3.5 metric tons prohibited','No entry',
    'General caution','Dangerous curve to the left','Dangerous curve to the right',
    'Double curve','Bumpy road','Slippery road','Road narrows on the right',
    'Road work','Traffic signals','Pedestrians','Children crossing',
    'Bicycles crossing','Beware of ice/snow','Wild animals crossing',
    'End of all speed and passing limits','Turn right ahead','Turn left ahead',
    'Ahead only','Go straight or right','Go straight or left',
    'Keep right','Keep left','Roundabout mandatory',
    'End of no passing','End of no passing by vehicles over 3.5 metric tons'
]

def preprocess_image(img):
    img = img.resize((32, 32))
    img = np.array(img) / 255.0
    img = np.expand_dims(img, axis=0)
    return img

@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None
    image_path = None

    if request.method == "POST":
        file = request.files["image"]
        if file:
            img = Image.open(file).convert("RGB")
            img_array = preprocess_image(img)
            result = model.predict(img_array)
            predicted_class = np.argmax(result)
            prediction = class_names[predicted_class]

            image_path = os.path.join("static", file.filename)
            img.save(image_path)

    return render_template("index.html", prediction=prediction, image=image_path)

if __name__ == "__main__":
    app.run(debug=True)