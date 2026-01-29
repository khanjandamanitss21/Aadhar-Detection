from flask import Flask, render_template, request
from ultralytics import YOLO
from PIL import Image
import numpy as np
import os
import uuid

app = Flask(__name__)
model = YOLO("best.pt")

UPLOAD_FOLDER = "static/uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

@app.route("/", methods=["GET", "POST"])
def index():
    result_image = None

    if request.method == "POST":
        file = request.files.get("image")
        if file:
            img = Image.open(file).convert("RGB")
            img_np = np.array(img)

            results = model(img_np, conf=0.15)
            plotted = results[0].plot()

            filename = f"{uuid.uuid4().hex}.jpg"
            save_path = os.path.join(UPLOAD_FOLDER, filename)

            Image.fromarray(plotted).save(save_path)
            result_image = filename

    return render_template("index.html", result_image=result_image)


if __name__ == "__main__":
    print("🚀 Flask server starting...")
    app.run(host="0.0.0.0", port=5000, debug=True)
