
import os
import uuid
import numpy as np
import tensorflow as tf

from flask import Flask, request, render_template_string
from PIL import Image, UnidentifiedImageError
from werkzeug.utils import secure_filename

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 5 * 1024 * 1024

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_FOLDER = os.path.join(BASE_DIR, "static", "uploads")
MODEL_PATH = os.path.join(BASE_DIR, "plant_disease_model.keras")
CLASS_PATH = os.path.join(BASE_DIR, "class_names.txt")

os.makedirs(UPLOAD_FOLDER, exist_ok=True)

ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png", "webp"}

# LOAD MODEL
model = None
classes = []

try:
    if os.path.exists(MODEL_PATH):
        model = tf.keras.models.load_model(MODEL_PATH)
    elif os.path.exists(os.path.join(BASE_DIR, "plant_disease_model.h5")):
        model = tf.keras.models.load_model(
            os.path.join(BASE_DIR, "plant_disease_model.h5")
        )

    if os.path.exists(CLASS_PATH):
        with open(CLASS_PATH, "r") as f:
            classes = [x.strip() for x in f if x.strip()]

    print("Model loaded!" if model is not None else "Model not found!")

except Exception as e:
    print("Model error:", e)


# AI PREDICTION
def predict_disease(image_path):

    if model is None or not classes:
        raise ValueError("AI model or class_names.txt missing.")

    img = Image.open(image_path).convert("RGB")
    img = img.resize((224, 224))

    arr = np.array(img, dtype=np.float32)
    arr = np.expand_dims(arr, axis=0)

    prediction = model.predict(arr, verbose=0)[0]

    if len(prediction) != len(classes):
        raise ValueError("Model classes do not match class_names.txt")

    index = int(np.argmax(prediction))
    result = classes[index]

    confidence = round(float(prediction[index]) * 100, 2)

    health_score = round(
        sum(
            float(prediction[i]) * 100
            for i, name in enumerate(classes)
            if "healthy" in name.lower()
        ), 2
    )

    if "healthy" in result.lower():
        status = "Healthy Plant"
    else:
        status = "Disease Detected"

    return result, confidence, status, health_score


# WEBSITE DESIGN
HTML = """
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1">

<title>PlantCare AI</title>

<link href="https://fonts.googleapis.com/css2?family=Poppins:wght@400;500;600;700;800&display=swap" rel="stylesheet">

<style>

* {
    margin: 0;
    padding: 0;
    box-sizing: border-box;
    font-family: Poppins, sans-serif;
}

body {
    background: #f5faf5;
    color: #193c28;
}

nav {
    background: white;
    padding: 22px 8%;
    display: flex;
    justify-content: space-between;
    align-items: center;
}

.logo {
    font-size: 25px;
    font-weight: 800;
}

.logo span, h1 span {
    color: #43a66a;
}

nav a {
    text-decoration: none;
    color: white;
    background: #217b45;
    padding: 12px 23px;
    border-radius: 30px;
}

.hero {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 40px;
    padding: 75px 8%;
}

.content {
    flex: 1;
}

.tag {
    display: inline-block;
    color: #25834c;
    background: #e0f3e5;
    padding: 9px 17px;
    border-radius: 25px;
    font-size: 12px;
    font-weight: 700;
}

h1 {
    font-size: clamp(40px, 5vw, 65px);
    margin: 25px 0;
    line-height: 1.2;
}

.hero p {
    color: #718176;
    line-height: 1.9;
    margin-bottom: 30px;
}

.hero img {
    width: 48%;
    height: 390px;
    object-fit: cover;
    border-radius: 25px;
}

.btn {
    display: inline-block;
    padding: 14px 30px;
    background: #25834c;
    color: white;
    border: none;
    border-radius: 30px;
    cursor: pointer;
    font-weight: 600;
    text-decoration: none;
}

.btn:hover {
    background: #155b32;
}

.features {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 22px;
    padding: 35px 8%;
}

.feature {
    padding: 30px;
    background: white;
    border-radius: 18px;
    box-shadow: 0 5px 20px #00000008;
}

.feature h2 {
    color: #43a66a;
}

.feature h3 {
    margin: 12px 0;
}

.feature p {
    color: #78877d;
    font-size: 14px;
}

.detect {
    text-align: center;
    background: #eaf5e9;
    padding: 75px 8%;
}

.detect h2 {
    font-size: 32px;
    margin: 22px 0 12px;
}

.detect > p {
    color: #718176;
    margin-bottom: 30px;
}

.upload {
    max-width: 650px;
    margin: auto;
    background: white;
    border: 2px dashed #64a77b;
    padding: 45px 20px;
    border-radius: 20px;
}

.upload h3 {
    margin: 12px 0;
}

.upload p {
    font-size: 13px;
    color: #78877d;
}

input[type=file] {
    margin: 25px 0;
    max-width: 100%;
}

.result {
    max-width: 650px;
    margin: 35px auto;
    background: white;
    padding: 35px;
    border-radius: 20px;
    box-shadow: 0 5px 25px #00000010;
}

.result img {
    width: 220px;
    max-width: 100%;
    margin: 20px 0;
    border-radius: 15px;
}

.result h3 {
    color: #23834b;
    margin: 15px;
}

.healthy {
    color: #168044;
    background: #e2f7e9;
    padding: 16px;
    border-radius: 12px;
    margin-top: 15px;
}

.diseased {
    color: #b33a35;
    background: #ffe9e7;
    padding: 16px;
    border-radius: 12px;
    margin-top: 15px;
}

.score-number {
    font-size: 55px;
    color: #25834c;
    font-weight: 800;
    margin: 15px;
}

.progress-bg {
    background: #e1e9e2;
    height: 18px;
    border-radius: 20px;
    overflow: hidden;
    margin: 15px 0 25px;
}

.progress-fill {
    background: #43a66a;
    height: 18px;
    border-radius: 20px;
}

.error {
    margin: 25px auto;
    color: #a52b2b;
    background: white;
    padding: 18px;
    border-radius: 12px;
    max-width: 650px;
}

footer {
    background: #173d29;
    color: white;
    text-align: center;
    padding: 40px 15px;
    line-height: 2;
}

@media(max-width: 768px) {
    .hero {
        flex-direction: column;
    }

    .hero img {
        width: 100%;
        height: 270px;
    }

    .features {
        grid-template-columns: 1fr;
    }
}

</style>
</head>

<body>

<nav>
    <div class="logo">🌿 PlantCare <span>AI</span></div>
    <a href="#detect">Get Started ↗</a>
</nav>

<section class="hero">

    <div class="content">

        <span class="tag">SMART PLANT HEALTH SYSTEM</span>

        <h1>
            Healthy Plants.<br>
            <span>Better Future.</span>
        </h1>

        <p>
        Detect plant diseases using Artificial Intelligence.
        Upload a leaf image and discover your plant's health.
        </p>

        <a href="#detect" class="btn">Detect Disease →</a>

    </div>

    <img
    src="https://images.unsplash.com/photo-1416879595882-3373a0480b5b?w=900"
    alt="Green Plants">

</section>

<section class="features">

    <div class="feature">
        <h2>01</h2>
        <h3>📷 Upload Image</h3>
        <p>Upload a clear picture of a plant leaf.</p>
    </div>

    <div class="feature">
        <h2>02</h2>
        <h3>🤖 AI Analysis</h3>
        <p>Our trained AI model analyzes the image.</p>
    </div>

    <div class="feature">
        <h2>03</h2>
        <h3>🌱 Get Results</h3>
        <p>View disease prediction and plant health score.</p>
    </div>

</section>

<section class="detect" id="detect">

    <span class="tag">AI POWERED DETECTION</span>

    <h2>Check Your Plant's Health</h2>

    <p>Upload a leaf image to start analysis.</p>

    <form method="POST" enctype="multipart/form-data" class="upload">

        <h3>📸 Upload Plant Leaf Image</h3>

        <p>Select JPG, PNG or WEBP image</p>

        <input
        type="file"
        name="image"
        accept=".jpg,.jpeg,.png,.webp"
        required>

        <br>

        <button class="btn" type="submit">
            Analyze Plant →
        </button>

    </form>

    {% if image %}

    <div class="result" id="report">

        <span class="tag">UPLOADED IMAGE</span>

        <h3>Your Plant Photo</h3>

        <img src="{{ image }}" alt="Uploaded plant">

    </div>

    {% endif %}

    {% if result %}

    <div class="result" id="report">

        <span class="tag">ANALYSIS COMPLETE</span>

        <h2>🌿 Plant Health Report</h2>

        <h3>{{ result }}</h3>

        {% if status == "Healthy Plant" %}

            <div class="healthy">
                ✅ Your Plant is Predicted to be Healthy!
            </div>

        {% else %}

            <div class="diseased">
                ⚠️ Disease Detected in Your Plant!
            </div>

        {% endif %}

        <h2 style="margin-top:25px;">
            Plant Health Score
        </h2>

        <div class="score-number">
            {{ health_score }}%
        </div>

        <div class="progress-bg">
            <div class="progress-fill"
                 style="width:{{ health_score }}%;">
            </div>
        </div>

        <p>
            AI Prediction Confidence: {{ confidence }}%
        </p>

        <p style="margin-top:20px;color:#78877d;font-size:13px;">
        This health score is an AI-based estimate, not a confirmed diagnosis.
        </p>

    </div>

    {% endif %}

    {% if error %}
    <div class="error">{{ error }}</div>
    {% endif %}

</section>

<footer>
    <h3>🌿 PlantCare AI</h3>
    <p>Smart Technology for a Greener Tomorrow.</p>
    <p>Silver Oak University | College Project</p>
    <p>© 2026 PlantCare AI</p>
</footer>

{% if result or error %}
<script>
window.addEventListener("load", function() {
    const report = document.getElementById("report");
    if (report) {
        report.scrollIntoView({
            behavior: "smooth",
            block: "center"
        });
    }
});
</script>
{% endif %}

</body>
</html>
"""


# HOME PAGE
@app.route("/", methods=["GET", "POST"])
def home():

    result = None
    confidence = None
    status = None
    health_score = None
    image_url = None
    error = None

    if request.method == "POST":

        file = request.files.get("image")

        if not file or not file.filename:
            error = "Please select a plant image."

        elif "." not in file.filename or file.filename.rsplit(".", 1)[1].lower() not in ALLOWED_EXTENSIONS:
            error = "Please upload JPG, PNG or WEBP image."

        else:
            filename = secure_filename(file.filename)
            unique_name = str(uuid.uuid4()) + "_" + filename

            save_path = os.path.join(
                UPLOAD_FOLDER,
                unique_name
            )

            try:
                file.save(save_path)

                with Image.open(save_path) as test_image:
                    test_image.verify()

                image_url = "/static/uploads/" + unique_name

                result, confidence, status, health_score = predict_disease(
                    save_path
                )

            except (UnidentifiedImageError, OSError):
                error = "Invalid image. Please upload a valid plant photo."

            except Exception as e:
                error = "Prediction failed: " + str(e)

    return render_template_string(
        HTML,
        result=result,
        confidence=confidence,
        status=status,
        health_score=health_score,
        image=image_url,
        error=error
    )


# RUN WEBSITE
if __name__ == "__main__":
    app.run(
        host="127.0.0.1",
        port=5000,
        debug=False
    )
