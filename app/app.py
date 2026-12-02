
import os
import json
import uuid

from flask import (
    Flask,
    render_template,
    request,
    url_for,
    jsonify,
)
from werkzeug.utils import secure_filename
from PIL import Image, UnidentifiedImageError

from inference import predict_plant
from yolo_box import annotate_plant


# --------------------------------------------------
# Flask configuration
# --------------------------------------------------

app = Flask(__name__)

app.secret_key = os.environ.get(
    "FLASK_SECRET_KEY",
    "medicinal-plant-demo-change-this-key"
)

APP_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_FOLDER = os.path.join(APP_DIR, "static", "uploads")
DEMO_FOLDER = os.path.join(APP_DIR, "static", "demo_all")
MANIFEST_PATH = os.path.join(DEMO_FOLDER, "manifest.json")

ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "webp"}
MAX_CONTENT_LENGTH = 10 * 1024 * 1024

app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["MAX_CONTENT_LENGTH"] = MAX_CONTENT_LENGTH

os.makedirs(UPLOAD_FOLDER, exist_ok=True)


# --------------------------------------------------
# Helper functions
# --------------------------------------------------

def allowed_file(filename):
    return (
        "." in filename
        and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS
    )


def load_demo_plants():
    if not os.path.isfile(MANIFEST_PATH):
        return []

    try:
        with open(MANIFEST_PATH, "r", encoding="utf-8") as file:
            plants = json.load(file)

        return plants if isinstance(plants, list) else []

    except (OSError, json.JSONDecodeError) as error:
        app.logger.error("Could not load demo manifest: %s", error)
        return []


def json_error(message, status_code=400):
    return jsonify({
        "success": False,
        "error": message
    }), status_code


# --------------------------------------------------
# Home page
# --------------------------------------------------

@app.route("/")
def index():
    return render_template("index.html")


# --------------------------------------------------
# Predict plant from uploaded image
# --------------------------------------------------

@app.route("/predict", methods=["POST"])
def predict():

    uploaded_file = request.files.get("image")

    if uploaded_file is None or not uploaded_file.filename:
        return json_error("Please select a plant image.")

    if not allowed_file(uploaded_file.filename):
        return json_error("Upload a JPG, JPEG, PNG, or WEBP image.")

    safe_filename = secure_filename(uploaded_file.filename)

    if not safe_filename or "." not in safe_filename:
        return json_error("The uploaded filename is invalid.")

    extension = safe_filename.rsplit(".", 1)[1].lower()

    saved_filename = f"{uuid.uuid4().hex}.{extension}"
    saved_path = os.path.join(
        app.config["UPLOAD_FOLDER"],
        saved_filename
    )

    annotated_filename = f"{uuid.uuid4().hex}_detected.jpg"
    annotated_path = os.path.join(
        app.config["UPLOAD_FOLDER"],
        annotated_filename
    )

    try:
        uploaded_file.save(saved_path)

        with Image.open(saved_path) as image:
            image.load()
            rgb_image = image.convert("RGB")

            # ViT performs plant classification.
            result = predict_plant(rgb_image)

            if not isinstance(result, dict):
                raise ValueError(
                    "The prediction function did not return a dictionary."
                )

            # Original image is the default.
            image_url = url_for(
                "static",
                filename=f"uploads/{saved_filename}"
            )

            # YOLO annotation is optional.
            try:
                has_detections = annotate_plant(
                    rgb_image,
                    annotated_path
                )

                if (
                    has_detections
                    and os.path.isfile(annotated_path)
                ):
                    image_url = url_for(
                        "static",
                        filename=f"uploads/{annotated_filename}"
                    )

                elif os.path.isfile(annotated_path):
                    os.remove(annotated_path)

            except Exception:
                app.logger.exception(
                    "YOLO annotation failed. Using original image."
                )

                if os.path.isfile(annotated_path):
                    os.remove(annotated_path)

        result["uploaded_image"] = image_url

        return jsonify({
            "success": True,
            "result": result,
            "image_url": image_url
        })

    except (UnidentifiedImageError, OSError):
        app.logger.exception(
            "The uploaded file could not be read or processed."
        )

        for file_path in (saved_path, annotated_path):
            if os.path.exists(file_path):
                os.remove(file_path)

        return json_error(
            "The image could not be opened or processed."
        )

    except Exception:
        app.logger.exception(
            "Plant prediction failed."
        )

        for file_path in (saved_path, annotated_path):
            if os.path.exists(file_path):
                os.remove(file_path)

        return json_error(
            "Image processing failed. Check the Flask terminal.",
            500
        )


# --------------------------------------------------
# Verified examples from all plant classes
# --------------------------------------------------

@app.route("/demo-all")
def demo_all():

    plants = load_demo_plants()

    return render_template(
        "demo_all.html",
        plants=plants
    )


# --------------------------------------------------
# JSON API for plant gallery
# --------------------------------------------------

@app.route("/api/plants", methods=["GET"])
def list_demo_plants():

    plants = load_demo_plants()

    return jsonify({
        "count": len(plants),
        "plants": plants
    })


# --------------------------------------------------
# Demo prediction
# --------------------------------------------------

@app.route("/demo-predict", methods=["POST"])
def demo_predict():

    plants = load_demo_plants()
    filename = request.form.get("filename", "").strip()

    selected_plant = next(
        (
            plant for plant in plants
            if plant.get("filename") == filename
        ),
        None
    )

    if selected_plant is None:
        return "Please select a valid demo plant image.", 400

    if os.path.basename(filename) != filename:
        return "Invalid demo image filename.", 400

    image_path = os.path.join(
        app.static_folder,
        "demo_all",
        filename
    )

    if not os.path.isfile(image_path):
        return "The selected demo image could not be found.", 404

    annotated_filename = f"{uuid.uuid4().hex}_detected.jpg"
    annotated_path = os.path.join(
        app.config["UPLOAD_FOLDER"],
        annotated_filename
    )

    try:
        with Image.open(image_path) as image:
            image.load()
            rgb_image = image.convert("RGB")

            result = predict_plant(rgb_image)

            if not isinstance(result, dict):
                raise ValueError(
                    "The prediction function did not return a dictionary."
                )

            # Default to the original demo image.
            image_url = url_for(
                "static",
                filename=f"demo_all/{filename}"
            )

            # YOLO annotation is optional.
            try:
                has_detections = annotate_plant(
                    rgb_image,
                    annotated_path
                )

                if (
                    has_detections
                    and os.path.isfile(annotated_path)
                ):
                    image_url = url_for(
                        "static",
                        filename=f"uploads/{annotated_filename}"
                    )

                elif os.path.isfile(annotated_path):
                    os.remove(annotated_path)

            except Exception:
                app.logger.exception(
                    "Demo YOLO annotation failed. Using original image."
                )

                if os.path.isfile(annotated_path):
                    os.remove(annotated_path)

        result["uploaded_image"] = image_url
        result["demo_mode"] = True

        return render_template(
            "index.html",
            result=result
        )

    except Exception:
        app.logger.exception("Live demo prediction failed.")

        if os.path.isfile(annotated_path):
            os.remove(annotated_path)

        return "Demo prediction failed. Check the Flask terminal.", 500


# --------------------------------------------------
# Error handlers
# --------------------------------------------------

@app.errorhandler(413)
def file_too_large(error):

    return json_error(
        "The image is too large. The maximum upload size is 10 MB.",
        413
    )


@app.errorhandler(404)
def page_not_found(error):

    return "Page not found.", 404


# --------------------------------------------------
# Start application
# --------------------------------------------------

if __name__ == "__main__":

    app.run(
        host="127.0.0.1",
        port=5000,
        debug=False
    )
