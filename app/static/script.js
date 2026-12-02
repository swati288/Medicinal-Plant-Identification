let selectedFile = null;

let cameraStream = null;


// ============================================================
// ELEMENTS
// ============================================================

const imageInput =
    document.getElementById("imageInput");

const cameraButton =
    document.getElementById("cameraButton");

const cameraContainer =
    document.getElementById("cameraContainer");

const camera =
    document.getElementById("camera");

const canvas =
    document.getElementById("canvas");

const captureButton =
    document.getElementById("captureButton");

const closeCameraButton =
    document.getElementById("closeCameraButton");

const previewContainer =
    document.getElementById("previewContainer");

const previewImage =
    document.getElementById("previewImage");

const analyzeButton =
    document.getElementById("analyzeButton");

const loading =
    document.getElementById("loading");

const errorBox =
    document.getElementById("error");

const result =
    document.getElementById("result");

const resultImage =
    document.getElementById("resultImage");

const plantName =
    document.getElementById("plantName");

const scientificName =
    document.getElementById("scientificName");

const confidence =
    document.getElementById("confidence");

const confidenceFill =
    document.getElementById("confidenceFill");

const confidenceStatus =
    document.getElementById("confidenceStatus");

const description =
    document.getElementById("description");

const uses =
    document.getElementById("uses");

const tryAgainButton =
    document.getElementById("tryAgainButton");


// ============================================================
// FILE SELECTION
// ============================================================

imageInput.addEventListener(
    "change",
    function () {

        if (
            !this.files ||
            !this.files.length
        ) {

            return;
        }

        selectedFile =
            this.files[0];

        showPreview(
            selectedFile
        );
    }
);


// ============================================================
// SHOW PREVIEW
// ============================================================

function showPreview(file) {

    if (!file.type.startsWith("image/")) {

        showError(
            "Please select a valid image."
        );

        return;
    }

    const reader =
        new FileReader();

    reader.onload = function (event) {

        previewImage.src =
            event.target.result;

        previewContainer
            .classList
            .remove("hidden");

        result
            .classList
            .add("hidden");

        errorBox
            .classList
            .add("hidden");
    };

    reader.readAsDataURL(file);
}


// ============================================================
// CAMERA OPEN
// ============================================================

cameraButton.addEventListener(
    "click",
    async function () {

        try {

            cameraStream =
                await navigator.mediaDevices.getUserMedia({
                    video: {
                        facingMode: "environment"
                    },
                    audio: false
                });

            camera.srcObject =
                cameraStream;

            cameraContainer
                .classList
                .remove("hidden");

            errorBox
                .classList
                .add("hidden");

        }

        catch (error) {

            console.error(
                error
            );

            showError(
                "Unable to access the camera. " +
                "Please allow camera permission " +
                "or use image upload."
            );
        }
    }
);


// ============================================================
// CAPTURE IMAGE
// ============================================================

captureButton.addEventListener(
    "click",
    function () {

        if (!cameraStream) {

            return;
        }

        canvas.width =
            camera.videoWidth;

        canvas.height =
            camera.videoHeight;

        const context =
            canvas.getContext("2d");

        context.drawImage(
            camera,
            0,
            0,
            canvas.width,
            canvas.height
        );

        canvas.toBlob(
            function (blob) {

                selectedFile =
                    new File(
                        [blob],
                        "camera_capture.jpg",
                        {
                            type:
                                "image/jpeg"
                        }
                    );

                previewImage.src =
                    URL.createObjectURL(
                        selectedFile
                    );

                previewContainer
                    .classList
                    .remove("hidden");

                stopCamera();

            },
            "image/jpeg",
            0.95
        );
    }
);


// ============================================================
// CLOSE CAMERA
// ============================================================

closeCameraButton.addEventListener(
    "click",
    function () {

        stopCamera();

    }
);


// ============================================================
// STOP CAMERA
// ============================================================

function stopCamera() {

    if (cameraStream) {

        cameraStream
            .getTracks()
            .forEach(
                function (track) {

                    track.stop();

                }
            );

        cameraStream = null;
    }

    camera.srcObject = null;

    cameraContainer
        .classList
        .add("hidden");
}


// ============================================================
// ANALYZE IMAGE
// ============================================================

analyzeButton.addEventListener(
    "click",
    async function () {

        if (!selectedFile) {

            showError(
                "Please upload or capture an image first."
            );

            return;
        }

        await analyzeImage();

    }
);


// ============================================================
// ANALYZE
// ============================================================

async function analyzeImage() {

    const formData =
        new FormData();

    formData.append(
        "image",
        selectedFile
    );

    loading
        .classList
        .remove("hidden");

    errorBox
        .classList
        .add("hidden");

    result
        .classList
        .add("hidden");

    analyzeButton.disabled =
        true;

    try {

        const response =
            await fetch(
                "/predict",
                {
                    method: "POST",
                    body: formData
                }
            );

        const data =
            await response.json();

        if (!response.ok ||
            !data.success) {

            throw new Error(
                data.error ||
                "Prediction failed."
            );
        }

        displayResult(
            data
        );

    }

    catch (error) {

        console.error(
            error
        );

        showError(
            error.message ||
            "Unable to analyze image."
        );

    }

    finally {

        loading
            .classList
            .add("hidden");

        analyzeButton.disabled =
            false;
    }
}


// ============================================================
// DISPLAY RESULT
// ============================================================

function displayResult(data) {

    const r =
        data.result;

    plantName.textContent =
        formatPlantName(
            r.plant_name
        );

    scientificName.textContent =
        r.scientific_name;

    confidence.textContent =
        r.confidence + "%";

    confidenceFill.style.width =
        Math.min(
            r.confidence,
            100
        ) + "%";

    confidenceStatus.textContent =
        r.confidence_status;

    description.textContent =
        r.description;

    uses.innerHTML = "";

    if (
        r.uses &&
        r.uses.length
    ) {

        r.uses.forEach(
            function (use) {

                const li =
                    document.createElement(
                        "li"
                    );

                li.textContent =
                    use;

                uses.appendChild(
                    li
                );
            }
        );

    }

    else {

        const li =
            document.createElement(
                "li"
            );

        li.textContent =
            "Information not available.";

        uses.appendChild(
            li
        );
    }


    resultImage.src =
        data.image_url;


    result
        .classList
        .remove("hidden");

    result.scrollIntoView({
        behavior: "smooth"
    });
}


// ============================================================
// FORMAT PLANT NAME
// ============================================================

function formatPlantName(name) {

    return name
        .replaceAll(
            "_",
            " "
        );
}


// ============================================================
// ERROR
// ============================================================

function showError(message) {

    errorBox.textContent =
        message;

    errorBox
        .classList
        .remove("hidden");

    errorBox.scrollIntoView({
        behavior: "smooth"
    });
}


// ============================================================
// TRY AGAIN
// ============================================================

tryAgainButton.addEventListener(
    "click",
    function () {

        selectedFile = null;

        imageInput.value = "";

        previewContainer
            .classList
            .add("hidden");

        result
            .classList
            .add("hidden");

        errorBox
            .classList
            .add("hidden");

        window.scrollTo({
            top: 0,
            behavior: "smooth"
        });
    }
);


// ============================================================
// PAGE CLEANUP
// ============================================================

window.addEventListener(
    "beforeunload",
    function () {

        stopCamera();

    }
);