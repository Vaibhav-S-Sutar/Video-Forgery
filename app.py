import cv2
import numpy as np
from flask import Flask, render_template, request, redirect, url_for, send_from_directory
import os

app = Flask(__name__)
UPLOAD_FOLDER = "uploads"
OUTPUT_FOLDER = "outputs"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["OUTPUT_FOLDER"] = OUTPUT_FOLDER


def process_video(input_path, output_path):
    cap = cv2.VideoCapture(input_path)
    fourcc = cv2.VideoWriter_fourcc(*"avc1")  # Browser-compatible codec
    fps = int(cap.get(cv2.CAP_PROP_FPS)) or 25
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    fgbg = cv2.createBackgroundSubtractorMOG2()
    kernel = np.ones((5, 5), np.uint8)
    tampering_times = []
    forged = False

    frame_num = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        a = 0
        fgmask = fgbg.apply(frame)
        fgmask = cv2.erode(fgmask, kernel, iterations=5)
        fgmask = cv2.dilate(fgmask, kernel, iterations=5)

        contours, _ = cv2.findContours(fgmask, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in contours:
            x, y, w, h = cv2.boundingRect(cnt)
            if w >= 40 or h >= 40:
                a += w * h
                cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

        if a >= frame.shape[0] * frame.shape[1] / 3:
            forged = True
            sec = frame_num / fps
            minutes = int(sec // 60)
            seconds = int(sec % 60)
            milliseconds = int((sec - int(sec)) * 1000)
            time_str = f"{minutes:02d}:{seconds:02d}.{milliseconds:03d}"
            if len(tampering_times) == 0 or tampering_times[-1] != time_str:
                tampering_times.append(time_str)
            cv2.putText(frame, "TAMPERING DETECTED", (10, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 3)

        out.write(frame)
        frame_num += 1

    cap.release()
    out.release()
    return forged, tampering_times


@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "POST":
        if "video" not in request.files:
            return redirect(request.url)

        file = request.files["video"]
        if file.filename == "":
            return redirect(request.url)

        input_path = os.path.join(app.config["UPLOAD_FOLDER"], file.filename)
        output_path = os.path.join(app.config["OUTPUT_FOLDER"], "processed_" + file.filename)
        file.save(input_path)

        forged, tampering_times = process_video(input_path, output_path)

        return render_template("result.html",
                               video_file="processed_" + file.filename,
                               forged=forged,
                               tampering_times=tampering_times)
    return render_template("index.html")


@app.route("/outputs/<filename>")
def outputs(filename):
    return send_from_directory(app.config["OUTPUT_FOLDER"], filename)


if __name__ == "__main__":
    print(">>> Starting Video Tampering Flask App")
    app.run(debug=True)
