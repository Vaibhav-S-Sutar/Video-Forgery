import cv2
import numpy as np
from flask import Flask, render_template, request, redirect, url_for, send_from_directory, flash, jsonify
import os
import time
from werkzeug.utils import secure_filename
import threading
from datetime import datetime
import logging
import mimetypes

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = Flask(__name__)
app.secret_key = os.urandom(24)  # Required for flashing messages

# Configuration
UPLOAD_FOLDER = "uploads"
OUTPUT_FOLDER = "outputs"
ALLOWED_EXTENSIONS = {'mp4', 'avi', 'mov', 'mkv'}
MAX_CONTENT_LENGTH = 500 * 1024 * 1024  # 500MB max file size

# Create necessary folders
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["OUTPUT_FOLDER"] = OUTPUT_FOLDER
app.config['MAX_CONTENT_LENGTH'] = MAX_CONTENT_LENGTH

# Store processing status
processing_status = {}


def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def cleanup_old_files(folder, max_age_hours=24):
    """Clean up files older than max_age_hours in the specified folder."""
    current_time = time.time()
    for filename in os.listdir(folder):
        filepath = os.path.join(folder, filename)
        if os.path.isfile(filepath):
            file_age = current_time - os.path.getmtime(filepath)
            if file_age > max_age_hours * 3600:
                try:
                    os.remove(filepath)
                    logger.info(f"Cleaned up old file: {filename}")
                except Exception as e:
                    logger.error(f"Error cleaning up {filename}: {str(e)}")

def process_video(input_path, output_path, session_id):
    """Process video with improved error handling and progress tracking."""
    cap = None
    out = None
    try:
        # Update processing status
        processing_status[session_id] = {
            'status': 'starting',
            'progress': 0,
            'message': 'Initializing video processing...',
            'result': {
                'forged': False,
                'tampering_times': [],
                'output_file': None
            }
        }

        # Initialize video capture
        cap = cv2.VideoCapture(input_path)
        if not cap.isOpened():
            raise ValueError("Failed to open input video file")

        # Get video properties with validation
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        if fps <= 0:
            fps = 25  # Fallback FPS if detection fails
            logger.warning(f"Invalid FPS detected, using fallback value: {fps}")

        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if width <= 0 or height <= 0:
            raise ValueError("Invalid video dimensions detected")

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        # Initialize video writer
        fourcc = cv2.VideoWriter_fourcc(*"avc1")
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        if not out.isOpened():
            raise ValueError("Failed to create output video file")

        # Initialize detection parameters
        fgbg = cv2.createBackgroundSubtractorMOG2()
        kernel = np.ones((5, 5), np.uint8)
        tampering_times = []
        forged = False

        frame_num = 0
        processing_start_time = time.time()

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            # Update progress every 30 frames
            if frame_num % 30 == 0:
                progress = (frame_num / total_frames) * 100 if total_frames > 0 else 0
                elapsed_time = time.time() - processing_start_time
                processing_status[session_id] = {
                    'status': 'processing',
                    'progress': progress,
                    'message': f'Processing frame {frame_num}'
                }

            # Process frame
            try:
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
                    # Validate the frame detection
                    if frame_num > 0:  # Skip the first frame to avoid false positives
                        forged = True
                        sec = frame_num / fps
                        minutes = int(sec // 60)
                        seconds = int(sec % 60)
                        milliseconds = int((sec - int(sec)) * 1000)
                        time_str = f"{minutes:02d}:{seconds:02d}.{milliseconds:03d}"
                        
                        # Add timestamp only if it's not too close to the previous one
                        if len(tampering_times) == 0 or (
                            len(tampering_times) > 0 and
                            abs(sec - float(tampering_times[-1].split(':')[0]) * 60 - 
                                float(tampering_times[-1].split(':')[1].split('.')[0])) >= 0.5
                        ):
                            tampering_times.append(time_str)
                            
                        cv2.putText(frame, "TAMPERING DETECTED", (10, 40),
                                  cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 3)
                        
                        # Update processing status with current detection
                        processing_status[session_id]['result']['forged'] = True
                        processing_status[session_id]['result']['tampering_times'] = tampering_times.copy()

                out.write(frame)
                frame_num += 1

            except Exception as e:
                logger.error(f"Error processing frame {frame_num}: {str(e)}")
                continue

        # Only update the result when processing is actually complete
        processing_status[session_id].update({
            'status': 'completed',
            'progress': 100,
            'message': 'Processing completed successfully',
            'result': {
                'forged': forged,
                'tampering_times': tampering_times if forged else [],
                'output_file': os.path.basename(output_path)
            }
        })
        
        return forged, tampering_times

    except Exception as e:
        error_message = f"Video processing error: {str(e)}"
        logger.error(error_message)
        processing_status[session_id] = {
            'status': 'error',
            'progress': 0,
            'message': error_message
        }
        raise

    finally:
        # Clean up resources
        if cap is not None:
            cap.release()
        if out is not None:
            out.release()


def process_video_async(input_path, output_path, session_id):
    """Asynchronous video processing wrapper"""
    try:
        forged, tampering_times = process_video(input_path, output_path, session_id)
        processing_status[session_id]['result'] = {
            'forged': forged,
            'tampering_times': tampering_times,
            'output_file': os.path.basename(output_path)
        }
    except Exception as e:
        logger.error(f"Async processing error: {str(e)}")
        processing_status[session_id]['status'] = 'error'
        processing_status[session_id]['message'] = str(e)

@app.route("/", methods=["GET", "POST"])
def index():
    # Clean up old files periodically
    cleanup_old_files(app.config["UPLOAD_FOLDER"])
    cleanup_old_files(app.config["OUTPUT_FOLDER"])

    if request.method == "POST":
        if "video" not in request.files:
            flash("No video file uploaded", "error")
            return redirect(request.url)

        file = request.files["video"]
        if file.filename == "":
            flash("No selected file", "error")
            return redirect(request.url)

        if not allowed_file(file.filename):
            flash(f"Invalid file type. Allowed types are: {', '.join(ALLOWED_EXTENSIONS)}", "error")
            return redirect(request.url)

        try:
            filename = secure_filename(file.filename)
            session_id = str(int(time.time() * 1000))  # Create unique session ID
            
            # Create unique filenames with timestamp
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            input_filename = f"{timestamp}_{filename}"
            output_filename = f"processed_{timestamp}_{filename}"
            
            input_path = os.path.join(app.config["UPLOAD_FOLDER"], input_filename)
            output_path = os.path.join(app.config["OUTPUT_FOLDER"], output_filename)

            # Save the uploaded file
            file.save(input_path)

            # Start processing in a separate thread
            processing_thread = threading.Thread(
                target=process_video_async,
                args=(input_path, output_path, session_id)
            )
            processing_thread.start()

            return render_template(
                "result.html",
                session_id=session_id,
                video_file=output_filename
            )

        except Exception as e:
            logger.error(f"Upload error: {str(e)}")
            flash(f"Error processing upload: {str(e)}", "error")
            return redirect(request.url)

    return render_template("index.html")


@app.route("/status/<session_id>")
def get_status(session_id):
    """Get the processing status for a given session"""
    status = processing_status.get(session_id, {
        'status': 'not_found',
        'progress': 0,
        'message': 'Processing session not found'
    })
    return jsonify(status)

@app.route("/outputs/<filename>")
def outputs(filename):
    """Serve processed video files with security checks"""
    try:
        # Validate filename
        if not secure_filename(filename) == filename:
            raise ValueError("Invalid filename")
        
        # Check if file exists
        file_path = os.path.join(app.config["OUTPUT_FOLDER"], filename)
        if not os.path.exists(file_path):
            raise FileNotFoundError("File not found")
        
        # Verify file type
        mime_type, _ = mimetypes.guess_type(filename)
        if not mime_type or not mime_type.startswith('video/'):
            raise ValueError("Invalid file type")
        
        return send_from_directory(app.config["OUTPUT_FOLDER"], filename)
    
    except Exception as e:
        logger.error(f"Error serving file {filename}: {str(e)}")
        return "File not found", 404

@app.errorhandler(413)
def request_entity_too_large(error):
    """Handle file size exceeded error"""
    flash(f"File too large. Maximum size is {MAX_CONTENT_LENGTH/(1024*1024)}MB", "error")
    return redirect(url_for('index'))

if __name__ == "__main__":
    print(">>> Starting Video Tampering Flask App")
    # In production, set debug=False and add proper host/port configuration
    app.run(debug=True)
