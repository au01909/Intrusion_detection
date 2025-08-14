from flask import Flask, render_template, Response, jsonify
import cv2
import numpy as np
from threading import Lock
from collections import defaultdict, deque
import time
from datetime import datetime

app = Flask(__name__)

# Global variables
camera = None
detection_enabled = True
frame_lock = Lock()

class HybridIntruderDetector:
    def __init__(self):
        # Background subtraction for motion detection
        self.bg_subtractor = cv2.createBackgroundSubtractorMOG2(
            history=300,
            varThreshold=25,
            detectShadows=True
        )
        
        # Static object detection using frame differencing
        self.previous_frame = None
        self.static_objects = {}
        self.static_object_counter = 0
        
        # Morphological kernels
        self.kernel_small = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        self.kernel_medium = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        self.kernel_large = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        
        # Private area definition
        self.private_area = [(200, 150), (450, 350)]
        
        # Detection parameters
        self.min_contour_area = 800
        self.static_threshold = 30  # Frames to consider object as static
        self.frame_count = 0
        
        # Color coding
        self.colors = {
            'normal': (0, 255, 0),        # Green for normal objects
            'intruder': (0, 0, 255),      # Red for intruders
            'static_intruder': (255, 0, 255),  # Magenta for static intruders
            'private_area': (255, 255, 0)  # Yellow for private area
        }
        
        # Detection history
        self.detection_history = []
        self.activity_levels = deque(maxlen=30)
        self.detection_history = deque(maxlen=50)
        self.trackers = {}  # For tracking objects
        self.current_detections = []
        
        # Initialize with zero values to prevent NaN
        self.activity_levels.append(0.0)
        self.detection_history.append(0)
        
    def preprocess_frame(self, frame):
        """Enhanced preprocessing for better detection"""
        # Convert to grayscale for processing
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # Apply Gaussian blur to reduce noise
        gray_blur = cv2.GaussianBlur(gray, (21, 21), 0)
        
        # Enhance contrast
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        enhanced_gray = clahe.apply(gray_blur)
        
        return enhanced_gray
    
    def detect_motion_objects(self, frame):
        """Detect moving objects using background subtraction"""
        # Apply background subtraction
        fg_mask = self.bg_subtractor.apply(frame)
        
        # Morphological operations to clean up the mask
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, self.kernel_small)
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_CLOSE, self.kernel_medium)
        
        # Find contours
        contours, _ = cv2.findContours(fg_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        motion_objects = []
        for contour in contours:
            if cv2.contourArea(contour) > self.min_contour_area:
                x, y, w, h = cv2.boundingRect(contour)
                motion_objects.append({
                    'bbox': (x, y, w, h),
                    'type': 'motion',
                    'contour': contour
                })
        
        return motion_objects, fg_mask
    
    def detect_static_objects(self, current_frame):
        """Detect static objects using frame differencing and edge detection"""
        static_objects = []
        
        if self.previous_frame is not None:
            # Calculate frame difference
            frame_diff = cv2.absdiff(self.previous_frame, current_frame)
            
            # Apply threshold to get binary image
            _, thresh = cv2.threshold(frame_diff, 25, 255, cv2.THRESH_BINARY)
            
            # Dilate to fill gaps
            thresh = cv2.dilate(thresh, self.kernel_medium, iterations=2)
            
            # Find contours in the difference
            contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            for contour in contours:
                if cv2.contourArea(contour) > self.min_contour_area * 1.5:
                    x, y, w, h = cv2.boundingRect(contour)
                    static_objects.append({
                        'bbox': (x, y, w, h),
                        'type': 'static',
                        'contour': contour
                    })
        
        # Use edge detection for additional static object detection
        edges = cv2.Canny(current_frame, 50, 150)
        edges = cv2.dilate(edges, self.kernel_small, iterations=1)
        
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        for contour in contours:
            area = cv2.contourArea(contour)
            if area > self.min_contour_area:
                x, y, w, h = cv2.boundingRect(contour)
                # Filter by aspect ratio to avoid false positives
                aspect_ratio = w / h
                if 0.3 <= aspect_ratio <= 3.0:
                    static_objects.append({
                        'bbox': (x, y, w, h),
                        'type': 'edge_detection',
                        'contour': contour
                    })
        
        return static_objects
    
    def is_in_private_area(self, bbox):
        """Check if bounding box center is in private area"""
        x, y, w, h = bbox
        center_x = x + w // 2
        center_y = y + h // 2
        
        return (self.private_area[0][0] <= center_x <= self.private_area[1][0] and 
                self.private_area[0][1] <= center_y <= self.private_area[1][1])
    
    def classify_object(self, bbox, contour):
        """Simple object classification based on shape"""
        x, y, w, h = bbox
        aspect_ratio = w / h
        area = cv2.contourArea(contour)
        
        if 0.4 <= aspect_ratio <= 2.5 and area > 2000:
            return "Person", 0.8
        elif aspect_ratio > 3.0:
            return "Vehicle", 0.7
        elif area < 1000:
            return "Small Object", 0.5
        else:
            return "Object", 0.6
    
    def draw_enhanced_bounding_box(self, frame, bbox, color, label, thickness=3):
        """Draw enhanced bounding box with corners and label"""
        x, y, w, h = bbox
        
        # Draw main rectangle
        cv2.rectangle(frame, (x, y), (x + w, y + h), color, thickness)
        
        # Draw corner markers
        corner_length = 20
        corner_thickness = thickness + 1
        
        # Top-left corner
        cv2.line(frame, (x, y), (x + corner_length, y), color, corner_thickness)
        cv2.line(frame, (x, y), (x, y + corner_length), color, corner_thickness)
        
        # Top-right corner
        cv2.line(frame, (x + w, y), (x + w - corner_length, y), color, corner_thickness)
        cv2.line(frame, (x + w, y), (x + w, y + corner_length), color, corner_thickness)
        
        # Bottom-left corner
        cv2.line(frame, (x, y + h), (x + corner_length, y + h), color, corner_thickness)
        cv2.line(frame, (x, y + h), (x, y + h - corner_length), color, corner_thickness)
        
        # Bottom-right corner
        cv2.line(frame, (x + w, y + h), (x + w - corner_length, y + h), color, corner_thickness)
        cv2.line(frame, (x + w, y + h), (x + w, y + h - corner_length), color, corner_thickness)
        
        # Draw label with background
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.7
        font_thickness = 2
        
        (text_width, text_height), baseline = cv2.getTextSize(label, font, font_scale, font_thickness)
        
        # Label background
        cv2.rectangle(frame, (x, y - text_height - 10), 
                     (x + text_width, y), color, -1)
        
        # Label text
        cv2.putText(frame, label, (x, y - 5), font, font_scale, (255, 255, 255), font_thickness)
    
    def detect_all_objects(self, frame):

        """Comprehensive object detection combining multiple methods"""
        self.frame_count += 1
        
        # Preprocess frame
        processed_frame = self.preprocess_frame(frame)
        
        # Detect motion objects
        motion_objects, fg_mask = self.detect_motion_objects(frame)
        
        # Detect static objects
        static_objects = self.detect_static_objects(processed_frame)
        
        # Combine all detections
        all_objects = motion_objects + static_objects
        
        # Remove duplicates using Non-Maximum Suppression
        all_objects = self.remove_duplicate_detections(all_objects)
        
        # FIXED: Update statistics properly for the web interface
        # Calculate and store activity level
        total_contour_area = sum([cv2.contourArea(obj['contour']) for obj in all_objects if 'contour' in obj])
        frame_area = frame.shape[0] * frame.shape[1]
        current_activity = total_contour_area / frame_area if frame_area > 0 else 0.0
        
        # Ensure activity_levels exists and add current activity
        if not hasattr(self, 'activity_levels'):
            self.activity_levels = deque(maxlen=30)
        self.activity_levels.append(float(current_activity))
        
        # Store detection count for rate calculation
        if not hasattr(self, 'detection_history'):
            self.detection_history = deque(maxlen=50)
        self.detection_history.append(len(all_objects))
        
        # Store current detections
        self.current_detections = all_objects
        
        # Update trackers dictionary for statistics (simple tracking by ID)
        if not hasattr(self, 'trackers'):
            self.trackers = {}
        
        self.trackers.clear()
        for i, obj in enumerate(all_objects):
            self.trackers[f"obj_{i}_{self.frame_count}"] = {
                'bbox': obj['bbox'],
                'type': obj.get('type', 'unknown'),
                'last_seen': self.frame_count,
                'is_intruder': self.is_in_private_area(obj['bbox'])
            }
        
        # Update previous frame
        self.previous_frame = processed_frame.copy()
        
        # Draw visualizations
        self.draw_all_visualizations(frame, all_objects, fg_mask)
        
        # Count intruders
        intruder_count = sum([1 for obj in all_objects if self.is_in_private_area(obj['bbox'])])
        
        # Log detection information for debugging
        if self.frame_count % 30 == 0:  # Log every 30 frames
            print(f"Frame {self.frame_count}: {len(all_objects)} objects detected, {intruder_count} intruders, activity: {current_activity:.4f}")
        
        return frame, intruder_count > 0, all_objects

    
    def remove_duplicate_detections(self, objects):
        """Remove overlapping detections using IoU"""
        if not objects:
            return []
        
        def calculate_iou(box1, box2):
            x1, y1, w1, h1 = box1
            x2, y2, w2, h2 = box2
            
            xi1 = max(x1, x2)
            yi1 = max(y1, y2)
            xi2 = min(x1 + w1, x2 + w2)
            yi2 = min(y1 + h1, y2 + h2)
            
            if xi2 <= xi1 or yi2 <= yi1:
                return 0
            
            intersection = (xi2 - xi1) * (yi2 - yi1)
            union = w1 * h1 + w2 * h2 - intersection
            
            return intersection / union if union > 0 else 0
        
        # Sort by area (larger objects first)
        objects.sort(key=lambda x: cv2.contourArea(x['contour']), reverse=True)
        
        keep = []
        for obj in objects:
            overlap = False
            for kept_obj in keep:
                if calculate_iou(obj['bbox'], kept_obj['bbox']) > 0.5:
                    overlap = True
                    break
            if not overlap:
                keep.append(obj)
        
        return keep
    
    def draw_all_visualizations(self, frame, objects, fg_mask):
        """Draw all visual elements on the frame"""
        # Draw private area with semi-transparent overlay
        overlay = frame.copy()
        cv2.rectangle(overlay, self.private_area[0], self.private_area[1], 
                     self.colors['private_area'], -1)
        cv2.addWeighted(frame, 0.9, overlay, 0.1, 0, frame)
        
        # Draw private area border
        cv2.rectangle(frame, self.private_area[0], self.private_area[1], 
                     self.colors['private_area'], 3)
        
        # Private area label
        cv2.putText(frame, "PRIVATE AREA", 
                   (self.private_area[0][0], self.private_area[0][1] - 15),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, self.colors['private_area'], 2)
        
        # Draw all detected objects
        intruder_count = 0
        for obj in objects:
            bbox = obj['bbox']
            is_intruder = self.is_in_private_area(bbox)
            
            # Classify object
            obj_name, confidence = self.classify_object(bbox, obj['contour'])
            
            if is_intruder:
                intruder_count += 1
                if obj['type'] == 'motion':
                    color = self.colors['intruder']
                    label = f"MOVING INTRUDER: {obj_name}"
                else:
                    color = self.colors['static_intruder']
                    label = f"STATIC INTRUDER: {obj_name}"
                thickness = 4
            else:
                color = self.colors['normal']
                label = f"Normal: {obj_name}"
                thickness = 2
            
            # Draw enhanced bounding box
            self.draw_enhanced_bounding_box(frame, bbox, color, label, thickness)
            
            # Add confidence score
            x, y, w, h = bbox
            cv2.putText(frame, f"Conf: {confidence:.2f}", 
                       (x, y + h + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
        
        # Draw statistics
        self.draw_statistics(frame, len(objects), intruder_count)
        
        # Draw security alert if intruders detected
        if intruder_count > 0:
            self.draw_security_alert(frame, intruder_count)
    
    def draw_statistics(self, frame, total_objects, intruder_count):
        """Draw comprehensive statistics"""
        # Statistics background
        cv2.rectangle(frame, (10, 10), (400, 120), (0, 0, 0), -1)
        cv2.rectangle(frame, (10, 10), (400, 120), (255, 255, 255), 2)
        
        # Statistics text
        stats_text = [
            f"Frame: {self.frame_count}",
            f"Objects Detected: {total_objects}",
            f"Intruders: {intruder_count}",
            f"Normal Objects: {total_objects - intruder_count}"
        ]
        
        for i, text in enumerate(stats_text):
            color = (255, 255, 255)
            if "Intruders:" in text and intruder_count > 0:
                color = (0, 0, 255)
            
            cv2.putText(frame, text, (15, 30 + i * 20), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    
    def draw_security_alert(self, frame, intruder_count):
        """Draw flashing security alert"""
        # Create flashing effect
        if self.frame_count % 20 < 10:  # Flash every 10 frames
            overlay = frame.copy()
            cv2.rectangle(overlay, (0, 0), (frame.shape[1], 80), (0, 0, 255), -1)
            cv2.addWeighted(frame, 0.7, overlay, 0.3, 0, frame)
        
        # Alert text
        alert_text = f"🚨 SECURITY ALERT! {intruder_count} INTRUDER(S) DETECTED 🚨"
        cv2.putText(frame, alert_text, (50, 40), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 3)
        
        # Timestamp
        timestamp = datetime.now().strftime("%H:%M:%S")
        cv2.putText(frame, f"Time: {timestamp}", (50, 65), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

# Initialize detector
detector = HybridIntruderDetector()

def generate_frames():
    global camera
    camera = cv2.VideoCapture(0)
    
    # Camera settings
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    camera.set(cv2.CAP_PROP_FPS, 30)
    
    # Allow camera to stabilize
    for i in range(10):
        success, frame = camera.read()
        if success:
            break
    
    while True:
        success, frame = camera.read()
        if not success:
            print("Failed to read frame from camera")
            break
        
        # Always process frame for visualization
        if detection_enabled:
            try:
                frame, intruder_alert, detections = detector.detect_all_objects(frame)
            except Exception as e:
                print(f"Detection error: {e}")
                # Show error on frame
                cv2.putText(frame, f"Detection Error: {str(e)[:50]}", 
                           (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        else:
            # Show detection disabled message
            cv2.putText(frame, "DETECTION DISABLED", (50, 50), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
            
            # Still draw private area when disabled
            cv2.rectangle(frame, detector.private_area[0], detector.private_area[1], 
                         detector.colors['private_area'], 2)
        
        # Encode and yield frame
        try:
            ret, buffer = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 90])
            if ret:
                frame_bytes = buffer.tobytes()
                yield (b'--frame\r\n'
                       b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
            else:
                print("Failed to encode frame")
        except Exception as e:
            print(f"Encoding error: {e}")
            continue

# Flask routes
@app.route('/')
def index():
    return render_template('index.html')

@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(),
                   mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/toggle_detection')
def toggle_detection():
    global detection_enabled
    detection_enabled = not detection_enabled
    return jsonify({'status': 'enabled' if detection_enabled else 'disabled'})

@app.route('/reset_system')
def reset_system():
    global detector
    detector = HybridIntruderDetector()
    return jsonify({'status': 'system_reset'})

@app.route('/adjust_sensitivity/<int:sensitivity>')
def adjust_sensitivity(sensitivity):
    detector.min_contour_area = sensitivity
    return jsonify({'status': f'sensitivity_set_to_{sensitivity}'})

@app.route('/set_private_area/<int:x1>/<int:y1>/<int:x2>/<int:y2>')
def set_private_area(x1, y1, x2, y2):
    detector.private_area = [(x1, y1), (x2, y2)]
    return jsonify({'status': 'private_area_updated'})

@app.route('/get_statistics')
def get_statistics():
    try:
        # Get activity level safely
        current_activity = 0
        if hasattr(detector, 'activity_levels') and detector.activity_levels:
            current_activity = float(detector.activity_levels[-1]) if detector.activity_levels[-1] is not None else 0
        
        # Get detection history safely
        detection_history = []
        if hasattr(detector, 'detection_history') and detector.detection_history:
            detection_history = [int(x) for x in detector.detection_history if x is not None]
        
        # Calculate detection rate
        detection_rate = 0
        if detection_history:
            recent_detections = detection_history[-10:] if len(detection_history) >= 10 else detection_history
            if recent_detections:
                detection_rate = sum(recent_detections) / len(recent_detections)
        
        # Get active trackers count
        active_trackers = 0
        if hasattr(detector, 'trackers') and detector.trackers:
            active_trackers = len(detector.trackers)
        elif hasattr(detector, 'static_objects') and detector.static_objects:
            active_trackers = len(detector.static_objects)
        
        stats = {
            'frame_count': int(detector.frame_count) if hasattr(detector, 'frame_count') else 0,
            'active_trackers': active_trackers,
            'current_activity': float(current_activity) if current_activity is not None else 0,
            'detection_history': detection_history,
            'total_detections': len(detection_history),
            'system_status': 'active' if detection_enabled else 'disabled',
            'detection_rate': float(detection_rate) if detection_rate is not None else 0
        }
        
        print(f"Statistics sent: {stats}")  # Debug log
        return jsonify(stats)
        
    except Exception as e:
        print(f"Statistics error: {e}")
        return jsonify({
            'frame_count': 0,
            'active_trackers': 0,
            'current_activity': 0,
            'detection_history': [],
            'total_detections': 0,
            'system_status': 'error',
            'detection_rate': 0
        }), 200


if __name__ == '__main__':
    app.run(debug=True, threaded=True, host='0.0.0.0', port=5000)
