# Advanced Object Detection & Tracking System

A comprehensive Flask-based web application that implements state-of-the-art computer vision techniques for real-time intruder detection and object tracking using hybrid background subtraction, advanced morphological operations, and enhanced visualization.

## 🚀 Features

### **Core Detection Capabilities**
- **Real-time object detection** with live video streaming optimized for laptop screens
- **Hybrid detection system** combining motion and static object detection
- **Persistent intruder tracking** - highlights objects even when stationary in private areas
- **Enhanced bounding boxes** with corner markers and color-coded threat levels
- **Object classification** with confidence scores (Person, Vehicle, Object)

### **Advanced Computer Vision Techniques**
- **Ensemble Background Subtraction**: MOG2 + KNN algorithms with weighted fusion
- **Static Object Detection**: Frame differencing and Canny edge detection for stationary objects
- **Morphological Enhancement**: Adaptive noise reduction and shape refinement
- **Illumination Normalization**: CLAHE preprocessing for varying lighting conditions
- **Non-Maximum Suppression**: IoU-based duplicate detection elimination
- **Hybrid Processing**: Combines motion detection with static object analysis

### **Professional Web Interface**
- **Laptop-optimized layout** with responsive design for 11", 13", 15", and 17" screens
- **Real-time statistics dashboard** with live performance metrics
- **Interactive controls** for sensitivity adjustment and private area configuration
- **Enhanced visualization** with color-coded bounding boxes and security alerts
- **Debug information panel** for troubleshooting and monitoring
- **Mobile-responsive design** for cross-device compatibility

### **Security Features**
- **Persistent intruder detection** - objects remain highlighted when stationary
- **Flashing security alerts** with timestamps
- **Color-coded threat levels**: Red (moving intruders), Magenta (static intruders), Green (normal objects)
- **Private area highlighting** with semi-transparent overlay
- **Real-time activity monitoring** with percentage-based activity levels

## 📋 Requirements

### **Python Dependencies**
```
flask==2.3.2
opencv-python==4.8.0.74
numpy==1.24.3
```

### **System Requirements**
- Python 3.7+
- Webcam or USB camera
- Modern web browser (Chrome, Firefox, Safari, Edge)
- Minimum 4GB RAM recommended
- Multi-core CPU for optimal performance
- **Laptop screen compatibility**: Optimized for common Indian laptop sizes (13-17 inches)

## 🛠️ Installation

### **1. Clone the Repository**
```bash
git clone 
cd advanced-object-detection
```

### **2. Create Virtual Environment**
```bash
python -m venv venv

# Windows
venv\Scripts\activate

# Linux/Mac
source venv/bin/activate
```

### **3. Install Dependencies**
```bash
pip install -r requirements.txt
```

### **4. Create Project Structure**
```
advanced-object-detection/
├── app.py
├── requirements.txt
├── templates/
│   └── index.html
└── static/
    └── style.css
```

### **5. Run the Application**
```bash
python app.py
```

### **6. Access the Web Interface**
Open your browser and navigate to: `http://localhost:5000`

## 🎯 Usage

### **Basic Operation**
1. **Start Detection**: The system automatically begins processing video feed from your default camera
2. **Monitor Activity**: View real-time statistics including frame count, active trackers, and activity levels
3. **Configure Private Area**: Adjust coordinates via the web interface to define restricted zones
4. **Adjust Sensitivity**: Use the slider to fine-tune detection sensitivity (300-2500 range)

### **Enhanced Features**

#### **Intruder Detection Types**
- **Moving Intruders**: Red bounding boxes with "MOVING INTRUDER" labels
- **Static Intruders**: Magenta bounding boxes with "STATIC INTRUDER" labels
- **Normal Objects**: Green bounding boxes outside private areas

#### **Private Area Configuration**
```python
# Default private area coordinates (modifiable via web interface)
self.private_area = [(200, 150), (450, 350)]  # Top-left, Bottom-right
```

#### **Detection Parameters**
```python
# Adjustable sensitivity settings
self.min_contour_area = 800        # Minimum object area for detection
self.static_threshold = 30         # Frames to consider object as static
self.min_aspect_ratio = 0.2        # Object width/height ratio limits
self.max_aspect_ratio = 5.0
```

#### **Camera Optimization**
```python
# Optimized camera settings for laptops
camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
camera.set(cv2.CAP_PROP_FPS, 30)
camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)
```

## 🎨 Visual Indicators

### **Enhanced Color Coding System**
- **🟢 Green Boxes**: Normal objects outside private area
- **🔴 Red Boxes**: Moving intruders in private area
- **🟣 Magenta Boxes**: Static intruders in private area (key feature!)
- **🟡 Yellow Rectangle**: Private area boundary with semi-transparent overlay

### **Advanced Bounding Box Features**
- **Corner markers** with enhanced visibility
- **Object classification** with confidence scores
- **Detection type labels** (Moving/Static Intruder)
- **Enhanced typography** with background labels for readability

## 📊 Performance Monitoring

### **Real-Time Statistics Dashboard**
- **Frames Processed**: Total processed frame count
- **Active Trackers**: Number of currently tracked objects
- **Activity Level**: Scene motion percentage with decimal precision
- **Detection Rate**: Objects detected per second
- **System Status**: Current detection state
- **Total Detections**: Cumulative detection count

### **Debug Information Panel**
- **Last API Call**: Timestamp of last statistics update
- **API Status**: Connection health indicator
- **Update Timestamps**: Real-time update tracking
- **Manual refresh capability** for troubleshooting

### **System Optimization**
- **Laptop-specific responsive design** for various screen sizes
- **Adaptive processing** based on activity levels
- **Memory-efficient tracking** with automatic cleanup
- **Multi-threaded processing** for improved performance

## 🔧 API Endpoints

### **Control Endpoints**
- `GET /toggle_detection` - Toggle detection on/off
- `GET /reset_system` - Reset all trackers and background models
- `GET /adjust_sensitivity/` - Adjust detection sensitivity (300-2500)
- `GET /set_private_area////` - Update private area coordinates
- `GET /get_statistics` - Retrieve comprehensive system statistics
- `GET /debug_stats` - Debug endpoint for troubleshooting

### **Streaming Endpoints**
- `GET /video_feed` - Main video stream with detection overlays and enhanced visualizations
- `GET /` - Responsive web interface homepage

## 🚨 Security Features

### **Enhanced Intruder Detection**
- **Persistent tracking** - intruders remain highlighted when stationary
- **Dual detection modes** - motion and static object detection
- **Real-time alerts** with flashing red overlays
- **Timestamp logging** for security events
- **Visual threat differentiation** with color-coded boxes

### **Advanced Object Analysis**
- **Shape-based classification** using aspect ratios and contour analysis
- **Confidence scoring** for detection reliability
- **False positive reduction** through morphological processing
- **Multi-scale detection** for objects of various sizes

## 🔍 Technical Architecture

### **Hybrid Detection Pipeline**
```python
1. Frame Preprocessing (CLAHE normalization + Gaussian blur)
2. Motion Detection (Background Subtraction with MOG2 + KNN)
3. Static Detection (Frame differencing + Canny edge detection)
4. Object Combination (Merge motion and static detections)
5. Duplicate Removal (Non-Maximum Suppression with IoU)
6. Classification (Shape-based object type identification)
7. Visualization (Enhanced bounding boxes with threat levels)
8. Statistics Update (Real-time performance metrics)
```

### **Enhanced Object Tracking Workflow**
```python
1. Multi-Method Detection (Motion + Static + Edge detection)
2. Contour Analysis (Area, aspect ratio, circularity filtering)
3. Bounding Box Generation (Precise box fitting with validation)
4. Object Classification (Person, Vehicle, Object identification)
5. Threat Assessment (Private area intersection analysis)
6. Visualization Rendering (Color-coded boxes with labels)
```

## 🎛️ Customization Options

### **Detection Sensitivity**
Adjust the minimum contour area for object detection:
```python
detector.min_contour_area = 800  # Lower = more sensitive (300-2500 range)
```

### **Private Area Configuration**
Define custom restricted zones via web interface:
```python
detector.private_area = [(x1, y1), (x2, y2)]  # Coordinates from web form
```

### **Hybrid Detection Parameters**
Fine-tune detection behavior:
```python
detector.static_threshold = 30          # Frames for static object detection
detector.processing_scales = [0.5, 1.0] # Multi-scale processing levels
detector.min_aspect_ratio = 0.2         # Object shape filtering
```

## 🐛 Troubleshooting

### **Common Issues and Solutions**

#### **No Video Display**
```bash
# Check camera permissions
# Ensure no other applications are using the camera
# Try different camera indices: cv2.VideoCapture(1), cv2.VideoCapture(2)
# Use "Refresh Video" button in web interface
```

#### **Statistics Not Updating (NaN% or 0 values)**
```python
# Check browser console (F12) for JavaScript errors
# Use "Refresh Stats" button for manual update
# Check debug panel below statistics for API status
# Verify Flask /get_statistics endpoint is working
```

#### **No Bounding Boxes Appearing**
```python
# Ensure detection is enabled (green "Detection: ON" status)
# Adjust sensitivity slider (try lower values like 400-600)
# Check if objects are large enough (increase object size in view)
# Use "Reset System" button to reinitialize background model
```

#### **Performance Issues on Laptops**
```python
# Reduce resolution for better performance
camera.set(cv2.CAP_PROP_FRAME_WIDTH, 320)
camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 240)

# Adjust processing frequency
detector.process_every_n_frames = 2  # Process every 2nd frame
```

#### **Layout Issues on Different Laptop Sizes**
- **CSS is optimized** for 11", 13", 15", and 17" laptop screens
- **Responsive breakpoints** handle different resolutions automatically
- **Elements remain within margins** on all standard laptop displays
- Use **browser zoom** (Ctrl + / Ctrl -) for fine-tuning if needed

## 📈 Performance Benchmarks

### **Typical Performance Metrics**
- **Processing Speed**: 15-30 FPS on modern laptops
- **Detection Latency**: < 50ms per frame
- **Memory Usage**: ~200-500 MB depending on resolution
- **CPU Usage**: 40-70% on quad-core systems
- **Laptop Compatibility**: Optimized for Intel/AMD processors common in Indian market

### **Optimization Recommendations**
- Use **640x480 resolution** for balanced performance/accuracy on laptops
- Enable **adaptive processing** for variable scene activity
- **Dual detection** provides better accuracy than single-method approaches
- **Laptop-specific CSS** ensures proper display on various screen sizes

## 🌟 Key Improvements in This Version

### **Enhanced Detection Capabilities**
- ✅ **Hybrid detection system** - detects both moving and stationary intruders
- ✅ **Persistent highlighting** - objects remain visible when they stop moving
- ✅ **Advanced object classification** with confidence scoring
- ✅ **Enhanced bounding boxes** with corner markers and labels

### **Laptop-Optimized Interface**
- ✅ **Responsive design** for Indian laptop market (11-17 inch screens)
- ✅ **Proper element alignment** with no overflow issues
- ✅ **Statistics dashboard** with real-time updates and debug information
- ✅ **Manual refresh controls** for troubleshooting

### **Robust Error Handling**
- ✅ **Graceful failure recovery** with error messages and retry mechanisms
- ✅ **Debug information panel** for troubleshooting
- ✅ **Statistics validation** prevents NaN and undefined values
- ✅ **Video stream stability** with automatic refresh capabilities

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/new-feature`)
3. Commit your changes (`git commit -am 'Add new feature'`)
4. Push to the branch (`git push origin feature/new-feature`)
5. Create a Pull Request

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🙏 Acknowledgments

- **OpenCV** for computer vision algorithms and hybrid detection methods
- **Flask** for web framework and real-time streaming
- **NumPy** for numerical computations and array processing
- **Background Subtraction** research community for MOG2 and KNN algorithms
- **Edge Detection** techniques for static object identification

## 📞 Support

For issues, questions, or contributions, please:
- Open an issue on GitHub with detailed error information
- Check the troubleshooting section and debug panel
- Review browser console (F12) for JavaScript errors
- Use the manual refresh buttons for immediate troubleshooting
- Contact the development team with system specifications

## 🎯 Bengaluru-Specific Optimizations

This system has been specifically optimized for the Bengaluru tech ecosystem:
- **Laptop-first design** for remote work setups
- **Responsive layouts** for common laptop screen sizes (13-15 inch prevalence)
- **Bandwidth-optimized streaming** for variable internet connections
- **Multi-browser compatibility** for diverse development environments

***

**Built with ❤️ in Bengaluru using advanced computer vision techniques for robust real-time object detection and tracking with persistent intruder highlighting capabilities.**