import sys
import os
import glob
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import cv2
from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, 
    QLabel, QPushButton, QRadioButton, QButtonGroup, QFileDialog,
    QProgressBar, QScrollArea, QLineEdit, QSlider, QGridLayout, QSizePolicy
)
from PySide6.QtCore import Qt, QThread, Signal, QObject, QSize, QTimer
from PySide6.QtGui import QPixmap, QImage, QResizeEvent, QCursor

sys.path.insert(0, os.path.abspath("src"))

from saliency import get_bounding_boxes, stack_without_salient, splat_bounding_box
from stacking import align_images, stack_high_iso_images

class WorkerSignals(QObject):
    progress = Signal(int)
    finished = Signal(object)
    aligned_images = Signal(list)
    stacked_no_salient = Signal(object)
    stacked_with_salient = Signal(object)
    salient_detected = Signal(list)
    error = Signal(str)

class ImageLoaderWorker(QThread):
    def __init__(self, directory):
        super().__init__()
        self.directory = directory
        self.signals = WorkerSignals()
        
    def run(self):
        try:
            # Get list of image paths
            image_paths = sorted(glob.glob(os.path.join(self.directory, "*.JPG")))
            if not image_paths:
                image_paths = sorted(glob.glob(os.path.join(self.directory, "*.jpg")))
            
            if not image_paths:
                self.signals.error.emit("No JPEG images found in the selected directory")
                return
                
            # Load images in parallel
            images = []
            total_images = len(image_paths)
            
            with ThreadPoolExecutor() as executor:
                for idx, (path, future) in enumerate(zip(image_paths, executor.map(cv2.imread, image_paths))):
                    images.append(future)
                    self.signals.progress.emit(int((idx + 1) / total_images * 20))  # First 20% for loading
            
            # Save original images for timeline
            self.raw_images = images.copy()
            self.signals.progress.emit(20)  # Loading complete
            
            # First, align the images
            self.signals.progress.emit(30)
            aligned_images, coverage_masks = align_images(images)
            self.signals.aligned_images.emit(aligned_images)
            self.signals.progress.emit(50)
            
            # Then, stack without salient objects
            self.signals.progress.emit(60)
            stacked_image, salients_data = stack_without_salient(self.directory)
            self.signals.stacked_no_salient.emit(stacked_image)
            self.signals.salient_detected.emit(salients_data)
            self.signals.progress.emit(80)
            
            # Finally, stack with salient objects (regular stacking)
            self.signals.progress.emit(90)
            stacked_with_salient = stack_high_iso_images(aligned_images, coverage_masks, spatial_denoise=True)
            self.signals.stacked_with_salient.emit(stacked_with_salient)
            
            # # Process salient objects data for the UI
            # middle_idx = len(salients_data) // 2
            
            # if middle_idx < len(salients_data):
            #     # Get the middle frame's data
            #     img_idx, ref_masks = salients_data[middle_idx]
                
            #     # Prepare salient objects data for the UI
            #     salient_objects = []
                
            #     # Each mask represents a different salient object
            #     for mask in ref_masks:
            #         # Find region of mask
            #         rows, cols = np.where(mask > 0)
            #         if len(rows) > 0 and len(cols) > 0:
            #             y1, y2 = np.min(rows), np.max(rows)
            #             x1, x2 = np.min(cols), np.max(cols)
                        
            #             # Extract salient object from the reference image
            #             salient_objects.append((img_idx, mask, (x1, y1, x2, y2)))
                
            #     # Emit signals with results
            #     self.signals.salient_detected.emit(salient_objects)
            
            # Complete progress
            self.signals.progress.emit(100)
            
            # Default view should be the "blur" option (stacked_with_salient)
            self.signals.finished.emit(stacked_with_salient)
            
        except Exception as e:
            import traceback
            traceback.print_exc()
            self.signals.error.emit(f"Error processing images: {str(e)}")

class TemporalSlider(QWidget):
    valueChanged = Signal(int)
    
    def __init__(self, parent=None):
        super().__init__(parent)
        self.layout = QVBoxLayout(self)
        self.layout.setContentsMargins(0, 0, 0, 0)
        
        # Create slider
        self.slider = QSlider(Qt.Horizontal)
        self.slider.setMinimum(0)
        self.slider.setMaximum(100)
        self.slider.setValue(50)
        self.slider.setTickPosition(QSlider.TicksBelow)
        self.slider.setTickInterval(10)
        
        # Connect slider signal
        self.slider.valueChanged.connect(self.on_slider_changed)
        
        # Add slider to layout
        self.layout.addWidget(self.slider)
        
        # Optional: Add label to show value
        self.value_label = QLabel("Frame: 50%")
        self.value_label.setAlignment(Qt.AlignCenter)
        self.layout.addWidget(self.value_label)
        
    def on_slider_changed(self, value):
        self.value_label.setText(f"Frame: {value}%")
        self.valueChanged.emit(value)
        
    def setValue(self, value):
        self.slider.setValue(value)
        
    def value(self):
        return self.slider.value()

class ThumbnailWidget(QLabel):
    def __init__(self, parent=None):
        super().__init__(parent)
        # Reduce thumbnail size
        self.setFixedSize(80, 60)
        self.setAlignment(Qt.AlignCenter)
        self.setStyleSheet("border: 1px solid #888; background-color: #ddd;")
    
    def setImage(self, image):
        if image is None:
            return
            
        # Convert OpenCV image to QPixmap
        h, w = image.shape[:2]
        bytes_per_line = 3 * w
        q_img = QImage(image.data, w, h, bytes_per_line, QImage.Format_RGB888).rgbSwapped()
        
        # Scale to fit the label while maintaining aspect ratio
        pixmap = QPixmap.fromImage(q_img)
        pixmap = pixmap.scaled(self.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation)
        self.setPixmap(pixmap)

class TimelineWidget(QWidget):
    frameSelected = Signal(int)
    
    def __init__(self, parent=None):
        super().__init__(parent)
        self.layout = QVBoxLayout(self)
        self.layout.setContentsMargins(0, 0, 0, 0)
        
        # Create thumbnails container
        self.thumbnails_container = QWidget()
        self.thumbnails_layout = QHBoxLayout(self.thumbnails_container)
        self.thumbnails_layout.setContentsMargins(0, 0, 0, 0)
        self.thumbnails_layout.setSpacing(2)
        
        # Create scroll area for thumbnails
        self.scroll_area = QScrollArea()
        self.scroll_area.setWidgetResizable(True)
        self.scroll_area.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOn)
        self.scroll_area.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.scroll_area.setWidget(self.thumbnails_container)
        # Make timeline more compact
        self.scroll_area.setMaximumHeight(80)
        
        # Add scroll area to layout
        self.layout.addWidget(self.scroll_area)
        
        # REMOVED: Temporal slider under the timeline
        
        self.images = []
        
    def setImages(self, images):
        # Clear existing thumbnails
        for i in reversed(range(self.thumbnails_layout.count())): 
            widget = self.thumbnails_layout.itemAt(i).widget()
            if widget:
                widget.deleteLater()
        
        self.images = images
        
        # Create thumbnails for each image
        for idx, img in enumerate(images):
            thumb = ThumbnailWidget()
            thumb.setImage(img)
            thumb.mousePressEvent = lambda event, i=idx: self.on_thumbnail_clicked(i)
            self.thumbnails_layout.addWidget(thumb)
            
    def on_thumbnail_clicked(self, index):
        self.frameSelected.emit(index)

class SalientObjectWidget(QWidget):
    optionChanged = Signal(str, int)  # action, object_id
    
    def __init__(self, ref_data, object_id, aligned_images, salients_data, parent=None):
        super().__init__(parent)
        self.ref_data = ref_data
        salient_idx, self.mask, self.bbox = ref_data
        self.salient_img = aligned_images[salient_idx]
        self.object_id = object_id
        self.salients_data = salients_data  # Store the full temporal data (img_indices, masks)
        
        # Create layout
        self.layout = QGridLayout(self)
        self.layout.setContentsMargins(10, 10, 10, 10)
        
        # Thumbnail of the salient object
        self.thumbnail = ThumbnailWidget()
        x1, y1, x2, y2 = self.bbox
        
        # Create a crop of just the bounding box area to display
        h, w = self.salient_img.shape[:2]
        y1 = max(0, y1)
        y2 = min(h, y2)
        x1 = max(0, x1)
        x2 = min(w, x2)
        
        # Ensure we have a valid crop area
        if x2 > x1 and y2 > y1:
            # Apply the mask to the crop to highlight the object
            crop = self.salient_img[y1:y2, x1:x2].copy()
            mask_crop = self.mask[y1:y2, x1:x2]
            
            # Highlight border of salient object for visibility
            border = cv2.dilate(mask_crop, np.ones((3,3), np.uint8)) - mask_crop
            if border.any():
                crop[border > 0] = [0, 255, 0]  # Green border
                
            self.thumbnail.setImage(crop)
        else:
            # Fallback if crop area is invalid
            self.thumbnail.setImage(self.salient_img)
        
        # Radio buttons for actions
        self.radio_group = QButtonGroup(self)
        
        self.radio_remove = QRadioButton("Remove")
        self.radio_blur = QRadioButton("Blur")
        self.radio_freeze = QRadioButton("Freeze")
        
        # Set blur as default
        self.radio_blur.setChecked(True)
        
        self.radio_group.addButton(self.radio_remove)
        self.radio_group.addButton(self.radio_blur)
        self.radio_group.addButton(self.radio_freeze)
        
        # Connect radio buttons
        self.radio_remove.toggled.connect(self.on_option_changed)
        self.radio_blur.toggled.connect(self.on_option_changed)
        self.radio_freeze.toggled.connect(self.on_option_changed)
        
        # Add widgets to layout
        self.layout.addWidget(self.thumbnail, 0, 0, 3, 1)
        self.layout.addWidget(self.radio_remove, 0, 1)
        self.layout.addWidget(self.radio_blur, 1, 1)
        self.layout.addWidget(self.radio_freeze, 2, 1)
        
        # Add temporal slider for this salient object - initially hidden
        self.temporal_control_label = QLabel("Adjust Frozen Object Pose:")
        self.temporal_slider = TemporalSlider()
        self.temporal_slider.valueChanged.connect(self.on_temporal_changed)
        self.layout.addWidget(self.temporal_control_label, 0, 2)
        self.layout.addWidget(self.temporal_slider, 1, 2, 2, 1)
        
        # Initially hide the temporal control elements if not in "freeze" mode
        self.temporal_control_label.setVisible(False)
        self.temporal_slider.setVisible(False)
        
        # Set widget styling
        self.setStyleSheet("""
            QWidget {
                border: 1px solid #aaa; 
                border-radius: 5px;
                padding: 10px; 
                margin: 5px;
                background-color: #f5f5f5;
            }
            QRadioButton {
                border: none;
                background-color: transparent;
                padding: 5px;
            }
            QRadioButton:hover {
                background-color: #e0e0e0;
            }
            QLabel {
                border: none;
                background-color: transparent;
            }
        """)
    
    def on_option_changed(self):
        # Update the visibility of temporal controls based on the selected option
        if self.radio_freeze.isChecked():
            self.temporal_control_label.setVisible(True)
            self.temporal_slider.setVisible(True)
        else:
            self.temporal_control_label.setVisible(False)
            self.temporal_slider.setVisible(False)
            
        # Emit the signal for the option change
        if self.radio_remove.isChecked():
            self.optionChanged.emit("remove", self.object_id)
        elif self.radio_blur.isChecked():
            self.optionChanged.emit("blur", self.object_id)
        elif self.radio_freeze.isChecked():
            self.optionChanged.emit("freeze", self.object_id)
    
    def on_temporal_changed(self, value):
        # Recalculate temporal position and emit current action
        self.on_option_changed()
    
    def getAction(self):
        if self.radio_remove.isChecked():
            return "remove"
        elif self.radio_blur.isChecked():
            return "blur"
        elif self.radio_freeze.isChecked():
            return "freeze"
        return "blur"  # Default
    
    def getTemporalPosition(self):
        return self.temporal_slider.value()

class ImagePreviewWidget(QLabel):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAlignment(Qt.AlignCenter)
        self.setMinimumSize(640, 480)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setStyleSheet("background-color: #333;")
        self.setText("Image Preview")
        self.current_image = None
    
    def setImage(self, image):
        if image is None:
            return
        
        self.current_image = image
        self.updatePixmap()
    
    def updatePixmap(self):
        if self.current_image is None:
            return
            
        # Convert OpenCV image to QPixmap
        h, w = self.current_image.shape[:2]
        bytes_per_line = 3 * w
        q_img = QImage(self.current_image.data, w, h, bytes_per_line, QImage.Format_RGB888).rgbSwapped()
        
        # Scale to fit the label while maintaining aspect ratio
        pixmap = QPixmap.fromImage(q_img)
        pixmap = pixmap.scaled(self.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation)
        self.setPixmap(pixmap)
        
    def resizeEvent(self, event: QResizeEvent):
        self.updatePixmap()
        super().resizeEvent(event)

class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Burst Image Denoiser")
        self.setMinimumSize(1480, 800)
        
        # Image data
        self.aligned_images = []
        self.stacked_no_salient = None
        self.stacked_with_salient = None
        self.salient_objects = []
        self.salient_widgets = []
        self.current_frame_index = 0
        
        # Setup UI
        self.setup_ui()
        
        # Setup timer for responsive UI updates
        self.update_timer = QTimer()
        self.update_timer.setSingleShot(True)
        self.update_timer.timeout.connect(self.update_preview)
        
    def setup_ui(self):
        # Main widget and layout
        self.central_widget = QWidget()
        self.main_layout = QVBoxLayout(self.central_widget)
        self.main_layout.setSpacing(5)
        self.main_layout.setContentsMargins(5, 5, 5, 5)
        
        # Create a widget for the top part (preview and salient controls)
        self.top_widget = QWidget()
        self.top_layout = QHBoxLayout(self.top_widget)
        self.top_layout.setContentsMargins(0, 0, 0, 0)
        
        # Image preview - now on the left side
        self.preview = ImagePreviewWidget()
        self.top_layout.addWidget(self.preview, 3)  # 3:2 ratio with salient controls
        
        # Salient object controls area - now on the right side, much larger
        self.salient_controls_scroll = QScrollArea()
        self.salient_controls_scroll.setWidgetResizable(True)
        self.salient_controls_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.salient_controls_scroll.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        
        self.salient_controls_widget = QWidget()
        self.salient_controls_layout = QVBoxLayout(self.salient_controls_widget)
        
        self.salient_controls_label = QLabel("Salient Object Control:")
        self.salient_controls_label.setStyleSheet("font-weight: bold; font-size: 14px;")
        self.salient_controls_layout.addWidget(self.salient_controls_label)
        
        self.salient_controls_scroll.setWidget(self.salient_controls_widget)
        self.top_layout.addWidget(self.salient_controls_scroll, 2)  # Larger proportion
        
        # Add the top widget to the main layout
        self.main_layout.addWidget(self.top_widget, 5)  # Larger stretch factor for preview+controls
        
        # Timeline section
        self.timeline_label = QLabel("Burst Timeline")
        self.timeline_label.setStyleSheet("font-weight: bold; font-size: 14px; color: black;")
        self.timeline_label.setAlignment(Qt.AlignCenter)
        self.main_layout.addWidget(self.timeline_label)
        
        self.timeline = TimelineWidget()
        self.timeline.frameSelected.connect(self.on_frame_selected)
        self.main_layout.addWidget(self.timeline, 1)  # Smaller stretch factor
        
        # Directory selection - make this much smaller
        self.dir_widget = QWidget()
        self.dir_widget.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Maximum)
        self.dir_layout = QVBoxLayout(self.dir_widget)
        self.dir_layout.setContentsMargins(5, 5, 5, 5)
        self.dir_layout.setSpacing(5)
        
        # Burst directory
        self.burst_dir_layout = QHBoxLayout()
        self.burst_dir_label = QLabel("Burst directory:")
        self.burst_dir_label.setStyleSheet("font-weight: bold; font-size: 14px; color: black;")
        self.burst_dir_label.setSizePolicy(QSizePolicy.Maximum, QSizePolicy.Preferred)
        self.burst_dir_input = QLineEdit()
        self.burst_dir_button = QPushButton("Browse...")
        self.burst_dir_button.setFixedWidth(80)
        self.burst_dir_button.clicked.connect(self.select_burst_directory)
        
        self.burst_dir_layout.addWidget(self.burst_dir_label)
        self.burst_dir_layout.addWidget(self.burst_dir_input)
        self.burst_dir_layout.addWidget(self.burst_dir_button)
        
        # Output directory
        self.output_dir_layout = QHBoxLayout()
        self.output_dir_label = QLabel("Output directory:")
        self.output_dir_label.setStyleSheet("font-weight: bold; font-size: 14px; color: black;")
        self.output_dir_label.setSizePolicy(QSizePolicy.Maximum, QSizePolicy.Preferred)
        self.output_dir_input = QLineEdit()
        self.output_dir_button = QPushButton("Browse...")
        self.output_dir_button.setFixedWidth(80)
        self.output_dir_button.clicked.connect(self.select_output_directory)
        
        self.output_dir_layout.addWidget(self.output_dir_label)
        self.output_dir_layout.addWidget(self.output_dir_input)
        self.output_dir_layout.addWidget(self.output_dir_button)
        
        # Add to directory widget - with more compact layout
        self.dir_layout.addLayout(self.burst_dir_layout)
        self.dir_layout.addLayout(self.output_dir_layout)
        
        # Bottom controls
        self.bottom_widget = QWidget()
        self.bottom_layout = QHBoxLayout(self.bottom_widget)
        
        # Progress bar
        self.progress_bar = QProgressBar()
        self.progress_bar.setVisible(False)
        self.bottom_layout.addWidget(self.progress_bar, 3)
        
        # Save button
        self.save_button = QPushButton("Save Image")
        self.save_button.clicked.connect(self.save_image)
        self.save_button.setEnabled(False)
        self.save_button.setStyleSheet("""
            QPushButton {
                background-color: #4CAF50;
                color: white;
                border: none;
                padding: 8px 15px;
                border-radius: 4px;
                font-weight: bold;
            }
            QPushButton:hover {
                background-color: #45a049;
            }
            QPushButton:disabled {
                background-color: #cccccc;
                color: #666666;
            }
        """)
        self.bottom_layout.addWidget(self.save_button, 1)
        
        # Add directory widget, progress bar, and save button to main layout
        self.main_layout.addWidget(self.dir_widget, 0)  # No stretch factor - compact
        self.main_layout.addWidget(self.bottom_widget, 0)  # No stretch factor - compact
        
        # Set central widget
        self.setCentralWidget(self.central_widget)
        
        # Apply responsive styling
        self.setStyleSheet("""
            QMainWindow {
                background-color: #f0f0f0;
            }
            QLabel {
                padding: 3px;
            }
            QLineEdit {
                padding: 4px;
                border: 1px solid #aaa;
                border-radius: 3px;
            }
            QPushButton {
                padding: 5px 10px;
                background-color: #0078d7;
                color: white;
                border: none;
                border-radius: 3px;
            }
            QPushButton:hover {
                background-color: #0066b3;
            }
            QProgressBar {
                border: 1px solid #aaa;
                border-radius: 3px;
                text-align: center;
                padding: 1px;
                background-color: #f5f5f5;
            }
            QProgressBar::chunk {
                background-color: #0078d7;
                width: 1px;
            }
        """)
        
        # Add directory widget, progress bar, and save button to main layout
        self.main_layout.addWidget(self.dir_widget)
        self.main_layout.addWidget(self.progress_bar)
        self.main_layout.addWidget(self.save_button, alignment=Qt.AlignCenter)
        
        # Set central widget
        self.setCentralWidget(self.central_widget)
        
        # Apply responsive styling
        self.setStyleSheet("""
            QMainWindow {
                background-color: #f0f0f0;
            }
            QLabel {
                padding: 5px;
            }
            QLineEdit {
                padding: 8px;
                border: 1px solid #aaa;
                border-radius: 4px;
            }
            QPushButton {
                padding: 8px 15px;
                background-color: #0078d7;
                color: white;
                border: none;
                border-radius: 4px;
            }
            QPushButton:hover {
                background-color: #0066b3;
            }
            QProgressBar {
                border: 1px solid #aaa;
                border-radius: 4px;
                text-align: center;
                padding: 1px;
                background-color: #f5f5f5;
            }
            QProgressBar::chunk {
                background-color: #0078d7;
                width: 1px;
            }
        """)
        
    def select_burst_directory(self):
        directory = QFileDialog.getExistingDirectory(self, "Select Burst Image Directory")
        if directory:
            self.burst_dir_input.setText(directory)
            self.load_images(directory)
    
    def select_output_directory(self):
        directory = QFileDialog.getExistingDirectory(self, "Select Output Directory")
        if directory:
            self.output_dir_input.setText(directory)
    
    def load_images(self, directory):
        # Show progress bar
        self.progress_bar.setValue(0)
        self.progress_bar.setVisible(True)
        
        # Disable browse button during loading
        self.burst_dir_button.setEnabled(False)
        
        # Clear previous data
        self.aligned_images = []
        self.stacked_no_salient = None
        self.stacked_with_salient = None
        
        # Setup worker thread
        self.loader_thread = ImageLoaderWorker(directory)
        self.loader_thread.signals.progress.connect(self.update_progress)
        self.loader_thread.signals.finished.connect(self.process_complete)
        self.loader_thread.signals.aligned_images.connect(self.on_aligned_images)
        self.loader_thread.signals.stacked_no_salient.connect(self.on_stacked_no_salient)
        self.loader_thread.signals.stacked_with_salient.connect(self.on_stacked_with_salient)
        self.loader_thread.signals.salient_detected.connect(self.handle_salient_objects)
        self.loader_thread.signals.error.connect(self.handle_error)
        
        # Start thread
        self.loader_thread.start()
    
    def update_progress(self, value):
        self.progress_bar.setValue(value)
    
    def on_aligned_images(self, images):
        self.aligned_images = images
        self.timeline.setImages(images)
    
    def on_stacked_no_salient(self, image):
        self.stacked_no_salient = image
    
    def on_stacked_with_salient(self, image):
        self.stacked_with_salient = image
    
    def process_complete(self, default_image):
        # Set default image (blur option)
        self.preview.setImage(default_image)
        
        # Re-enable UI elements
        self.burst_dir_button.setEnabled(True)
        self.save_button.setEnabled(True)
        
        # Hide progress bar after a delay
        QTimer.singleShot(500, lambda: self.progress_bar.setVisible(False))
    
    def handle_salient_objects(self, salients_data):
        self.salients_data = salients_data  # Store the original data structure
        img_indices, masks = salients_data

        # Clear existing controls
        self.salient_widgets = []
        for i in reversed(range(self.salient_controls_layout.count())): 
            widget = self.salient_controls_layout.itemAt(i).widget()
            if widget and widget != self.salient_controls_label:
                widget.deleteLater()
        
        # Get the middle frame's data for initial display
        middle_idx = len(img_indices) // 2
        if middle_idx < len(img_indices):
            # Get the middle frame's data
            img_idx, ref_masks = (img_indices[middle_idx], masks[middle_idx])
            
            # For each mask in the reference frame, create a widget
            for i, mask in enumerate(ref_masks):
                # Find region of mask
                rows, cols = np.where(mask > 0)
                if len(rows) > 0 and len(cols) > 0:
                    y1, y2 = np.min(rows), np.max(rows)
                    x1, x2 = np.min(cols), np.max(cols)
                    
                    # Create a widget with reference to full salients_data
                    salient_widget = SalientObjectWidget(
                        (img_idx, mask, (x1, y1, x2, y2)),  # Reference frame data
                        i,                                  # Object ID
                        self.aligned_images,                # For thumbnail
                        salients_data                       # Full temporal data
                    )
                    salient_widget.optionChanged.connect(self.on_salient_option_changed)
                    self.salient_controls_layout.addWidget(salient_widget)
                    self.salient_widgets.append(salient_widget)
    
    def handle_error(self, message):
        # Display error message to user
        print(f"Error: {message}")
        # Re-enable UI elements
        self.burst_dir_button.setEnabled(True)
        self.progress_bar.setVisible(False)
    
    def on_frame_selected(self, frame_index):
        self.current_frame_index = frame_index
        # Update the preview based on current settings
        self.schedule_preview_update()
    
    def on_salient_option_changed(self, action, object_id):
        # Update the preview based on new salient object settings
        self.schedule_preview_update()
    
    def schedule_preview_update(self):
        # Use a timer to debounce rapid updates (e.g., slider movement)
        self.update_timer.start(50)  # 50ms debounce
    
    def update_preview(self):
        if not self.salient_widgets or self.aligned_images is None or not hasattr(self, 'salients_data'):
            return
                
        
        for widget in self.salient_widgets:
            action = widget.getAction()
        
        # Prepare the base image
        if self.stacked_no_salient is not None:
            result = self.stacked_no_salient.copy()
        elif self.stacked_with_salient is not None:
            result = self.stacked_with_salient.copy()
        else:
            return
        
        # Unpack salients_data
        img_indices, all_masks = self.salients_data
        
        # Now apply each salient object according to its action
        for i, widget in enumerate(self.salient_widgets):
            if i >= len(self.salient_widgets):
                continue
                
            action = widget.getAction()
            
            if action == "blur":
                # If we're using the stacked_no_salient as base, we need to add blur
                if self.stacked_no_salient is not None:
                    # take all the frames that the object was once in and splat onto the image
                    if all_masks:
                        union_mask = np.zeros_like(all_masks[0][i])
                        for mask in all_masks:
                            if i < len(mask):
                                union_mask = np.logical_or(union_mask, mask[i])
                        result = splat_bounding_box(result, self.stacked_with_salient, union_mask)
                    
            elif action == "freeze":
                # For freeze, get the frame based on the temporal slider
                temporal_pos = widget.getTemporalPosition()
                
                # Map temporal_pos (0-100) to an index in img_indices
                if img_indices:
                    frame_idx = min(len(img_indices) - 1, 
                                max(0, int(temporal_pos / 100 * (len(img_indices) - 1))))
                    
                    # Get the data for this temporal position
                    salient_idx = img_indices[frame_idx]
                    masks = all_masks[frame_idx]
                    
                    # Ensure we have a valid object index
                    if 0 <= salient_idx < len(self.aligned_images) and i < len(masks):
                        frame = self.aligned_images[salient_idx]
                        mask = masks[i]  # Get mask for this specific object
                        result = splat_bounding_box(result, frame, mask)
        
        # Update the preview
        self.preview.setImage(result)
    
    def save_image(self):
        # First, update the preview to make sure we have the latest result
        self.update_preview()
        
        # Then get the current image from the preview
        if self.preview.current_image is None:
            return
            
        # Get output directory
        output_dir = self.output_dir_input.text()
        if not output_dir:
            output_dir = os.path.dirname(self.burst_dir_input.text())
            if not output_dir:
                output_dir = os.getcwd()
        
        # Generate output filename
        timestamp = np.random.randint(10000)  # Simple unique identifier
        filename = f"denoised_{timestamp}.jpg"
        output_path = os.path.join(output_dir, filename)
        
        # Save the image
        cv2.imwrite(output_path, self.preview.current_image)
        print(f"Image saved: {output_path}")
        
        # Show saved confirmation
        self.statusBar().showMessage(f"Image saved to {output_path}", 3000)

if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec())