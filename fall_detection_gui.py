import os
# Suppress TensorFlow oneDNN warning at the earliest point
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

import customtkinter as ctk
from tkinter import filedialog, messagebox
from PIL import Image
import cv2
import numpy as np
from fall_detection_engine import Fall_prediction
import time
import yaml
import json

# JSON encoder for NumPy types (from demo-fall-detection-cmd.py)
class JsonEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return super(JsonEncoder, self).default(obj)

class FallDetectionGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("Fall Detection System")
        self.root.geometry("900x700")

        # Set CustomTkinter appearance
        ctk.set_appearance_mode("dark")
        ctk.set_default_color_theme("blue")

        # Variables to store images
        self.images = []
        self.image_labels = []

        # Main frame
        self.main_frame = ctk.CTkFrame(root, corner_radius=10)
        self.main_frame.pack(pady=20, padx=20, fill="both", expand=True)

        # Title
        self.label = ctk.CTkLabel(
            self.main_frame,
            text="Fall Detection System",
            font=("Arial", 24, "bold")
        )
        self.label.pack(pady=10)

        # Upload buttons
        self.upload_img_btn = ctk.CTkButton(
            self.main_frame,
            text="Upload Images",
            command=self.upload_images,
            font=("Arial", 14),
            width=200,
            height=40
        )
        self.upload_img_btn.pack(pady=5)

        self.upload_video_btn = ctk.CTkButton(
            self.main_frame,
            text="Upload Video",
            command=self.upload_video,
            font=("Arial", 14),
            width=200,
            height=40
        )
        self.upload_video_btn.pack(pady=5)

        # Detect button
        self.detect_btn = ctk.CTkButton(
            self.main_frame,
            text="Detect Fall",
            command=self.detect_fall,
            font=("Arial", 14),
            width=200,
            height=40,
            state="disabled"
        )
        self.detect_btn.pack(pady=5)

        # Save YAML checkbox
        self.save_yaml_var = ctk.BooleanVar(value=False)
        self.save_yaml_check = ctk.CTkCheckBox(
            self.main_frame,
            text="Save results to YAML",
            variable=self.save_yaml_var,
            font=("Arial", 12)
        )
        self.save_yaml_check.pack(pady=5)

        # Frame for image previews
        self.image_frame = ctk.CTkFrame(self.main_frame, corner_radius=10)
        self.image_frame.pack(pady=10, fill="x")

        # Result display
        self.result_text = ctk.CTkTextbox(
            self.main_frame,
            height=150,
            width=600,
            font=("Arial", 12),
            corner_radius=10
        )
        self.result_text.pack(pady=10)
        self.result_text.insert("0.0", "Upload 2 or 3 images or a video to detect falls...")
        self.result_text.configure(state="disabled")

    def upload_images(self):
        self.images.clear()
        for label in self.image_labels:
            label.destroy()
        self.image_labels.clear()

        file_paths = filedialog.askopenfilenames(
            title="Select 2 or 3 Images",
            filetypes=[("Image files", "*.png *.jpg *.jpeg")]
        )

        if len(file_paths) not in [2, 3]:
            messagebox.showerror("Error", "Please select 2 or 3 images!")
            return

        for i, file_path in enumerate(file_paths):
            try:
                img = Image.open(file_path).convert("RGB")
                self.images.append(img)
                img_display = img.resize((150, 150), Image.Resampling.LANCZOS)
                ctk_img = ctk.CTkImage(light_image=img_display, dark_image=img_display, size=(150, 150))
                label = ctk.CTkLabel(self.image_frame, image=ctk_img, text="")
                label.grid(row=0, column=i, padx=10, pady=5)
                self.image_labels.append(label)
                # Debug: Print image details
                print(f"Uploaded image {i+1}: {file_path}, size={img.size}, mode={img.mode}")
            except Exception as e:
                messagebox.showerror("Error", f"Failed to load image {i+1}: {str(e)}")
                self.images.clear()
                self.image_labels.clear()
                return

        self.detect_btn.configure(state="normal")
        self.result_text.configure(state="normal")
        self.result_text.delete("0.0", "end")
        self.result_text.insert("0.0", f"{len(self.images)} images uploaded. Click 'Detect Fall' to analyze.")
        self.result_text.configure(state="disabled")

    def upload_video(self):
        self.images.clear()
        for label in self.image_labels:
            label.destroy()
        self.image_labels.clear()

        file_path = filedialog.askopenfilename(
            title="Select a Video",
            filetypes=[("Video files", "*.mp4 *.avi *.mov")]
        )

        if not file_path:
            return

        try:
            cap = cv2.VideoCapture(file_path)
            if not cap.isOpened():
                raise Exception("Failed to open video")

            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            print(f"Total frames in video: {total_frames}")
            if total_frames == 0:
                raise Exception("No frames found in video. Please select a valid video file.")
            if total_frames < 10:
                frame_indices = [i for i in range(total_frames)] + [total_frames-1] * (10-total_frames)
            else:
                frame_indices = [int(total_frames * i / 9) for i in range(10)]
            # Ensure all indices are within valid range
            frame_indices = [min(max(idx, 0), total_frames-1) for idx in frame_indices]
            print(f"Frame indices to extract: {frame_indices}")

            # Remove previous scrollbar if exists
            if hasattr(self, 'scrollbar'):
                self.scrollbar.destroy()
            if hasattr(self, 'canvas'):
                self.canvas.destroy()

            # Create a canvas and scrollbar for horizontal scrolling
            self.canvas = ctk.CTkCanvas(self.image_frame, width=800, height=170, bg="#242424", highlightthickness=0)
            self.scrollbar = ctk.CTkScrollbar(self.image_frame, orientation="horizontal", command=self.canvas.xview)
            self.scrollable_frame = ctk.CTkFrame(self.canvas, corner_radius=0)
            self.scrollable_frame.bind(
                "<Configure>",
                lambda e: self.canvas.configure(
                    scrollregion=self.canvas.bbox("all")
                )
            )
            self.canvas.create_window((0, 0), window=self.scrollable_frame, anchor="nw")
            self.canvas.configure(xscrollcommand=self.scrollbar.set)
            self.canvas.grid(row=0, column=0, sticky="ew")
            self.scrollbar.grid(row=1, column=0, sticky="ew")

            extracted = 0
            for idx in frame_indices:
                cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
                ret, frame = cap.read()
                if not ret:
                    print(f"Warning: Failed to read video frame at index {idx}. Skipping.")
                    continue
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                img = Image.fromarray(frame_rgb)
                self.images.append(img)
                img_display = img.resize((150, 150), Image.Resampling.LANCZOS)
                ctk_img = ctk.CTkImage(light_image=img_display, dark_image=img_display, size=(150, 150))
                label = ctk.CTkLabel(self.scrollable_frame, image=ctk_img, text="")
                label.grid(row=0, column=len(self.image_labels), padx=10, pady=5)
                self.image_labels.append(label)
                extracted += 1
                print(f"Video frame {len(self.images)}: index={idx}, size={img.size}, mode={img.mode}")

            cap.release()
            if extracted == 0:
                raise Exception("Failed to extract any frames from the video. Please try another file.")
            self.detect_btn.configure(state="normal")
            self.result_text.configure(state="normal")
            self.result_text.delete("0.0", "end")
            self.result_text.insert("0.0", f"{extracted} video frames extracted. Use the scrollbar to view them. Click 'Detect Fall' to analyze.")
            self.result_text.configure(state="disabled")
        except Exception as e:
            messagebox.showerror("Error", f"Failed to process video: {str(e)}")
            self.images.clear()
            self.image_labels.clear()

    def detect_fall(self):
        try:
            # If 10 frames (video), pass all to Fall_prediction
            if len(self.images) == 10:
                response = Fall_prediction(self.images)
            elif len(self.images) == 2:
                response = Fall_prediction(self.images[0], self.images[1])
            else:
                response = Fall_prediction(self.images[0], self.images[1], self.images[2])

            # Debug: Print response
            print("Fall_prediction response:", response)

            self.result_text.configure(state="normal")
            self.result_text.delete("0.0", "end")

            if response and response.get('category'):
                result = (
                    f"There is {response['category']}\n"
                    f"Confidence: {response['confidence']:.4f}\n"
                    f"Angle: {response['angle']:.2f}\n"
                    f"Keypoint Correlation: {response['keypoint_corr']}"
                )
                # Save to YAML if checked
                if self.save_yaml_var.get():
                    time_str = time.strftime("%Y%m%d-%H%M%S")
                    json_str = json.dumps(response, cls=JsonEncoder)
                    os.makedirs("tmp", exist_ok=True)
                    with open(f"tmp/{time_str}.yaml", "w") as file:
                        yaml.dump(json.loads(json_str), file)
            else:
                result = "There is no fall detected..."

            self.result_text.insert("0.0", result)
            self.result_text.configure(state="disabled")
        except Exception as e:
            messagebox.showerror("Error", f"Fall detection failed: {str(e)}")
            print("Detection error:", str(e))

if __name__ == "__main__":
    root = ctk.CTk()
    app = FallDetectionGUI(root)
    root.mainloop() 