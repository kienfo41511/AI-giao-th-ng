# [(400, 600), (1280, 600), (1980, 900), (20, 900)]

import io
import time
import copy

import cv2
import torch
import requests
import tempfile

from check_region import CheckRegion
from region_analytics import Analytics
from ultralytics.utils.checks import check_requirements
from ultralytics.utils.downloads import GITHUB_ASSETS_STEMS
import os

# region_points = [(400, 500), (1250, 500), (960, 200), (630, 200)]  # For rectangle region counting
# Init ObjectCounter

# Function to download the video from an external URL
def download_video(url):
    response = requests.get(url, stream=True)
    if response.status_code == 200:
        temp_video = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
        with open(temp_video.name, "wb") as f:
            for chunk in response.iter_content(chunk_size=1024*1024):
                if chunk:
                    f.write(chunk)
            print("Successful, check: ", temp_video.name)
        return temp_video.name
    else:
        st.error("Failed to download video. Please check the URL.")
        return None

def inference(model=None):
    """Performs real-time object detection on video input using YOLO in a Streamlit web application."""
    # Disable Streamlit file watcher to prevent PyTorch class inspection error
    os.environ["STREAMLIT_SERVER_ENABLE_FILE_WATCHER"] = "false"
    
    check_requirements("streamlit>=1.29.0")  # scope imports for faster ultralytics package load speeds
    import streamlit as st

    from ultralytics import YOLO

    # Hide main menu style
    menu_style_cfg = """<style>MainMenu {visibility: hidden;}</style>"""

    # Main title of streamlit application
    main_title_cfg = """<div><h1 style="color:#FF64DA; text-align:center; font-size:40px; 
                             font-family: 'Archivo', sans-serif; margin-top:-50px;margin-bottom:20px;">
                    Real-time object detection Application
                    </h1></div>"""
    # Set html page configuration
    st.set_page_config(page_title="Streamlit App", layout="wide", initial_sidebar_state="auto")

    # Append the custom HTML
    st.markdown(menu_style_cfg, unsafe_allow_html=True)
    st.markdown(main_title_cfg, unsafe_allow_html=True)

    # Add elements to vertical setting menu
    st.sidebar.title("User Configuration")

    # Add video source selection dropdown
    source = st.sidebar.selectbox(
        "Video Source",
        ("Webcam", "Upload Video", "Video URL"),
    )

    vid_file_name = ""
    if source == "Upload Video":
        vid_file = st.sidebar.file_uploader("Upload Video File", type=["mp4", "mov", "avi", "mkv"])
        if vid_file is not None:
            g = io.BytesIO(vid_file.read())  # BytesIO Object
            vid_location = "ultralytics.mp4"
            with open(vid_location, "wb") as out:  # Open temporary file as bytes
                out.write(g.read())  # Read bytes into file
            vid_file_name = "ultralytics.mp4"

    elif source == "Webcam":
        vid_file_name = 0
        preview = st.empty()

    elif source == "Video URL":
        video_url = st.sidebar.text_input("Enter Video URL")
        if video_url:
            try:
                vid_file_name = download_video(video_url)
                if not vid_file_name:
                    st.error("Cannot load video from: ", video_url)
                else:
                    st.success(f"Load video successful: {vid_file_name}")
            except Exception as e:
                st.error(f"Error loading video from URL: {e}")
                vid_file_name = None

    # Add dropdown menu for model selection
    # available_models = [x.replace("yolo", "YOLO") for x in GITHUB_ASSETS_STEMS if x.startswith("yolov8n") or x.startswith("yolo11n")]
    available_models = ["YOLOv8n", "YOLOv10n","YOLO11n"]
    if model:
        available_models.insert(0, model.split(".pt")[0])  # insert model without suffix as *.pt is added later

    selected_model = st.sidebar.selectbox("Model", available_models)
    with st.spinner("Model is downloading..."):
        model = YOLO(f"{selected_model.lower()}.pt")  # Load the YOLO model
        class_names = list(model.names.values())  # Convert dictionary to list of class names
    st.success("Model loaded successfully!")

    # Multiselect box with class names and get indices of selected classes
    selected_classes = st.sidebar.multiselect("Classes", class_names, default=class_names[:3])
    selected_ind = [class_names.index(option) for option in selected_classes]

    if not isinstance(selected_ind, list):  # Ensure selected_options is a list
        selected_ind = list(selected_ind)
    
    # Add input box for region points
    region_points = [(100, 650), (1250, 650), (1250, 400), (630, 400)]
    region_points_input = st.sidebar.text_area(
        "Region Points (format: [(x1, y1), (x2, y2), ...])",
        value="[(100, 650), (1250, 650), (1250, 400), (630, 400)]"
    )
    # Parse the input to create region_points
    if st.sidebar.button("Add region"):
        try:
            region_points = eval(region_points_input)  # Convert string input to list of tuples
        except Exception as e:
            st.error(f"Invalid input for region points: {e}")
            region_points = [(100, 650), (1250, 650), (1250, 400), (630, 400)]  # Default value

    # enable_trk = st.sidebar.radio("Enable Tracking", ("Yes", "No"))
    # conf = float(st.sidebar.slider("Confidence Threshold", 0.0, 1.0, 0.25, 0.01))
    # iou = float(st.sidebar.slider("IoU Threshold", 0.0, 1.0, 0.45, 0.01))
    # Display the first frame of the video
    cap = cv2.VideoCapture(vid_file_name)
    # preview = st.columns(1)
    success, frame = cap.read()
    if success:
        # preview = st.image(frame, channels="BGR")  # Display the first frame in the original frame column
        for point in region_points:
            cv2.circle(frame, point, 5, (0, 255, 0), -1)  # Draw a circle at each region point
        # Optionally, draw lines connecting the points
        for i in range(len(region_points)):
            start_point = region_points[i]
            end_point = region_points[(i + 1) % len(region_points)]  # Connect to the next point
            cv2.line(frame, start_point, end_point, (255, 0, 0), 2)  # Draw a line between points

        preview = st.image(frame, channels="BGR")  # Display the modified frame with region points
    cap.release()  # Release the video capture
    

    try:
        region_points = eval(region_points_input)  # Convert string input to list of tuples
    except Exception as e:
        st.error(f"Invalid input for region points: {e}")
        region_points = [(100, 650), (1250, 650), (1250, 400), (630, 400)]  # Default value
    
    titl1, titl2 = st.columns(2)
    text1 = titl1.empty()
    text2 = titl2.empty()
    col1, col2 = st.columns(2)
    org_frame = col1.empty()
    ann_frame = col2.empty()

    text3 = st.empty()
    col3, col4 = st.columns(2)
    ann1_frame = col3.empty()
    ann2_frame = col4.empty()

    fps_display = st.sidebar.empty()  # Placeholder for FPS display

    if st.sidebar.button("Start"):
        preview.empty()
        videocapture = cv2.VideoCapture(vid_file_name)  # Capture the video

        if not videocapture.isOpened():
            st.error("Could not open webcam.")

        stop_button = st.button("Stop")  # Button to stop the inference

        # CHECK REGION
        checkcheck = CheckRegion(
            show=False,  # Display the output
            region=region_points,  # Pass region points
            model=f"{selected_model.lower()}.pt",  # model="yolo11n-obb.pt" for object counting using YOLO11 OBB model.
            classes=selected_ind,

        )

        # Init analytics
        analytics_count = Analytics(
            show=False,  # Display the output
            analytics_type="line",  # Pass the analytics type, could be "pie", "bar" or "area".
            model=f"{selected_model.lower()}.pt",  # Path to the YOLO11 model file
            classes=selected_ind,
        )
        analytics_volumn = Analytics(
            show=False,  # Display the output
            analytics_type="line",  # Pass the analytics type, could be "pie", "bar" or "area".
            model=f"{selected_model.lower()}.pt",  # Path to the YOLO11 model file
            classes=selected_ind,
        )
        frame_count = 0

        while videocapture.isOpened():
            success, frame = videocapture.read()
            if not success:
                st.warning("Failed to read frame from webcam. Please make sure the webcam is connected properly.")
                break

            # Create a deep copy of the frame
            frame_copy = copy.deepcopy(frame)
            frame_copy1 = copy.deepcopy(frame)
            frame_copy2 = copy.deepcopy(frame)

            prev_time = time.time()  # Store initial time for FPS calculation

            
            # annotated_frame1 = counter.count(frame)
            annotated_frame1 = checkcheck.check(frame)
            # annotated_frame = heatmap.generate_heatmap(frame)
            frame_count += 1
            annotated_frame2 = analytics_count.process_data(frame_copy1, frame_count, plot="volumn")
            annotated_frame3 = analytics_volumn.process_data(frame_copy2, frame_count, plot="count")
            # annotated_frame3 = analytics.draw_volumn(frame_copy2, frame_count)

            # Calculate model FPS
            curr_time = time.time()
            fps = 1 / (curr_time - prev_time)

            # display frame
            text1.markdown("<h3 style='text-align: center;'>Original stream</h3>", unsafe_allow_html=True)  # Title for annotated frame
            org_frame.image(frame_copy, channels="BGR")
            text2.markdown("<h3 style='text-align: center;'>Traffic monitor</h3>", unsafe_allow_html=True)
            ann_frame.image(annotated_frame1, channels="BGR")
            text3.markdown("<h3 style='text-align: center;'>Analytics</h3>", unsafe_allow_html=True)
            ann1_frame.image(annotated_frame2, channels="BGR")
            ann2_frame.image(annotated_frame3, channels="BGR")

            if stop_button:
                break
                # videocapture.release()  # Release the capture
                torch.cuda.empty_cache()  # Clear CUDA memory
                st.stop()  # Stop streamlit app
                

            # Display FPS in sidebar
            fps_display.metric("FPS", f"{fps:.2f}")

        # Release the capture
        # videocapture.release()

    # # Clear CUDA memory
    # torch.cuda.empty_cache()

    # # Destroy window
    # cv2.destroyAllWindows()


# Main function call
if __name__ == "__main__":
    inference()
