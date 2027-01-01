# SESSION 5 - Face Detection & Video Processing

# Tasks
# 1. <p>Finish by writing 'door_clip_annotated.mp4' with `cv2.VideoWriter` using `cv2.VideoWriter_fourcc(*'mp4v')`: every frame carries Haar face rectangles, its frame number written with `cv2.putText`, and the word MOTION when 'motion_log.csv' flags it. Assert that output and input frame counts match. Hint: The writer's size is (width, height) and must match the frames you write, and you must call `release()`.</p>
# 2. <p>In a notebook named 'face_video_lab.ipynb', open your webcam with `cv2.VideoCapture(0)` and capture 10 frames half a second apart using `time.sleep(0.5)` in a loop. Save them as 'cam_00.jpg' to 'cam_09.jpg', then show all 10 in a 2 by 5 Matplotlib grid saved as 'webcam_grid.png'. Hint: Discard the first 5 frames while the camera adjusts, check the `ret` value from `read()`, and always call `cap.release()`.</p>
# 3. <p>Detect your face in the 10 saved webcam frames. Load the Haar cascade from `cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'` with `cv2.CascadeClassifier`, run `detectMultiScale` on grayscale copies with `scaleFactor=1.1`, `minNeighbors=5` and `minSize=(60, 60)`, draw green rectangles with `cv2.rectangle`, and save the 10 marked frames as a grid named 'faces_marked_grid.png'. Print the number of faces found in each frame.</p>
# 4. <p>Record a 10-second phone clip of your doorway or corridor with you or one friend walking through, saved as 'door_clip.mp4'. Read it frame by frame with `cv2.VideoCapture`, resize each frame to a width of 480, blur it, and use `cv2.absdiff` against the previous frame and `cv2.threshold` at 25 to count changed pixels. Save 'motion_log.csv' with frame_no, motion_pixels and a motion flag set when more than 2% of pixels changed.</p>


import cv2
import numpy as np
import matplotlib.pyplot as plt
import time
import csv
from pathlib import Path


print("Working folder", Path.cwd())
cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
if cascade.empty():
    raise RuntimeError("Cannot load the frontal face cascade")

def mark_faces(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60))
    marked = frame.copy()
    for x, y, w, h in faces:
        cv2.rectangle(marked, (x, y), (x+w, y+h), (0, 255, 0), 2)
    return marked, len(faces)

names = [f"cam_{i:02d}.jpg" for i in range(10)]


cap = cv2.VideoCapture(0)
try:
    if not cap.isOpened():
        raise RuntimeError("Check webcam permissions and close other camera apps.")
    for _ in range(5):
        ret, frame = cap.read()
        if not ret:
            raise RuntimeError("Camera warm-up failed")
    for i, name in enumerate(names):
        ret, frame = cap.read()
        if not ret or not cv2.imwrite(name, frame):
            raise RuntimeError(f"Could not capture {name}")
        if i < 9:
            time.sleep(0.5)
finally:
    cap.release()


def grid(images, titles, filename):
    fig, axes = plt.subplots(2, 5, figsize=(15, 6), layout="constrained")
    for ax, image, title in zip(axes.flat, images, titles):
        ax.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        ax.set_title(title)
        ax.axis("off")
    fig.savefig(filename, dpi=140)
    plt.show()
    plt.close(fig)

photos = [cv2.imread(name) for name in names]
if any(photo is None for photo in photos):
    raise RuntimeError("Run the capture cell first.")
grid(photos, names, "webcam_grid.png")


marked_photos, titles = [], []
for name, photo in zip(names, photos):
    marked, count = mark_faces(photo)
    print(name, "faces found =", count)
    marked_photos.append(marked)
    titles.append(f"{name} | Faces {count}")
grid(marked_photos, titles, "faces_marked_grid.png")


source = "door_clip.mp4"
cap = cv2.VideoCapture(source)
rows = []
previous = None
try:
    if not cap.isOpened():
        raise FileNotFoundError(f"Check the video at {Path(source).resolve()}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not np.isfinite(fps) or fps <= 0:
        raise ValueError("Invalid frame rate")
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if previous is None:
            h, w = frame.shape[:2]
            # Use an even height for MP4 encoding.
            size = (480, max(2, 2 * round(240 * h / w)))
        small = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        changed = 0
        if previous is not None:
            diff = cv2.absdiff(blurred, previous)
            _, mask = cv2.threshold(diff, 25, 255, cv2.THRESH_BINARY)
            changed = int(np.count_nonzero(mask))
        motion = int(changed > 0.02 * blurred.size)
        rows.append((len(rows), changed, motion))
        previous = blurred
finally:
    cap.release()

input_count = len(rows)
if not input_count:
    raise ValueError("No readable frames")
with open("motion_log.csv", "w", newline="") as file:
    log = csv.writer(file)
    log.writerow(["frame_no", "motion_pixels", "motion"])
    log.writerows(rows)
print(f"{input_count} frames | {input_count/fps:.2f} seconds | {sum(r[2] for r in rows)} motion frames")


with open("motion_log.csv", newline="") as file:
    flags = {int(r["frame_no"]): int(r["motion"]) for r in csv.DictReader(file)}
assert set(flags) == set(range(input_count))

output = "door_clip_annotated.mp4"
cap = cv2.VideoCapture(source)
writer = cv2.VideoWriter(output, cv2.VideoWriter_fourcc(*'mp4v'), fps, size)
frame_no = 0
try:
    if not cap.isOpened() or not writer.isOpened():
        raise RuntimeError("Check input video and mp4v codec support")
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        small = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
        marked, count = mark_faces(small)
        cv2.rectangle(marked, (0, 0), (479, 34), (20, 20, 20), -1)
        cv2.putText(marked, f"Frame {frame_no}", (10, 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
        if flags[frame_no]:
            cv2.putText(marked, "MOTION", (375, 24),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 80, 255), 2)
        writer.write(marked)
        frame_no += 1
finally:
    cap.release()
    writer.release()

check = cv2.VideoCapture(output)
output_count = 0
try:
    while True:
        ret, frame = check.read()
        if not ret:
            break
        assert frame.shape[:2] == size[::-1]
        output_count += 1
finally:
    check.release()
print("Input frames =", input_count, "| Output frames =", output_count)
assert input_count == frame_no == output_count, "Frame count mismatch"