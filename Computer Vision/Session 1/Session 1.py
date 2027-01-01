# SESSION 1 - Introduction to Computer Vision & OpenCV Setup

# Tasks
# 1. <p>Install OpenCV in your Anaconda environment with `pip install opencv-python`. Then, in a notebook named 'cv_first_look.ipynb', load a phone photo of your study desk saved as 'desk.jpg' using `cv2.imread` and print `cv2.__version__`, the array shape, the dtype, the minimum and maximum pixel values and the file size in KB. Hint: `cv2.imread` returns `None` when the path is wrong, so check `img is None` first.</p>
# 2. <p>Display 'desk.jpg' correctly inside the notebook as two side-by-side Matplotlib subplots: the raw array exactly as OpenCV loaded it (it looks blue-tinted) and a copy converted with `cv2.cvtColor(img, cv2.COLOR_BGR2RGB)`. Save the figure as 'bgr_vs_rgb.png' with `plt.savefig()` before `plt.show()`. Constraint: Do not use `cv2.imshow`, because it does not work inside Jupyter.</p>
# 3. <p>Create a script named 'cv_utils.py' with a function `load_rgb(path)` that reads an image with `cv2.imread`, raises `FileNotFoundError` with the path in the message when the result is `None`, and returns the RGB array. Import it in 'cv_first_look.ipynb' and show it working on 'desk.jpg' and failing cleanly, inside `try/except`, on a wrong file name.</p>
# 4. <p>Build a simple night-mode detector, like the one inside a CCTV camera. Photograph one room corner 6 times, 3 with lights on and 3 with lights off, saved as 'room_on_1.jpg' to 'room_off_3.jpg'. Using `load_rgb`, compute each photo's mean pixel value, pick a threshold from your six values, and save 'brightness_check.csv' with filename, mean_brightness, predicted and actual. Print the accuracy and run Restart & Run All. Constraint: Use `img.mean()` and pandas only, with no grayscale conversion yet.</p>

import cv2
from pathlib import Path
import cv2
import pandas as pd
import matplotlib.pyplot as plt

def load_rgb(path):
    """Read a color image and return its pixels in RGB order."""
    img = cv2.imread(str(path))
    if img is None:
        raise FileNotFoundError(f"Cannot read image: {path}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


path = Path('desk.jpg')
img = cv2.imread(str(path))
if img is None:
    raise FileNotFoundError(f'Cannot read {path.resolve()}')

print('OpenCV version:', cv2.__version__)
print('Shape:', img.shape)
print('Data type:', img.dtype)
print('Minimum pixel value:', img.min())
print('Maximum pixel value:', img.max())
print(f'File size: {path.stat().st_size / 1024:.2f} KB')

rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
fig, axes = plt.subplots(1, 2, figsize=(11, 5))
axes[0].imshow(img)
axes[0].set_title('Raw OpenCV array (BGR)')
axes[1].imshow(rgb)
axes[1].set_title('Converted to RGB')
for ax in axes:
    ax.axis('off')
plt.tight_layout()
plt.savefig('bgr_vs_rgb.png', dpi=150, bbox_inches='tight')
plt.show()


desk = load_rgb('desk.jpg')
print('Loaded desk.jpg:', desk.shape)
print('Matches the RGB conversion:', (desk == rgb).all())

try:
    load_rgb('wrong_filename.jpg')
except FileNotFoundError as error:
    print('Expected error:', error)


rows = []
for actual in ['on', 'off']:
    for i in range(1, 4):
        filename = f'room_{actual}_{i}.jpg'
        img = load_rgb(filename)
        rows.append({'filename': filename, 'mean_brightness': img.mean(), 'actual': actual})

df = pd.DataFrame(rows)
print(df.to_string(index=False))

off_max = df.loc[df['actual'] == 'off', 'mean_brightness'].max()
on_min = df.loc[df['actual'] == 'on', 'mean_brightness'].min()
threshold = (off_max + on_min) / 2
print(f'Threshold: {threshold:.2f}')
if off_max >= on_min:
    print('The brightness ranges overlap or touch.')

df['predicted'] = (df['mean_brightness'] >= threshold).map({True: 'on', False: 'off'})
df = df[['filename', 'mean_brightness', 'predicted', 'actual']]
df.to_csv('brightness_check.csv', index=False)
print(df.to_string(index=False))
accuracy = (df['predicted'] == df['actual']).mean()
print(f'Accuracy: {accuracy:.2%}')