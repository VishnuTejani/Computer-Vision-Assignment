# SESSION 2 - Image Processing Basics

# Tasks
# 1. <p>In a notebook named 'product_thumbnails.ipynb', load 3 of your own phone photos of household items on a plain background (a steel tiffin box, a mug, a book) saved as 'item1.jpg', 'item2.jpg' and 'item3.jpg'. Resize each to a width of 400 pixels using `cv2.resize` with `interpolation=cv2.INTER_AREA`, keeping the aspect ratio, and save 'thumb_item1.jpg' to 'thumb_item3.jpg'. Constraint: Calculate the new height from the original ratio; do not type it in.</p>
# 2. <p>Measure how enlarging affects quality on 'thumb_item1.jpg'. Shrink it to a width of 100 pixels with `INTER_AREA`, then enlarge it back to its 400-pixel size three times using `INTER_NEAREST`, `INTER_LINEAR` and `INTER_CUBIC`. Compute the mean squared error against the original thumbnail for each method, show the results in a small table sorted from best to worst, and save a side-by-side figure as 'interpolation_compare.png'. Hint: Convert to `float` before subtracting, or the `uint8` values will wrap around.</p>
# 3. <p>Create a figure named 'channels_grid.png' with 3 rows (one per thumbnail) and 5 columns: the RGB image, its grayscale version made with `cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)`, and the separate red, green and blue channels shown with `cmap='gray'`. Hint: `cv2.split()` returns the channels in B, G, R order, not R, G, B.</p>
# 4. <p>Finish the notebook by saving 'thumb_report.csv' with one row per item: filename, original width and height, thumbnail width and height, memory in bytes of the colour array and of the grayscale array (`.nbytes`), and the mean value of the R, G and B channels. Add an `assert` that the colour array uses exactly 3 times the memory of the grayscale one. Run Restart & Run All before submitting.</p>


import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display

def read_image(path):
    img = cv2.imread(path)
    if img is None:
        raise FileNotFoundError(f'Cannot read {path} in the notebook folder')
    return img

def shrink(img, width):
    h, w = img.shape[:2]
    height = max(1, round(h * width / w))
    return cv2.resize(img, (width, height), interpolation=cv2.INTER_AREA)

files = ['item1.jpg', 'item2.jpg', 'item3.jpg']
sizes = {}
thumbs = {}
for name in files:
    photo = read_image(name)
    h, w = photo.shape[:2]
    sizes[name] = (w, h)
    path = 'thumb_' + name
    if not cv2.imwrite(path, shrink(photo, 400)):
        raise IOError(f'Cannot save {path}')
    thumbs[name] = read_image(path)
    print(path, (w, h), '->', thumbs[name].shape[1::-1])


ref = thumbs['item1.jpg']
small = shrink(ref, 100)
methods = {'INTER_NEAREST': cv2.INTER_NEAREST,
           'INTER_LINEAR': cv2.INTER_LINEAR,
           'INTER_CUBIC': cv2.INTER_CUBIC}
results = []
images = {'Original': ref}
for method, flag in methods.items():
    enlarged = cv2.resize(small, (ref.shape[1], ref.shape[0]), interpolation=flag)
    diff = ref.astype(float) - enlarged.astype(float)
    mse = np.mean(diff ** 2)
    results.append([method, mse])
    images[method] = enlarged

scores = pd.DataFrame(results, columns=['Method', 'MSE']).sort_values('MSE', ignore_index=True)
print('Lowest MSE on this photo:', scores.iloc[0]['Method'])
display(scores.round(4))

fig, axes = plt.subplots(1, 4, figsize=(14, 4), layout='constrained')
for ax, (title, img) in zip(axes, images.items()):
    ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), interpolation='nearest')
    ax.set_title(title)
    ax.axis('off')
fig.savefig('interpolation_compare.png', dpi=160, bbox_inches='tight')
plt.show()

fig, axes = plt.subplots(3, 5, figsize=(13, 9), layout='constrained')
for ax, title in zip(axes[0], ['RGB', 'Grayscale', 'Red', 'Green', 'Blue']):
    ax.set_title(title)

for row, (name, img) in enumerate(thumbs.items()):
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    b, g, r = cv2.split(img)
    axes[row, 0].imshow(rgb)
    axes[row, 0].set_ylabel(name)
    for ax, channel in zip(axes[row, 1:], [gray, r, g, b]):
        ax.imshow(channel, cmap='gray', vmin=0, vmax=255)
    for ax in axes[row]:
        ax.set_xticks([])
        ax.set_yticks([])
fig.savefig('channels_grid.png', dpi=150, bbox_inches='tight')
plt.show()


rows = []
for name, img in thumbs.items():
    w, h = sizes[name]
    th, tw = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    b, g, r = cv2.split(img)
    assert img.nbytes == 3 * gray.nbytes, name
    rows.append([name, w, h, tw, th, img.nbytes, gray.nbytes,
                 r.mean(), g.mean(), b.mean()])

report = pd.DataFrame(rows, columns=[
    'filename', 'original_width', 'original_height', 'thumbnail_width',
    'thumbnail_height', 'colour_bytes', 'grayscale_bytes', 'mean_R', 'mean_G', 'mean_B'])
report.to_csv('thumb_report.csv', index=False)
display(report.round(2))