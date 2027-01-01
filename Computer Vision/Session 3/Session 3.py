# SESSION 3 - Image Transformations

# Tasks
# 1. <p>Crop a 600 by 600 square around the main subject of 'banner_base.jpg' using NumPy slicing in the form `img[y1:y2, x1:x2]`, and save it as 'insta_post.jpg'. Add an `assert` that the cropped shape is (600, 600, 3). Pick the coordinates yourself so the subject sits in the centre of the square. Constraint: Do not use any cropping function from a library; use slicing only.</p>
# 2. <p>Build a figure named 'variation_gallery.png' showing 5 versions of 'banner_base.jpg' for a fest collage: rotated 15 degrees, rotated -15 degrees, rotated 90 degrees, flipped horizontally with `cv2.flip(img, 1)` and flipped vertically with `cv2.flip(img, 0)`. Hint: Use `cv2.getRotationMatrix2D` with the image centre, then `cv2.warpAffine`, whose `dsize` is (width, height).</p>
# 3. <p>Finish by writing a function `make_story(img)` that crops a 450 by 800 portrait region from 'banner_base.jpg', rotates it by 5 degrees, flips it horizontally and resizes it to 1080 by 1920 pixels. Call it, save the result as 'fest_story.jpg', and assert that its shape is (1920, 1080, 3). Run Restart & Run All before submitting the notebook and the saved images.</p>
# 4. <p>In a notebook named 'fest_poster.ipynb', load a landscape phone photo of a place you know (your college gate or your street) saved as 'fest_photo.jpg'. Resize it to exactly 1200 by 900 pixels with `cv2.resize` and save it as 'banner_base.jpg'. Print the shape of the result. Hint: `dsize` takes (width, height), but `img.shape` gives (height, width, channels).</p>

import cv2
import matplotlib.pyplot as plt

photo = cv2.imread('fest_photo.jpg')
if photo is None:
    raise FileNotFoundError('Place fest_photo.jpg beside the notebook.')

img = cv2.resize(photo, (1200, 900), interpolation=cv2.INTER_AREA)
if not cv2.imwrite('banner_base.jpg', img):
    raise IOError('Cannot save banner_base.jpg')
print('Banner shape', img.shape)

def show(image, size=(6, 4)):
    plt.figure(figsize=size)
    plt.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    plt.axis('off')
    plt.show()

img = cv2.imread('banner_base.jpg')
show(img)


cx, cy = 600, 520
x1, x2 = cx - 300, cx + 300
y1, y2 = cy - 300, cy + 300
post = img[y1:y2, x1:x2]
assert post.shape == (600, 600, 3)
if not cv2.imwrite('insta_post.jpg', post):
    raise IOError('Cannot save post')
print('Post shape', post.shape)
show(post, (4, 4))


def rotate(image, angle):
    h, w = image.shape[:2]
    centre = ((w - 1) / 2, (h - 1) / 2)
    matrix = cv2.getRotationMatrix2D(centre, angle, 1.0)
    if angle == 90:
        matrix[0, 2] += (h - w) / 2
        matrix[1, 2] += (w - h) / 2
        w, h = h, w
    return cv2.warpAffine(image, matrix, (w, h), borderMode=cv2.BORDER_REFLECT_101)

versions = [
    ('+15°', rotate(img, 15)),
    ('−15°', rotate(img, -15)),
    ('Horizontal flip', cv2.flip(img, 1)),
    ('Vertical flip', cv2.flip(img, 0)),
    ('90°', rotate(img, 90))
]

fig = plt.figure(figsize=(13, 7), layout='constrained')
grid = fig.add_gridspec(2, 3, width_ratios=[1, 1, 1.15])
axes = [fig.add_subplot(grid[i, j]) for i in range(2) for j in range(2)]
axes.append(fig.add_subplot(grid[:, 2]))
for ax, (label, image) in zip(axes, versions):
    ax.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    ax.set_title(label, fontsize=14)
    ax.axis('off')
fig.savefig('variation_gallery.png', dpi=150)
plt.show()


def make_story(img):
    h, w = img.shape[:2]
    x, y = w // 2, h // 2
    portrait = img[y-400:y+400, x-225:x+225]
    assert portrait.shape == (800, 450, 3)
    turned = rotate(portrait, 5)
    mirrored = cv2.flip(turned, 1)
    return cv2.resize(mirrored, (1080, 1920), interpolation=cv2.INTER_CUBIC)

story = make_story(img)
assert story.shape == (1920, 1080, 3)
if not cv2.imwrite('fest_story.jpg', story):
    raise IOError('Cannot save story')
print('Story shape', story.shape)
show(story, (3, 5))