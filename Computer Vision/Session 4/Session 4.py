# SESSION 4 - Filters & Edge Detection

# Tasks
# 1. <p>Run `cv2.Canny` on the best-denoised image from the previous task with three threshold pairs: (50, 100), (100, 200) and (150, 250). Save the three edge maps side by side as 'canny_thresholds.png' with the number of edge pixels, from `np.count_nonzero`, in each title. Constraint: Blur the image before running Canny; do not run Canny on the noisy image.</p>
# 2. <p>Finish by writing a function `edge_density(path, low, high)` that loads an image in grayscale, applies `cv2.GaussianBlur` with a (5, 5) kernel, runs `cv2.Canny` and returns the percentage of edge pixels. Run it with thresholds 100 and 200 on 3 different phone photos of your own (a plain wall, your desk, a crowded shelf), and save the results as 'edge_report.csv'. Run Restart & Run All before submitting.</p>
# 3. <p>In a notebook named 'page_edges.ipynb', load a phone photo of a page from your notebook on your desk saved as 'notebook_page.jpg'. Resize it to a width of 800 pixels, convert it to grayscale and save it as 'page_clean.png'. Add Gaussian noise with `np.random.seed(42)` and `np.random.normal(0, 25, img.shape)`, clip the values to 0-255, convert back to `uint8`, save 'page_noisy.png' and print `cv2.PSNR(clean, noisy)`.</p>
# 4. <p>Find the best noise remover for 'page_noisy.png'. Apply `cv2.blur` with a (5, 5) kernel, `cv2.GaussianBlur` with a (5, 5) kernel and `sigmaX=0`, and `cv2.medianBlur` with a kernel size of 5. Print a table of each filter's `cv2.PSNR` against 'page_clean.png', sorted from highest to lowest, and save the three results side by side as 'denoise_compare.png'.</p>


import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import Image, display

page = cv2.imread('notebook_page.jpg')
if page is None:
    raise FileNotFoundError('Check notebook_page.jpg in the current folder')
h, w = page.shape[:2]
page = cv2.resize(page, (800, round(h * 800 / w)),
                  interpolation=cv2.INTER_AREA if w >= 800 else cv2.INTER_LINEAR)
img = cv2.cvtColor(page, cv2.COLOR_BGR2GRAY)
clean = img.copy()
cv2.imwrite('page_clean.png', clean)

np.random.seed(42)
noise = np.random.normal(0, 25, img.shape)
noisy = np.clip(img + noise, 0, 255).astype(np.uint8)
cv2.imwrite('page_noisy.png', noisy)
print('Shape:', clean.shape)
print(f'Noisy PSNR: {cv2.PSNR(clean, noisy):.2f} dB')


clean = cv2.imread('page_clean.png', cv2.IMREAD_GRAYSCALE)
noisy = cv2.imread('page_noisy.png', cv2.IMREAD_GRAYSCALE)
filters = {
    'Mean': cv2.blur(noisy, (5, 5)),
    'Gaussian': cv2.GaussianBlur(noisy, (5, 5), sigmaX=0),
    'Median': cv2.medianBlur(noisy, 5)
}
scores = pd.DataFrame([(name, cv2.PSNR(clean, result))
                       for name, result in filters.items()],
                      columns=['Filter', 'PSNR_dB'])
scores = scores.sort_values('PSNR_dB', ascending=False)
print(scores.round(3).to_string(index=False))
best_name = scores.iloc[0]['Filter']
best = filters[best_name]
print('Best filter:', best_name)
print(f'Change from noisy page: {cv2.PSNR(clean, best) - cv2.PSNR(clean, noisy):+.2f} dB')


def gallery(images, filename):
    fig, axes = plt.subplots(1, 3, figsize=(13, 5), layout='constrained')
    for ax, (title, pixels) in zip(axes, images):
        ax.imshow(pixels, cmap='gray', vmin=0, vmax=255)
        ax.set_title(title, fontsize=12, color='#16465c')
        ax.axis('off')
    fig.savefig(filename, dpi=150, bbox_inches='tight')
    plt.close(fig)
    display(Image(filename=filename, width=1000))

gallery([(f'{name}  |  {score:.2f} dB', filters[name])
         for name, score in scores.itertuples(index=False, name=None)],
        'denoise_compare.png')


maps = []
for low, high in [(50, 100), (100, 200), (150, 250)]:
    edges = cv2.Canny(best, low, high)
    count = np.count_nonzero(edges)
    title = f'({low}, {high})  |  {count:,} edge pixels'
    print(title)
    maps.append((title, edges))
gallery(maps, 'canny_thresholds.png')


def edge_density(path, low, high):
    gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise FileNotFoundError(path)
    blurred = cv2.GaussianBlur(gray, (5, 5), sigmaX=0)
    edges = cv2.Canny(blurred, low, high)
    return 100 * np.count_nonzero(edges) / edges.size

photos = ['plain_wall.jpg', 'desk.jpg', 'crowded_shelf.jpg']
report = pd.DataFrame({
    'photo': photos, 'low': 100, 'high': 200,
    'edge_density_percent': [edge_density(path, 100, 200) for path in photos]
})
assert report['edge_density_percent'].between(0, 100).all()
report.to_csv('edge_report.csv', index=False, float_format='%.6f')
print(report.to_string(index=False))
print('Highest edge density:', report.loc[report.edge_density_percent.idxmax(), 'photo'])