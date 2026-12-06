"""CP467 Group 14 - Brian Mac

Builds the correct / misclassified example grids for the final RBF SVM
(C=100, gamma=0.0003). The images were picked from SVM_predictions.npy:
correct = one image from each of the 10 highest-F1 classes,
wrong   = two images from each of the 5 largest SVM confusions.
"""

import sys
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

CORRECT = [
    ("pho/1224198.jpg", "pho", "pho"),
    ("french_fries/3857595.jpg", "french_fries", "french_fries"),
    ("spaghetti_bolognese/3225171.jpg", "spaghetti_bolognese", "spaghetti_bolognese"),
    ("hot_dog/2281243.jpg", "hot_dog", "hot_dog"),
    ("pizza/2871261.jpg", "pizza", "pizza"),
    ("fried_rice/424164.jpg", "fried_rice", "fried_rice"),
    ("caesar_salad/1489598.jpg", "caesar_salad", "caesar_salad"),
    ("greek_salad/3604854.jpg", "greek_salad", "greek_salad"),
    ("chocolate_cake/1826433.jpg", "chocolate_cake", "chocolate_cake"),
    ("ramen/1290669.jpg", "ramen", "ramen"),
]
WRONG = [
    ("greek_salad/33547.jpg", "greek_salad", "caesar_salad"),
    ("greek_salad/995575.jpg", "greek_salad", "caesar_salad"),
    ("ramen/613375.jpg", "ramen", "pho"),
    ("ramen/601979.jpg", "ramen", "pho"),
    ("caesar_salad/2949157.jpg", "caesar_salad", "greek_salad"),
    ("caesar_salad/1490030.jpg", "caesar_salad", "greek_salad"),
    ("ice_cream/2862530.jpg", "ice_cream", "chocolate_cake"),
    ("ice_cream/2720178.jpg", "ice_cream", "chocolate_cake"),
    ("hot_dog/133245.jpg", "hot_dog", "french_fries"),
    ("hot_dog/917699.jpg", "hot_dog", "french_fries"),
]


def grid(items, data_dir, out_file):
    fig, axes = plt.subplots(2, 5, figsize=(12, 5.8))
    for ax, (rel, true, pred) in zip(axes.ravel(), items):
        img = cv2.imread(str(data_dir / "images" / rel))
        if img is None:
            raise FileNotFoundError(data_dir / "images" / rel)
        img = cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), (256, 256))
        ax.imshow(img)
        ax.axis("off")
        colour = "black" if true == pred else "#b91c1c"
        ax.set_title(f"True: {true.replace('_', ' ')}\nPred: {pred.replace('_', ' ')}",
                     fontsize=10, color=colour)
    fig.tight_layout()
    fig.savefig(out_file, dpi=200)
    plt.close(fig)
    print("saved", out_file)


def find_data_dir(start):
    """Return the folder that has images/pho/ inside it, searching below start."""
    start = Path(start).expanduser().resolve()
    if (start / "images" / "pho").is_dir():
        return start
    for d in start.rglob("pho"):
        if d.is_dir() and d.parent.name == "images":
            return d.parent.parent
    sys.exit(f"Could not find an images/pho folder inside {start}.\n"
             f"Pass the Food-101 folder: python make_example_grids.py \"C:\\path\\to\\food-101\"")


if __name__ == "__main__":
    start = sys.argv[1] if len(sys.argv) > 1 else "."
    data_dir = find_data_dir(start)
    print("Using images from:", data_dir / "images")
    out_dir = Path.cwd()
    grid(CORRECT, data_dir, out_dir / "fig_correct_examples.png")
    grid(WRONG, data_dir, out_dir / "fig_wrong_examples.png")
    print("Both figures are in:", out_dir)
