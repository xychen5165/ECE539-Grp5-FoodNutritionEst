"""Render saved multi-view predictions and the original/mask/crop handoff."""
from pathlib import Path
import argparse
import json

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageOps

EXP = Path(__file__).resolve().parents[1]


def thumbnail(image):
    image = image.copy()
    image.thumbnail((900, 900))
    return image


def render(output):
    output = Path(output)
    config = json.loads((EXP / 'protocol.json').read_text())
    result = json.loads((output / 'comparison.json').read_text())
    segmentations = {r['photo']: r for r in json.loads((output / 'segmentation.json').read_text())}
    figures = output / 'figures'
    figures.mkdir(exist_ok=True)
    fig, axes = plt.subplots(4, 3, figsize=(11, 13))
    for row, photo in enumerate(config['photos']):
        record = segmentations[photo['id']]
        with Image.open(EXP / photo['path']) as source:
            image = ImageOps.exif_transpose(source).convert('RGB')
        with Image.open(output / 'masks' / (photo['id'] + '.png')) as source:
            mask = source.copy()
        views = [thumbnail(image), thumbnail(mask), thumbnail(image.crop(record['box_xyxy']))]
        for ax, view in zip(axes[row], views):
            ax.imshow(view, cmap='gray', vmin=0, vmax=255)
            ax.set_xticks([]); ax.set_yticks([])
        axes[row, 0].set_ylabel(photo['id'] + '\n' + photo['condition'].replace(', ', '\n'), fontsize=9)
        axes[row, 1].set_xlabel(f"Foreground: {100 * record['foreground_fraction']:.1f}% of frame", fontsize=9)
        axes[row, 2].set_xlabel(f"Crop: {100 * record['crop_area_fraction']:.1f}% of frame", fontsize=9)
    for ax, title in zip(axes[0], ['Original photo', 'Predicted SAM mask', 'Natural crop (+10% margin)']):
        ax.set_title(title, fontsize=11)
    fig.suptitle('Same meal, four views: fixed Stage A segmentation and crop', fontsize=14)
    fig.tight_layout(rect=(0, 0, 1, .97))
    fig.savefig(figures / 'segmentation_comparison.png', dpi=140)
    plt.close(fig)

    modes = [('B11', 'B11 direct prediction', '#2980b9'), ('B18-auto', 'B18 automatic', '#d68910'),
             ('B18-reviewed-adds', 'B18 + same reported food names', '#218c58')]
    targets = [('mass_g', 'Predicted mass (g)'), ('energy_kcal', 'Predicted energy (kcal)'),
               ('protein_g', 'Predicted protein (g)'), ('carbohydrate_g', 'Predicted carbohydrate (g)'),
               ('fat_g', 'Predicted fat (g)')]
    lookup = {(r['photo'], r['mode']): r for r in result['aggregate']}
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 8))
    x = np.arange(4)
    for ax, (target, title) in zip(axes.flat, targets):
        for mode, label, color in modes:
            records = [lookup[p['id'], mode] for p in config['photos']]
            ax.errorbar(x, [r['mean'][target] for r in records], yerr=[r['seed_sd'][target] for r in records],
                        marker='o', capsize=4, color=color, label=label, linewidth=1.5)
        ax.set_xticks(x); ax.set_xticklabels(['Far\n3884', 'Close\n3885', 'Higher\n3888', 'Oblique\n3887'])
        ax.set_title(title, fontsize=11)
        ax.grid(axis='y', alpha=.25)
    axes[1, 2].axis('off')
    handles, labels = axes[0, 0].get_legend_handles_labels()
    axes[1, 2].legend(handles, labels, loc='upper left', fontsize=10, frameon=False)
    axes[1, 2].text(0, .48, 'Mean prediction across 3 fixed seeds.\nBars show seed standard deviation.\n\nThese are predictions, not errors.\nNo measured nutrient ground truth.\nOne plate; four photographs.', transform=axes[1, 2].transAxes, fontsize=11, va='top')
    fig.suptitle('Prediction sensitivity to framing distance and viewpoint', fontsize=15)
    fig.tight_layout(rect=(0, 0, 1, .95))
    fig.savefig(figures / 'prediction_comparison.png', dpi=150)
    plt.close(fig)
    print('Saved segmentation and prediction figures:', figures)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    render(parser.parse_args().output)
