"""Record reference errors, inference timing and extra checks for the ten-pair demo."""
import argparse
import json
import math
import os
from pathlib import Path
import platform
import statistics
import sys
import tempfile
from time import perf_counter

os.environ.setdefault('OPENBLAS_NUM_THREADS', '4')

import numpy as np
import PIL
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from clip import CLIP

ATOL = 5e-5
RTOL = 5e-4


def compare(actual, reference):
    np.testing.assert_allclose(actual, reference, rtol=RTOL, atol=ATOL)
    error = np.abs(actual - reference)
    return {'shape': list(actual.shape), 'dtype': str(actual.dtype),
            'elements': actual.size, 'max_absolute_error': float(error.max()),
            'mean_absolute_error': float(error.mean()),
            'max_fraction_of_tolerance': float((error / (ATOL + RTOL * np.abs(reference))).max()),
            'max_unit_norm_error': float(np.abs(np.sqrt((actual * actual).sum(axis=1)) - 1).max())}


def plot_scores(scores, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 7), layout='constrained')
    image = ax.imshow(scores, cmap='viridis', vmin=-1, vmax=1)
    for row, values in enumerate(scores):
        for col, value in enumerate(values):
            ax.text(col, row, f'{value:.2f}', ha='center', va='center',
                    fontsize=8, color='white' if value < 0.23 else '#191919',
                    fontweight='bold' if row == col else 'normal')
    indices = range(len(scores))
    labels = [f'{index + 1:02d}' for index in indices]
    ax.set(xticks=indices, xticklabels=labels, yticks=indices, yticklabels=labels,
           xlabel='Text record', ylabel='Image record',
           title='Cosine similarity of the 10 demo pairs')
    fig.colorbar(image, ax=ax, shrink=0.84, label='Cosine similarity')
    fig.savefig(output, dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plot', action='store_true', help='Render a similarity matrix with Matplotlib')
    args = parser.parse_args()
    output = ROOT / 'results'
    output.mkdir(exist_ok=True)
    demo_root = ROOT / 'demo_data'
    demo = json.loads((demo_root / 'cases.json').read_text(encoding='utf-8'))
    gallery = demo['gallery']
    start = perf_counter()
    model = CLIP()
    load_seconds = perf_counter() - start

    pixels = np.concatenate([model.preprocess_image(demo_root / row['image']) for row in gallery])
    tokens = model.preprocess_text([row['text'] for row in gallery])
    samples = {'image_batch_10': [], 'text_batch_10': []}
    for _ in range(3):
        start = perf_counter()
        images = model.image_encoder(pixels)
        samples['image_batch_10'].append(perf_counter() - start)
        start = perf_counter()
        texts = model.text_encoder(tokens)
        samples['text_batch_10'].append(perf_counter() - start)

    with np.load(demo_root / 'reference.npz', allow_pickle=False) as reference:
        np.testing.assert_array_equal(tokens, reference['tokens'])
        image_check = compare(images, reference['image_embeddings'])
        text_check = compare(texts, reference['text_embeddings'])
    for check in (image_check, text_check):
        assert check['dtype'] == 'float32'
        assert check['max_unit_norm_error'] < 1e-6

    scores = model.similarity(images, texts)
    rankings = []
    for case in demo['cases']:
        index = case['query_index']
        values = scores[:, index] if case['direction'] == 'text_to_image' else scores[index]
        first, second = model.rank(values)[:2]
        assert gallery[first]['article_id'] == case['expected_article_id'], case['case_id']
        rankings.append({'case': case['case_id'], 'top1_record': int(first) + 1,
                         'cosine': float(values[first]), 'margin': float(values[first] - values[second])})

    loss = model.contrastive_loss(images, texts)
    shifted_loss = model.contrastive_loss(images, np.concatenate((texts[1:], texts[:1])))
    assert math.isfinite(loss) and 0 <= loss < shifted_loss
    assert model.contrastive_loss(images[:1], texts[:1]) == 0
    uniform = np.zeros((3, 512), dtype='float32')
    assert math.isclose(model.contrastive_loss(uniform, uniform), math.log(3), abs_tol=1e-12)

    single_image = model.image_encoder(pixels[:1])
    single_text = model.text_encoder(tokens[:1])
    np.testing.assert_allclose(single_image, images[:1], rtol=RTOL, atol=ATOL)
    np.testing.assert_allclose(single_text, texts[:1], rtol=RTOL, atol=ATOL)

    # The first EOT must pool the same vector even with words appended after it.
    before, after = model.encode_text(['museum <end_of_text>', 'museum <end_of_text> bicycles'])
    np.testing.assert_allclose(before, after, rtol=RTOL, atol=ATOL)
    long_tokens = model.preprocess_text('museum ' * 100)
    assert long_tokens.shape == (1, 77) and long_tokens[0, -1] == 49407

    free_text = 'a red sports car at an auto show'
    free_scores = model.similarity(images, model.encode_text(free_text))[:, 0]
    free_best = int(model.rank(free_scores)[0])
    with tempfile.TemporaryDirectory() as directory:
        image_path = Path(directory) / 'grayscale.png'
        with Image.open(demo_root / gallery[6]['image']) as image:
            image.convert('L').resize((320, 240)).save(image_path)
        grayscale_feature = model.encode_image(image_path)
        assert grayscale_feature.shape == (1, 512) and np.isfinite(grayscale_feature).all()
        grayscale_scores = model.similarity(grayscale_feature, texts)[0]
        grayscale_best = int(model.rank(grayscale_scores)[0])

    record = {
        'environment': {'os': platform.platform(), 'python': platform.python_version(),
                        'numpy': np.__version__, 'pillow': PIL.__version__,
                        'openblas_num_threads': os.environ['OPENBLAS_NUM_THREADS']},
        'reference': {'rtol': RTOL, 'atol': ATOL, 'tokens_equal': int(tokens.size),
                      'image': image_check, 'text': text_check},
        'curated_queries': rankings,
        'contrastive_loss': {'matched': loss, 'rotated_pairs': shifted_loss,
                             'one_pair': 0.0, 'uniform_three_choices': math.log(3)},
        'extra_checks': {
            'image_single_batch_max_difference': float(np.abs(single_image - images[:1]).max()),
            'text_single_batch_max_difference': float(np.abs(single_text - texts[:1]).max()),
            'first_eot_suffix_max_difference': float(np.abs(before - after).max()),
            'long_text_ends_in_eot': True,
            'free_text': {'query': free_text, 'top1_record': free_best + 1,
                          'headline': gallery[free_best]['headline'], 'cosine': float(free_scores[free_best])},
            'grayscale_image': {'source_record': 7, 'size': [320, 240],
                                'top1_record': grayscale_best + 1,
                                'headline': gallery[grayscale_best]['headline'],
                                'cosine': float(grayscale_scores[grayscale_best])}},
        'timing': {'scope': 'wall time; encoder batches exclude loading, preprocessing and result export',
                   'load_once_s': load_seconds,
                   **{name: {'samples_s': values, 'median_s': statistics.median(values)}
                      for name, values in samples.items()}},
        'cosine_matrix': scores.tolist(),
    }
    (output / 'verification.json').write_text(json.dumps(record, ensure_ascii=False, indent=2) + '\n',
                                              encoding='utf-8')
    if args.plot:
        plot_scores(scores, output / 'similarity_matrix.png')
    print('Passed reference, retrieval, loss, batch and first-EOT checks.')
    print('Recorded timing and query results in results/verification.json.')


if __name__ == '__main__':
    main()
