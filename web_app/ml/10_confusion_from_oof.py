"""Per-class confusion matrices of the fine-tuned model from the saved out-of-fold predictions.
Labels come from data/meta_folds.csv (written by 01_dataset.py), in the same row order as the OOF arrays."""
import csv
import json
import os

import numpy as np

BASE = os.environ.get('DERMASCAN_BASE', os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results', 'colab_final1_fixed')
C = ['ACK', 'BCC', 'MEL', 'NEV', 'SCC', 'SEK']
y = np.array([C.index(r['diagnostic']) for r in csv.DictReader(open(f'{BASE}/data/meta_folds.csv'))])
logged = json.load(open(f'{R}/metrics.json'))
for name, key in [('image', 'image_oof'), ('fusion', 'fusion_oof')]:
    p = np.load(f'{R}/oof_{name}_probs.npy').argmax(1)
    cm = np.zeros((6, 6), int)
    np.add.at(cm, (y, p), 1)
    print(name, 'matches metrics.json:', bool((cm == np.array(logged[key]['cm'])).all()))
    for i, c in enumerate(C):
        print(f'{c} n={cm[i].sum()} row={cm[i].tolist()} recall={cm[i, i] / cm[i].sum():.3f} precision={cm[i, i] / cm[:, i].sum():.3f}')
