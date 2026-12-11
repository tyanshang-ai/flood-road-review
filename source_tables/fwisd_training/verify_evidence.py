"""Check the release with Python's standard library. Optionally check local FWISD files."""
import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path


def file_digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, help='Directory containing img_dir and ann_dir')
    parser.add_argument('--checkpoint', type=Path, help='Archived trained checkpoint')
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    for line in (root / 'SHA256SUMS').read_text().splitlines():
        expected, name = line.split('  ', 1)
        require(file_digest(root / name) == expected, name)
    with (root / 'training_tiles.csv').open() as stream:
        rows = list(csv.DictReader(stream))
    groups = Counter()
    for i, row in enumerate(rows, 1):
        n = int(row['flooded_pixels'])
        require(row['dry_road_present'] in ['True', 'False'], row['tile'])
        require(n == 0 or n > 500, row['tile'])
        group = 'positive' if n > 500 else 'zero_dry_road' if row['dry_road_present'] == 'True' else 'zero_other'
        require(row['stratum'] == group and int(row['row']) == i, row['tile'])
        groups[group] += 1
        if args.data_root:
            for kind in ['image', 'mask']:
                name = args.data_root / row[kind + '_path']
                require(file_digest(name)[:16] == row[kind + '_sha256_prefix16'], str(name))
    require(len(rows) == len({row['image_path'] for row in rows}) == 477, 'image paths')
    require(len({row['image_sha256_prefix16'] for row in rows}) == 477, 'image digest prefixes')
    splits = Counter((Path(row['image_path']).parent.name, row['stratum']) for row in rows)
    require(splits == {('train', 'positive'): 180, ('train', 'zero_dry_road'): 122,
                       ('train', 'zero_other'): 57, ('val', 'positive'): 57,
                       ('val', 'zero_dry_road'): 38, ('val', 'zero_other'): 23}, 'source splits')
    require(groups == {'positive': 237, 'zero_dry_road': 160, 'zero_other': 80}, 'tile counts')
    log = json.loads((root / 'frontend_train_log.json').read_text())
    require(log['n_samples'] == 477 and log['epochs'] == 25 and log['seed'] == 42, 'training configuration')
    require([r['epoch'] for r in log['loss_history']] == list(range(1, 26)), 'epochs')
    require(log['crasar_windows_included'] == log['spacenet8_tiles_included'] == 0, 'exposure')
    if args.checkpoint:
        require(file_digest(args.checkpoint) == log['weights_sha256'], 'checkpoint')
    print('Verified package files, 477 unique RGB paths (359 train + 118 val; 237 + 160 + 80), and 25 recorded training losses.')
    if args.data_root:
        print('Verified all 954 image/mask digest prefixes.')
    if args.checkpoint:
        print('Verified archived checkpoint SHA-256.')


if __name__ == '__main__':
    main()
