"""Manifest schema, metric map coordinates, image preprocessing and split auditing.

Manifest: {maps: {city: {image, mpp, pixel_origin_xy, centers_pixels?}},
 routes: [{name:'city/train_01', split:'train', known_start:[x,y],
           waypoints:[[x,y],...], observations:[{image,xy:[x,y],frame_id}]}]}.
pixel_origin_xy is the East/North position of the upper-left pixel in meters.
Every route uses the same city metric frame. Supplied waypoints are a fixed
reference; per-frame annotation positions are supervision/scoring only.
"""
from pathlib import Path
import hashlib
import json
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset


def image_tensor(image):
    return torch.from_numpy(np.asarray(image.convert('RGB')).copy()).permute(2, 0, 1).float() / 255.


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def load_manifest(path):
    path = Path(path).resolve()
    manifest = json.loads(path.read_text())
    def resolve(value):
        p = Path(value)
        return str(p if p.is_absolute() else path.parent / p)
    for spec in manifest['maps'].values():
        spec['image'] = resolve(spec['image'])
    for route in manifest['routes']:
        for item in route['observations']:
            item['image'] = resolve(item['image'])
        if len(route['waypoints']) < 2:
            raise ValueError('A route needs at least two supplied waypoints')
    return manifest


def audit_splits(manifest):
    identities = {key: set() for key in ['train', 'val', 'test']}
    counts = dict.fromkeys(identities, 0)
    cache = {}
    for route in manifest['routes']:
        split = route['split']
        for index, row in enumerate(route['observations']):
            # Context frames may precede a scored validation suffix.
            if split != 'train' and 'score_mask' in route and not route['score_mask'][index]:
                continue
            image = row['image']
            if image not in cache:
                cache[image] = file_hash(image)
            identities[split].add(cache[image])
            counts[split] += 1
    overlaps = {a + '_' + b: len(identities[a] & identities[b])
                for a, b in [('train', 'val'), ('train', 'test'), ('val', 'test')]}
    if any(overlaps.values()):
        raise ValueError('Image-content split overlap: ' + str(overlaps))
    return dict(observations=counts, unique_images={k: len(v) for k, v in identities.items()},
                SHA256_overlap=overlaps)


def audit_cached_splits(data_dir):
    routes = []
    for split in ['train', 'val', 'test']:
        for route in torch.load(Path(data_dir) / (split + '.pt'), map_location='cpu'):
            record = dict(split=split, observations=[dict(image=p) for p in route['image_paths']])
            if 'score_mask' in route:
                record['score_mask'] = route['score_mask'].tolist()
            routes.append(record)
    return audit_splits(dict(routes=routes))


def gallery_geometry(spec):
    image = Image.open(spec['image']).convert('RGB')
    mpp = float(spec['mpp'])
    if mpp <= 0:
        raise ValueError('mpp must be positive')
    pixels = spec.get('centers_pixels')
    if pixels is None:
        margin = int(spec.get('grid_margin_px', 128))
        stride = int(spec.get('stride_px', 18))
        pixels = [[x, y] for y in range(margin, image.height - margin + 1, stride)
                  for x in range(margin, image.width - margin + 1, stride)]
    pixels = np.asarray(pixels, dtype=np.float32)
    origin = np.asarray(spec['pixel_origin_xy'], dtype=np.float32)
    xy = np.column_stack([origin[0] + pixels[:, 0] * mpp,
                          origin[1] - pixels[:, 1] * mpp])
    if 'centers_xy' in spec:
        exact = np.asarray(spec['centers_xy'], dtype=np.float32)
        if exact.shape != xy.shape or float(np.max(np.abs(exact - xy))) > .01:
            raise ValueError('Explicit metric gallery centers disagree with map georeferencing')
        xy = exact
    order = np.lexsort((xy[:, 0], xy[:, 1]))
    return image, pixels[order], torch.from_numpy(xy[order].copy())


class GalleryImages(Dataset):
    def __init__(self, spec):
        self.image, self.pixels, self.xy = gallery_geometry(spec)
        self.crop_px = int(spec.get('crop_px', 256))

    def __len__(self):
        return len(self.xy)

    def __getitem__(self, index):
        x, y = (int(round(float(v))) for v in self.pixels[index])
        half = self.crop_px // 2
        patch = self.image.crop((x - half, y - half,
                                 x - half + self.crop_px, y - half + self.crop_px))
        # The 6.33m source uses a 256px crop then a 224px backbone input.
        patch = patch.resize((256, 256), Image.Resampling.BILINEAR)
        return image_tensor(patch)


class QueryImages(Dataset):
    def __init__(self, paths):
        self.paths = paths

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        with Image.open(self.paths[index]) as image:
            return image_tensor(image)
