"""Manifest schema, metric map coordinates, image preprocessing and split auditing.

Manifest: {maps: {city: {image, mpp, pixel_origin_xy, centers_pixels, centers_xy}},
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
    for item in manifest['visual_train']:
        item['image'] = resolve(item['image'])
    audit_reference_geometry(manifest)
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
    for row in manifest.get('visual_train', []):
        image = row['image']
        if image not in cache:
            cache[image] = file_hash(image)
        identities['train'].add(cache[image])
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
    pixels = spec['centers_pixels']
    pixels = np.asarray(pixels, dtype=np.float32)
    origin = np.asarray(spec['pixel_origin_xy'], dtype=np.float32)
    xy = np.column_stack([origin[0] + pixels[:, 0] * mpp,
                          origin[1] - pixels[:, 1] * mpp])
    exact = np.asarray(spec['centers_xy'], dtype=np.float32)
    if exact.shape != xy.shape or float(np.max(np.abs(exact - xy))) > .01:
        raise ValueError('Explicit metric gallery centers disagree with map georeferencing')
    xy = exact
    order = np.lexsort((xy[:, 0], xy[:, 1]))
    return image, pixels[order], torch.from_numpy(xy[order].copy())


class GalleryImages(Dataset):
    def __init__(self, spec):
        self.image, self.pixels, self.xy = gallery_geometry(spec)
        self.crop_px = 256

    def __len__(self):
        return len(self.xy)

    def __getitem__(self, index):
        x, y = (int(round(float(v))) for v in self.pixels[index])
        half = self.crop_px // 2
        patch = self.image.crop((x - half, y - half,
                                 x - half + self.crop_px, y - half + self.crop_px))
        # Satellite crops use 256px; the shared backbone receives 224px inputs.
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


def rdp3_indices(points):
    """目前發布版本使用的3m RDP；保留點順序與原訓練資料一致。"""
    points = np.asarray(points, dtype=np.float32)
    if len(points) < 2:
        raise ValueError('路徑至少需要兩個位置')
    keep = {0, len(points) - 1}
    stack = [(0, len(points) - 1)]
    while stack:
        a, b = stack.pop()
        if b - a < 2:
            continue
        delta = points[b] - points[a]
        relative = points[a + 1:b] - points[a]
        fraction = np.clip((relative * delta).sum(-1) /
                           max(float(delta @ delta), 1e-12), 0, 1)
        distance = np.linalg.norm(relative - fraction[:, None] * delta, axis=-1)
        index = int(distance.argmax())
        if distance[index] > 3.:
            middle = a + 1 + index
            keep.add(middle)
            stack.extend([(a, middle), (middle, b)])
    return sorted(keep)


def audit_reference_geometry(manifest):
    """逐條確認Train／Val保留的waypoint確實是3m簡化結果。"""
    report = {}
    for split in ['train', 'val']:
        routes = [r for r in manifest['routes'] if r['split'] == split]
        observations = waypoints = 0
        for route in routes:
            points = np.asarray([x['xy'] for x in route['observations']], dtype=np.float32)
            indices = rdp3_indices(points)
            expected = points[indices]
            actual = np.asarray(route['waypoints'], dtype=np.float32)
            if actual.shape != expected.shape or not np.array_equal(actual, expected):
                raise ValueError('waypoint不是目前3m簡化版本：' + route['name'])
            if split == 'train' and route.get('train_waypoint_frame_indices') != indices:
                raise ValueError('Train waypoint索引與3m簡化不一致：' + route['name'])
            observations += len(points)
            waypoints += len(actual)
        report[split] = dict(routes=len(routes), observations=observations,
                             waypoints=waypoints, RDP3_matched=len(routes))
    return report


def release_manifest():
    """只讀取套件附帶且通過SHA256核對的目前資料清單。"""
    import gzip
    package = Path(__file__).resolve().parent
    source = package / 'assets/dataset_manifest.json.gz'
    summary = json.loads((package / 'assets/dataset_summary.json').read_text())
    if file_hash(source) != summary['manifest_SHA256']:
        raise ValueError('資料清單與目前發布版本不一致，請重新下載完整model_prediction')
    manifest = json.loads(gzip.decompress(source.read_bytes()))
    audit_reference_geometry(manifest)
    return manifest


def audit_release_cache(data_dir):
    """阻止訓練／測試誤用舊路線、未簡化waypoint或其他版本的快取。"""
    manifest = release_manifest()
    for split in ['train', 'val', 'test']:
        expected = {r['name']: r for r in manifest['routes'] if r['split'] == split}
        actual = torch.load(Path(data_dir) / (split + '.pt'), map_location='cpu')
        if len(actual) != len(expected) or {r['name'] for r in actual} != set(expected):
            raise ValueError('快取路徑清單不屬於目前v43版本，請使用新output重新建立：' + split)
        for route in actual:
            target = expected[route['name']]
            def check(field, value):
                actual_value = route.get(field)
                if isinstance(actual_value, torch.Tensor):
                    actual_value = actual_value.tolist()
                if actual_value != value:
                    raise ValueError('快取與目前資料清單不一致：%s / %s；請重新建立快取' %
                                     (route['name'], field))
            for field in ['known_start', 'waypoints', 'path_reference_points',
                          'train_waypoint_frame_indices', 'geometry_key']:
                check(field, target.get(field))
            observations = target['observations']
            check('frame_ids', [x['frame_id'] for x in observations])
            check('gt_xy', [x['xy'] for x in observations])
            mask = route.get('score_mask', torch.ones(len(observations), dtype=torch.bool))
            if mask.tolist() != target.get('score_mask', [True] * len(observations)):
                raise ValueError('快取評分範圍不一致：' + route['name'])
            paths = route['image_paths']
            if len(paths) != len(observations) or any(
                    Path(path).parts[-len(Path(item['image']).parts):] != Path(item['image']).parts
                    for path, item in zip(paths, observations)):
                raise ValueError('快取影像或順序不一致：' + route['name'])
    return audit_reference_geometry(manifest)
