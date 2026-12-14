"""Windows에서는 PyTorch 작업자 프로세스와 공유 메모리 매핑을 피한다."""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from itertools import islice
import sys
import tempfile

import numpy as np
from PIL import Image

import torch
from torch.utils.data import DataLoader


class ImageCache:
    """임시 파일에 RGB를 연속 저장해 Windows 커밋 메모리를 소진하지 않는다."""
    def __init__(self, paths, side, workers):
        def read(path):
            with Image.open(path) as image:
                size = image.size
                image.thumbnail((side, side), Image.Resampling.BILINEAR)
                return image.convert("RGB"), size

        self.file = tempfile.TemporaryFile()
        self.offsets = {}
        paths = iter(dict.fromkeys(paths))
        with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
            while chunk := list(islice(paths, 64)):
                for path, (rgb, size) in zip(chunk, pool.map(read, chunk)):
                    self.offsets[path] = (self.file.tell(), rgb.size, size)
                    self.file.write(rgb.tobytes())
        self.file.flush()
        self.data = np.memmap(self.file, mode="r", dtype=np.uint8)

    def __getitem__(self, path):
        offset, (w, h), size = self.offsets[path]
        pixels = self.data[offset:offset + w * h * 3].reshape(h, w, 3)
        return Image.fromarray(pixels), size


class TrainingLoader(DataLoader):
    def __init__(self, dataset, *, num_workers=0, **kwargs):
        self.threads = num_workers if sys.platform == "win32" else 0
        processes = 0 if self.threads else num_workers
        super().__init__(dataset, num_workers=processes,
                         persistent_workers=processes > 0, **kwargs)

    def _batch(self, indices):
        images, targets = self.collate_fn([self.dataset[i] for i in indices])
        if self.pin_memory:
            images = images.pin_memory()
            if torch.is_tensor(targets):
                targets = targets.pin_memory()
        return images, targets

    def __iter__(self):
        if not self.threads:
            yield from super().__iter__()
            return

        # 작업자 수만큼만 미리 준비하고, 샘플러가 정한 순서대로 반환한다.
        batches = iter(self.batch_sampler)
        with ThreadPoolExecutor(max_workers=self.threads) as pool:
            pending = deque(pool.submit(self._batch, ids) for ids in islice(batches, self.threads))
            while pending:
                batch = pending.popleft().result()
                ids = next(batches, None)
                if ids is not None:
                    pending.append(pool.submit(self._batch, ids))
                yield batch
