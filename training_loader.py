"""Windows에서는 PyTorch 작업자 프로세스와 공유 메모리 매핑을 피한다."""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from itertools import islice
import sys

import torch
from torch.utils.data import DataLoader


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
