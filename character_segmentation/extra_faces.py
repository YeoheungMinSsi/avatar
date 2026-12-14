"""고정된 추가 학습 묶음에서 중복과 부적합한 태그를 거른 후 얼굴과 머리 패치만 저장한다."""
import argparse
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import tempfile
import urllib.request

import numpy as np

from . import DATA
from .prepare_dataset import SIZE, aligned_sample
from .shark_data import EXCLUDE

EXTRA_SHARDS = {
    2: "8efb14882a0c747ff55886d7e5d95a9054bf16d0d90b345ede44a4ee63a80870",
    3: "b75444355825e0bcfa8ca213e36b6a7f93f1a42397f5a56d3f12d5570881610d",
    4: "eda1c95c4ea0ea4136c890fde418cab1e5c52d0ed3d1217a8c8fe7e04139f268",
    5: "b26c769eb03a4c4f296f7c6670428c3eed84a2d44473effc100b1696265b14d2",
}

EYE_SHARDS = {
    6: "901126ac33aa6d2d71d668d25dfe70a048136bdd69690c9948e3480e58f4d7b5",
    7: "8e219c66128be993bf0a20a2c2b059f9c57d26f38a3bff22937f248b6ba88741",
    8: "e265d11c015d71b1a8e0fea8466fc501bb321a7cae40f003adcb080dbb50ed02",
    9: "fd7274e7d30fe7358a71cede9686d6f01e756885371a995f2f2f5ab86d92f729",
    10: "01e88e260b657d272d274e72f102dfc779161d8739d6a7634578847f3c39cc90",
    11: "c5fd47fef4915109378ec1df1030d78ca002ff3b2583510f28943ad586323f75",
}


def eligible(rating, tags):
    words = set((tags or "").lower().split())
    return (rating == "g" and "solo" in words and not {"sharp_teeth", "shark_teeth"} & words
            and not any(fragment in word for word in words for fragment in EXCLUDE))


def pixel_key(sample):
    return hashlib.sha256(sample[..., :3].tobytes()).digest()


def prepare(eyes=False):
    import pyarrow as pa
    import pyarrow.parquet as pq
    from .download import SHARDS, URL

    seen = set()
    for name in SHARDS:
        table = pq.ParquetFile(DATA / (name + ".parquet")).read(columns=["md5"], use_threads=False)
        seen.update(table["md5"].to_pylist())
    pixels = set()
    if eyes:
        # 앞 묶음은 원본 MD5 목록 대신 정렬된 얼굴만 보존했다.
        previous = np.memmap(DATA/"extra"/"face.bin", dtype=np.uint8, mode="r").reshape(-1, SIZE, SIZE, 4)
        pixels.update(pixel_key(sample) for sample in previous)
    dest = DATA / ("extra_eyes" if eyes else "extra")
    if dest.exists():
        raise FileExistsError(f"이미 추가 데이터가 있습니다. {dest}")
    sources = {}
    counts = {"face": 0} if eyes else {"face": 0, "head": 0}
    with tempfile.TemporaryDirectory(dir=DATA) as tmp:
        folder = Path(tmp) / "extra"
        folder.mkdir()
        with ExitStack() as files:
            streams = {task: files.enter_context((folder/f"{task}.bin").open("wb")) for task in counts}
            for index, digest in (EYE_SHARDS if eyes else EXTRA_SHARDS).items():
                name = f"train-{index:05}-of-00030.parquet"
                with urllib.request.urlopen(URL + name, timeout=120) as response:
                    raw = response.read()
                sources[name] = hashlib.sha256(raw).hexdigest()
                if sources[name] != digest:
                    raise ValueError(f"SHA-256 불일치: {name}")
                parquet = pq.ParquetFile(pa.BufferReader(raw))
                cols = ["rating", "tag_string_general", "md5", "landmarks", "image", "parse"]
                for batch in parquet.iter_batches(batch_size=64, columns=cols, use_threads=False):
                    for i, (rating, tags, md5) in enumerate(zip(*(batch.column(k).to_pylist() for k in range(3)))):
                        if not md5 or md5 in seen or not eligible(rating, tags):
                            continue
                        seen.add(md5)
                        row = batch.slice(i, 1).to_pylist()[0]
                        for task, stream in streams.items():
                            sample = aligned_sample(row, task)
                            if sample is not None:
                                if eyes:
                                    key = pixel_key(sample)
                                    if key in pixels:
                                        continue
                                    pixels.add(key)
                                stream.write(sample.tobytes())
                                counts[task] += 1
                print(name, counts, flush=True)
                del parquet, raw
        if not min(counts.values()):
            raise ValueError("추가 자료가 없습니다.")
        metadata = dict(url=URL, sha256=sources, counts=counts)
        (folder/"manifest.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        folder.rename(dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eyes", action="store_true", help="기본 추가 묶음 다음의 얼굴 학습 자료를 준비")
    prepare(parser.parse_args().eyes)
