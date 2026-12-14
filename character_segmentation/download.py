"""공개 얼굴 데이터의 일부를 받아 일반 등급 얼굴 크롭과 라벨만 저장한다."""
import hashlib
import tempfile
import urllib.request

import pyarrow.parquet as pq
import pyarrow.compute as pc
import pyarrow as pa

from . import DATA

URL = ("https://huggingface.co/datasets/nikhilr01/danbooru-face-crops-128/resolve/"
       "9bb6f48b27c43f6e8224484bd54a073e308d8cde/data/")
SHARDS = {
    "train-00000-of-00030": "db50de4bba23239bc14e373be75903cbf8d2bb866065a830724cb7ef7634a24d",
    "train-00001-of-00030": "73bd624c318df9a088ed679c9ec436a8ba824896eb0d318215695a80c2584cd2",
    "validation-00000-of-00006": "a6d5d58c7288f42ccafc798009fbc2a1adf6c87da9517aab4681589538183d1b",
    "test-00000-of-00007": "b2731c8afc8a4531a60db3669ef2904fd164efd97a6b60009aa21ddeb741e99f",
}


def download():
    DATA.mkdir(exist_ok=True, parents=True)
    for key, digest in SHARDS.items():
        path = DATA / (key + ".parquet")
        if path.exists():
            continue
        with tempfile.TemporaryFile() as f:
            print(f"다운로드 {key}", flush=True)
            with urllib.request.urlopen(URL + key + ".parquet", timeout=120) as response:
                while chunk := response.read(1024*1024):
                    f.write(chunk)
            f.seek(0)
            if hashlib.file_digest(f, "sha256").hexdigest() != digest:
                raise ValueError(f"SHA-256 불일치: {key}")
            f.seek(0)
            parquet = pq.ParquetFile(f)
            cols = ["rating", "image", "parse", "landmarks", "post_id", "md5"]
            tmp = path.with_suffix(".part")
            count = 0
            schema = parquet.schema_arrow
            with pq.ParquetWriter(tmp, pa.schema([schema.field(name) for name in cols])) as writer:
                for batch in parquet.iter_batches(batch_size=128, columns=cols):
                    safe = batch.filter(pc.equal(batch.column("rating"), "g"))
                    if len(safe):
                        writer.write_batch(safe)
                        count += len(safe)
            if not count:
                raise ValueError("일반 등급 데이터가 없습니다.")
            tmp.replace(path)
            print(key, count, flush=True)


if __name__ == "__main__":
    download()
