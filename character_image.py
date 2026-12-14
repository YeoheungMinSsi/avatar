"""앱과 캐릭터 검출·랜드마크·분할에서 같은 방향과 투명도로 이미지를 읽는다."""
from pathlib import Path

from PIL import Image, ImageOps

try:
    from pillow_heif import register_heif_opener
except (ImportError, OSError):
    register_heif_opener = None
else:
    register_heif_opener()


HEIF_SUFFIXES = (".heic", ".heif", ".heics", ".heifs", ".hif")
IMAGE_SUFFIXES = (
    ".jpg", ".jpeg", ".jpe", ".jfif", ".png", ".apng", ".webp", ".gif",
    ".bmp", ".tif", ".tiff", ".avif", ".avifs", ".jp2", ".j2k", ".ico", ".tga",
    *HEIF_SUFFIXES,
)
IMAGE_FILETYPES = (
    ("이미지", tuple("*" + ext for suffix in IMAGE_SUFFIXES for ext in (suffix, suffix.upper()))),
    ("모든 파일", "*"),
)


def open_rgba(path):
    """파일 내용으로 형식을 판별하고 애니메이션은 첫 화면만 읽는다."""
    path = Path(path)
    try:
        with Image.open(path) as source:
            return ImageOps.exif_transpose(source).convert("RGBA")
    except (FileNotFoundError, PermissionError, IsADirectoryError):
        raise
    except Image.DecompressionBombError as exc:
        raise OSError(f"이미지가 너무 큽니다. 해상도를 줄여 다시 선택하세요. ({path.name})") from exc
    except (OSError, ValueError, SyntaxError) as exc:
        if path.suffix.lower() in HEIF_SUFFIXES and register_heif_opener is None:
            raise OSError("HEIC·HEIF 파일을 열려면 가상환경에서 python -m pip install pillow-heif 를 실행하세요.") from exc
        raise OSError(f"이미지를 읽을 수 없습니다. 파일이 손상됐거나 지원하지 않는 형식입니다. ({path.name})") from exc


def on_gray(original):
    """투명 영역을 모델과 수동 선택 미리보기에서 같은 회색으로 표시한다."""
    rgb = Image.new("RGB", original.size, (114, 114, 114))
    rgb.paste(original, mask=original.getchannel("A"))
    return rgb


def open_rgb(path):
    return on_gray(open_rgba(path))
