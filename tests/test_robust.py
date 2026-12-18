"""이상한 이미지가 와도 예외 없이 안내 문구로 끝나는지."""
import cv2
import numpy as np
import pytest

from zonebot.service import analyze, decode, image_size


def _png(a):
    return cv2.imencode(".png", a)[1].tobytes()


@pytest.mark.parametrize("data", [
    b"", b"not an image", b"\x89PNG\r\n\x1a\n" + b"x" * 500, b"GIF89a" + b"\0" * 50,
    _png(np.zeros((1, 1, 3), np.uint8)), _png(np.zeros((10, 10, 3), np.uint8)),
    _png(np.zeros((3, 2000, 3), np.uint8)), _png(np.zeros((1080, 1920, 3), np.uint8)),
    _png(np.random.default_rng(0).integers(0, 255, (720, 1280, 3), np.uint8)),
    _png(np.zeros((720, 1280), np.uint8)), _png(np.zeros((720, 1280, 4), np.uint8)),
])
def test_bad_images_give_message(data):
    res = analyze(data, None)
    assert res.detection.map_key is None and res.text.startswith("⚠️")


@pytest.mark.parametrize("ext", [".png", ".jpg", ".webp", ".bmp"])
def test_image_size_header(ext):
    b = cv2.imencode(ext, np.full((123, 321, 3), 80, np.uint8))[1].tobytes()
    assert image_size(b)[1:] == (321, 123)


def test_huge_images_guarded():
    big = np.full((4320, 7680, 3), 90, np.uint8)
    img, why = decode(cv2.imencode(".png", big)[1].tobytes())
    assert img is None and "너무 큽니다" in why                # 8K PNG 는 풀기 전에 거절
    img, _ = decode(cv2.imencode(".jpg", big)[1].tobytes())
    assert img is not None and max(img.shape) <= 1920        # 8K JPEG 는 줄여서 풂
