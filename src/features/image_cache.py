"""按解码字节数限制原图的 LRU 缓存。"""
from collections import OrderedDict


class ImageCache:
    def __init__(self, read, max_bytes=256 * 1024**2):
        self._read = read
        self._limit = max_bytes
        self._images = OrderedDict()
        self._bytes = 0

    def __call__(self, path):
        if path in self._images:
            self._images.move_to_end(path)
            return self._images[path]
        image = self._read(path)
        if image.nbytes > self._limit:
            return image
        while self._bytes + image.nbytes > self._limit:
            _, old = self._images.popitem(last=False)
            self._bytes -= old.nbytes
        self._images[path] = image
        self._bytes += image.nbytes
        return image
