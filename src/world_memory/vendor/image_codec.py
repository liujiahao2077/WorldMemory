"""XPolicyLab RGB image-bit decoder (Apache-2.0).

Source: https://github.com/XPolicyLab/XPolicyLab/blob/main/XPolicyLab/utils/process_data.py
Adapted for RGB decoding.
"""

import cv2
import numpy as np

_RGB_MARKER_PAYLOAD = b"XPL-RGB1"

_JPEG_PAD = 0xFF
_JPEG_STUFF = 0x00
_JPEG_TEM = 0x01
_JPEG_RST_FIRST = 0xD0
_JPEG_RST_LAST = 0xD7
_JPEG_SOI = 0xD8
_JPEG_EOI = 0xD9
_JPEG_SOS = 0xDA
_JPEG_APP0 = 0xE0
_JPEG_COM = 0xFE

_COM_SEGMENT_LENGTH_BYTES = 2
_RGB_MARKER_SEGMENT_LENGTH = len(_RGB_MARKER_PAYLOAD) + _COM_SEGMENT_LENGTH_BYTES


def _normalize_image_buffer(image_bit):
    """Reduce any container holding one encoded buffer to bytes or a contiguous
    uint8 array, so the decode and encode paths agree on what they are looking
    at."""
    if isinstance(image_bit, np.ndarray) and image_bit.dtype.kind in {"S", "U"}:
        image_bit = image_bit.item() if image_bit.ndim == 0 else image_bit.tobytes()

    if isinstance(image_bit, str):
        image_bit = image_bit.encode("utf-8")
    elif isinstance(image_bit, memoryview):
        image_bit = image_bit.tobytes()

    if isinstance(image_bit, (bytes, bytearray)):
        # Fixed-width HDF5 byte columns pad the tail with NUL. Stripping is safe
        # for what is actually stored: a JPEG ends with FF D9 and a PNG with the
        # fixed IEND CRC, so neither can end in NUL. A RIFF container such as
        # WebP pads itself to an even length with NUL and would be damaged.
        image_bit = image_bit.rstrip(b"\0")
    elif isinstance(image_bit, np.ndarray):
        image_bit = np.ascontiguousarray(image_bit)

    return image_bit


def _byte_view(image_bit) -> memoryview:
    """A flat, byte-addressable view of one normalized buffer, without copying."""
    if isinstance(image_bit, (bytes, bytearray, memoryview)):
        return memoryview(image_bit).cast("B")

    array = np.ascontiguousarray(image_bit)

    if array.dtype != np.uint8:
        return memoryview(array.tobytes())

    return memoryview(array.reshape(-1))


def _has_rgb_marker(image_bit) -> bool:
    """
    Whether a buffer is a standard RGB JPEG stamped by `encode_image_bit`.

    The header segments are walked rather than probing a fixed offset, so the
    marker is still found if another tool inserted a segment of its own ahead of
    it. Walking stops at SOS, which bounds the work to the header and keeps the
    entropy-coded payload — the bulk of a frame — untouched.
    """
    view = _byte_view(_normalize_image_buffer(image_bit))
    size = len(view)

    if size < 4 or view[0] != _JPEG_PAD or view[1] != _JPEG_SOI:
        return False

    offset = 2

    while offset + 4 <= size:
        if view[offset] != _JPEG_PAD:
            return False

        marker = view[offset + 1]

        if marker == _JPEG_PAD:  # fill byte ahead of the real marker
            offset += 1
            continue

        if marker == _JPEG_STUFF:  # only valid inside entropy-coded data
            return False

        if marker in (_JPEG_TEM, _JPEG_SOI, _JPEG_EOI) or (
            _JPEG_RST_FIRST <= marker <= _JPEG_RST_LAST
        ):
            offset += 2
            continue

        if marker == _JPEG_SOS:  # entropy-coded data starts; no header left
            return False

        length = (view[offset + 2] << 8) | view[offset + 3]

        if length < _COM_SEGMENT_LENGTH_BYTES:
            return False

        if marker == _JPEG_COM and length == _RGB_MARKER_SEGMENT_LENGTH:
            payload = view[offset + 4 : offset + 2 + length]
            if bytes(payload) == _RGB_MARKER_PAYLOAD:
                return True

        offset += 2 + length

    return False


def _insert_rgb_marker(jpeg_bytes: bytes) -> bytes:
    """
    Stamp a JPEG COM segment marking the stream as standard RGB.

    The segment goes after the JFIF APP0 rather than straight after SOI: JFIF
    requires APP0 to follow SOI immediately, and a hand-written parser that
    relies on that layout would otherwise trip over the marker.
    """
    segment = (
        bytes([_JPEG_PAD, _JPEG_COM])
        + _RGB_MARKER_SEGMENT_LENGTH.to_bytes(2, "big")
        + _RGB_MARKER_PAYLOAD
    )

    offset = 2

    if len(jpeg_bytes) >= 6 and jpeg_bytes[2:4] == bytes([_JPEG_PAD, _JPEG_APP0]):
        app0_end = 4 + int.from_bytes(jpeg_bytes[4:6], "big")
        if app0_end <= len(jpeg_bytes):
            offset = app0_end

    return jpeg_bytes[:offset] + segment + jpeg_bytes[offset:]


def _decode_single_image_bit(image_bit):
    """Decode one encoded image buffer into an HWC uint8 RGB array."""
    image_bit = _normalize_image_buffer(image_bit)

    image = cv2.imdecode(np.frombuffer(image_bit, np.uint8), cv2.IMREAD_COLOR)

    if image is None:
        raise ValueError(
            f"Failed to decode image bits (type={type(image_bit).__name__}, "
            f"size={getattr(image_bit, 'size', len(image_bit) if hasattr(image_bit, '__len__') else '?')})."
        )

    # cv2.imdecode returns BGR for a conforming JPEG. A marked buffer is one, so
    # it needs the swap; a legacy buffer stores reversed channels that imdecode
    # has already reversed back, so swapping it is what would break the order.
    # Either way the caller gets RGB, which is why no caller ever swaps.
    if _has_rgb_marker(image_bit):
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    return image


def _decode_image_bit_sequence(image_bits):
    frames = []

    for index, image_bit in enumerate(image_bits):
        try:
            frames.append(decode_image_bit(image_bit))
        except ValueError as exc:
            raise ValueError(f"Frame {index}: {exc}") from exc

    if not frames:
        return np.zeros((0,), dtype=np.uint8)

    return np.stack(frames, axis=0)


def decode_image_bit(image_bits):
    """
    Decode encoded image bit stream(s) into uint8 RGB image array(s).

    The output is RGB for both stored byte formats — the legacy
    channel-reversed streams and the standard RGB JPEGs written by
    `encode_image_bit` — because this function reads the marker that tells them
    apart and swaps only where a swap is owed. Never add a COLOR_BGR2RGB after
    this function to "correct" the output: the decoded pixels are
    indistinguishable to the eye — only the marker in the encoded buffer tells
    the formats apart — so a caller-side swap is right on at most one of them
    and silently wrong on the other. This
    is also why hand-rolled decoding is unsupported, PIL included: PIL reads the
    standard format correctly and the legacy format reversed.

    Deliberately converting the RGB result to BGR is a different thing and is
    allowed where a checkpoint was trained on BGR data; that must be an opt-in
    documented in the adapter (see Dexora_1B's `input_color_order`), never a
    silent fix applied at the decode site.

    The marker is a JPEG COM segment, so the guarantee above covers the JPEG
    buffers this corpus stores. A buffer in any other container has no marker to
    read and is treated as legacy, which is correct for the legacy producers but
    means a conforming non-JPEG buffer decodes channel-reversed. Store JPEG,
    which is all `encode_image_bit` writes.

    Values that are already decoded are returned unchanged, so this function is
    safe to call on an observation or trajectory field without knowing whether
    the producer encoded it.

    Dispatch is on dtype first, then ndim:
        - bytes / bytearray / memoryview / str  -> one encoded buffer
        - ndarray of dtype kind 'S', 'U', 'O'   -> sequence of encoded buffers,
                                                   or one buffer when 0-d
        - uint8 ndarray, ndim == 1              -> one encoded buffer
        - uint8 ndarray, ndim == 2              -> (T, N) stack of encoded buffers
        - uint8 ndarray, ndim >= 3              -> already decoded, returned as is
        - ndarray of any other dtype            -> already decoded, returned as is
        - list / tuple                          -> element-wise, stacked on axis 0

    Grayscale (H, W) uint8 images are not supported: a 2-D uint8 array is always
    read as a stack of encoded buffers.

    Raises:
        ValueError: if any buffer fails to decode.
    """
    if isinstance(image_bits, (bytes, bytearray, memoryview, str)):
        return _decode_single_image_bit(image_bits)

    if isinstance(image_bits, np.ndarray):
        if image_bits.dtype.kind in {"S", "U", "O"}:
            if image_bits.ndim == 0:
                return _decode_single_image_bit(image_bits.item())
            return _decode_image_bit_sequence(image_bits)

        if image_bits.dtype == np.uint8:
            if image_bits.ndim == 1:
                return _decode_single_image_bit(image_bits)
            if image_bits.ndim == 2:
                return _decode_image_bit_sequence(image_bits)

        return image_bits

    if isinstance(image_bits, (list, tuple)):
        return _decode_image_bit_sequence(image_bits)

    return _decode_single_image_bit(image_bits)
