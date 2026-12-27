"""Native Serum 2 `.SerumPreset` <-> JUCE VST3 `raw_state` codec.

Serum 2 stores both `.SerumPreset` files and its VST3 `<IComponent>` processor
state inside identical `XferJson` + Zstandard-compressed CBOR containers:
  - Container: `b"XferJson\\x00" + uint64_le(json_len) + header_json + uint32_le(decomp_len) + uint32_le(2) + zstd_frame`
  - Hash: `header_json["hash"] = md5(zstd_frame).hexdigest()`
  - Difference: `<IComponent>` CBOR map includes the `"component": "processor"` key,
    while `.SerumPreset` uses `"fileType": "SerumPreset"` and preset metadata keys.
  - JUCE VST3 `raw_state`: `b"VC2!" + uint32_le(len(xml)) + xml + b"\\x00"`, where
    `<IComponent>` and `<IEditController>` use JUCE `MemoryBlock::toBase64Encoding()`.
"""

from __future__ import annotations

import hashlib
import json
import struct
import xml.etree.ElementTree as ET
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

JUCE_B64_ALPHABET = ".ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+"
_JUCE_B64_INV = {ch: idx for idx, ch in enumerate(JUCE_B64_ALPHABET)}
_JUCE_B64_ENC_LUT = np.frombuffer(JUCE_B64_ALPHABET.encode("ascii"), dtype=np.uint8)
_JUCE_B64_DEC_LUT = np.full(256, 255, dtype=np.uint8)
for _idx, _ch in enumerate(JUCE_B64_ALPHABET):
    _JUCE_B64_DEC_LUT[ord(_ch)] = _idx

# Top-level CBOR module key groups verified in native Serum 2 `.SerumPreset` files.
PRESET_MODULE_GROUPS: dict[str, tuple[str, ...]] = {
    "oscillators": (
        "Oscillator0",
        "Oscillator1",
        "Oscillator2",
        "Oscillator3",
        "Oscillator4",
        "Osc",
        "WTOsc",
        "SpectralOsc",
        "GranularOsc",
        "MultiSampleOsc",
    ),
    "filters": (
        "VoiceFilter0",
        "VoiceFilter1",
        "Filter",
    ),
    "fx": (
        "FXRack0",
        "FXRack1",
        "FXRack2",
    ),
    "lfos": tuple(f"LFO{i}" for i in range(10)),
    "envelopes": tuple(f"Env{i}" for i in range(4)),
    "macros": tuple(f"Macro{i}" for i in range(8)),
}


def juce_b64_encode(data: bytes) -> str:
    """Encode raw bytes using JUCE `MemoryBlock::toBase64Encoding()` (vectorized)."""
    n = len(data)
    if n == 0:
        return "0."

    full_groups, rem = divmod(n, 3)
    parts: list[bytes] = []
    if full_groups > 0:
        triples = np.frombuffer(data, dtype=np.uint8, count=full_groups * 3).reshape(
            full_groups, 3
        )
        b0 = triples[:, 0].astype(np.uint32)
        b1 = triples[:, 1].astype(np.uint32)
        b2 = triples[:, 2].astype(np.uint32)
        vals = b0 | (b1 << 8) | (b2 << 16)
        idx = np.empty((full_groups, 4), dtype=np.uint8)
        idx[:, 0] = (vals & 63).astype(np.uint8)
        idx[:, 1] = ((vals >> 6) & 63).astype(np.uint8)
        idx[:, 2] = ((vals >> 12) & 63).astype(np.uint8)
        idx[:, 3] = ((vals >> 18) & 63).astype(np.uint8)
        parts.append(_JUCE_B64_ENC_LUT[idx].tobytes())

    if rem > 0:
        tail = data[full_groups * 3 :]
        val = int.from_bytes(tail, "little")
        num_chars = (rem * 8 + 5) // 6
        parts.append(
            "".join(JUCE_B64_ALPHABET[(val >> (6 * k)) & 63] for k in range(num_chars)).encode(
                "ascii"
            )
        )

    return f"{n}." + b"".join(parts).decode("ascii")


def juce_b64_decode(text: str) -> bytes:
    """Decode JUCE `MemoryBlock::toBase64Encoding()` back to raw bytes (vectorized)."""
    size_str, body = text.strip().split(".", 1)
    size = int(size_str)
    if size == 0:
        return b""

    raw_ascii = np.frombuffer(body.encode("ascii"), dtype=np.uint8)
    vals6 = _JUCE_B64_DEC_LUT[raw_ascii]
    if np.any(vals6 == 255):
        bad = int(raw_ascii[int(np.flatnonzero(vals6 == 255)[0])])
        raise KeyError(chr(bad))

    n_chars = int(vals6.size)
    padded_len = ((n_chars + 3) // 4) * 4
    if padded_len != n_chars:
        padded = np.zeros(padded_len, dtype=np.uint8)
        padded[:n_chars] = vals6
    else:
        padded = vals6

    quads = padded.reshape(-1, 4).astype(np.uint32)
    packed = quads[:, 0] | (quads[:, 1] << 6) | (quads[:, 2] << 12) | (quads[:, 3] << 18)
    out = np.empty((packed.shape[0], 3), dtype=np.uint8)
    out[:, 0] = (packed & 0xFF).astype(np.uint8)
    out[:, 1] = ((packed >> 8) & 0xFF).astype(np.uint8)
    out[:, 2] = ((packed >> 16) & 0xFF).astype(np.uint8)
    return out.tobytes()[:size]


def read_xfer_json_header(path: Path | str) -> dict[str, Any] | None:
    """Read only the uncompressed `XferJson` JSON header from a `.SerumPreset` file."""
    try:
        with Path(path).open("rb") as fh:
            prefix = fh.read(17)
            if len(prefix) < 17 or not prefix.startswith(b"XferJson\x00"):
                return None
            json_len = struct.unpack_from("<Q", prefix, 9)[0]
            if json_len > 2_000_000:
                return None
            hdr_bytes = fh.read(json_len)
        parsed = json.loads(hdr_bytes.decode("utf-8", errors="replace"))
        return parsed if isinstance(parsed, dict) else None
    except Exception:
        return None


def _get_zstd() -> Any:
    try:
        import zstandard as zstd
    except ImportError as exc:
        raise ImportError(
            "zstandard is required to load/export native Serum 2 .SerumPreset files. "
            "Install it with: pip install zstandard"
        ) from exc
    return zstd


def parse_xfer_json(raw: bytes) -> tuple[dict[str, Any], bytes, bytes, bytes]:
    """Parse an `XferJson` container into `(header_dict, rest_bytes, zstd_frame, cbor_bytes)`."""
    if not raw.startswith(b"XferJson\x00"):
        raise ValueError(f"Not a Serum 2 XferJson container (head={raw[:16]!r}).")
    json_len = struct.unpack_from("<Q", raw, 9)[0]
    hdr_end = 17 + json_len
    hdr = json.loads(raw[17:hdr_end].decode("utf-8"))
    rest = raw[hdr_end:]
    if len(rest) < 8:
        raise ValueError("Truncated XferJson payload header.")
    _decomp_size, comp_type = struct.unpack_from("<II", rest, 0)
    if comp_type != 2:
        raise ValueError(f"Unsupported Serum 2 compression type: {comp_type} (expected 2/zstd).")
    zstd_frame = rest[8:]
    zstd = _get_zstd()
    cbor_bytes = zstd.ZstdDecompressor().decompress(zstd_frame)
    return hdr, rest, zstd_frame, cbor_bytes


def build_xfer_json(hdr: dict[str, Any], cbor_bytes: bytes) -> bytes:
    """Compress `cbor_bytes` with Zstd, update `hdr['hash']`, and wrap in `XferJson`."""
    zstd = _get_zstd()
    zstd_frame = zstd.ZstdCompressor().compress(cbor_bytes)
    rest = struct.pack("<II", len(cbor_bytes), 2) + zstd_frame
    out_hdr = dict(hdr)
    out_hdr["hash"] = hashlib.md5(zstd_frame).hexdigest()
    jb = json.dumps(out_hdr, separators=(",", ":")).encode("utf-8")
    return b"XferJson\x00" + struct.pack("<Q", len(jb)) + jb + rest


def _cbor_skip(buf: bytes, pos: int) -> int:
    """Advance `pos` past one CBOR data item without allocating Python objects."""
    ib = buf[pos]
    pos += 1
    major = ib >> 5
    ai = ib & 31

    def _read_arg(a: int, p: int) -> tuple[int, int]:
        if a < 24:
            return a, p
        if a == 24:
            return buf[p], p + 1
        if a == 25:
            return struct.unpack_from(">H", buf, p)[0], p + 2
        if a == 26:
            return struct.unpack_from(">I", buf, p)[0], p + 4
        if a == 27:
            return struct.unpack_from(">Q", buf, p)[0], p + 8
        raise ValueError(f"Unsupported CBOR additional info: {a}")

    if major in (0, 1):
        _, pos = _read_arg(ai, pos)
        return pos
    if major in (2, 3):
        ln, pos = _read_arg(ai, pos)
        return pos + ln
    if major == 4:
        ln, pos = _read_arg(ai, pos)
        for _ in range(ln):
            pos = _cbor_skip(buf, pos)
        return pos
    if major == 5:
        ln, pos = _read_arg(ai, pos)
        for _ in range(ln):
            pos = _cbor_skip(buf, pos)
            pos = _cbor_skip(buf, pos)
        return pos
    if major == 6:
        _, pos = _read_arg(ai, pos)
        return _cbor_skip(buf, pos)
    if major == 7:
        if ai < 24:
            return pos
        if ai == 24:
            return pos + 1
        if ai == 25:
            return pos + 2
        if ai == 26:
            return pos + 4
        if ai == 27:
            return pos + 8
        raise ValueError(f"Unsupported CBOR simple/float ai: {ai}")
    raise ValueError(f"Unknown CBOR major type: {major}")


def _cbor_read_text(buf: bytes, pos: int) -> tuple[str, int]:
    ib = buf[pos]
    if (ib >> 5) != 3:
        raise ValueError(f"Expected CBOR text string key at offset {pos}, got 0x{ib:02x}")
    pos += 1
    ai = ib & 31
    if ai < 24:
        ln = ai
    elif ai == 24:
        ln, pos = buf[pos], pos + 1
    elif ai == 25:
        ln, pos = struct.unpack_from(">H", buf, pos)[0], pos + 2
    else:
        raise ValueError(f"Unsupported CBOR string length ai={ai}")
    return buf[pos : pos + ln].decode("utf-8", errors="replace"), pos + ln


def _cbor_encode_text(text: str) -> bytes:
    raw = text.encode("utf-8")
    n = len(raw)
    if n < 24:
        return bytes([0x60 | n]) + raw
    if n < 256:
        return bytes([0x78, n]) + raw
    return b"\x79" + struct.pack(">H", n) + raw


def parse_cbor_top_level_spans(buf: bytes) -> dict[str, tuple[int, int]]:
    """Parse a top-level CBOR map into `{key: (entry_start, entry_end)}` raw byte spans."""
    ib = buf[0]
    if (ib >> 5) != 5:
        raise ValueError(f"Expected CBOR map, got 0x{ib:02x}")
    ai = ib & 31
    if ai < 24:
        count, pos = ai, 1
    elif ai == 24:
        count, pos = buf[1], 2
    elif ai == 25:
        count, pos = struct.unpack_from(">H", buf, 1)[0], 3
    else:
        raise ValueError(f"Unsupported CBOR map length ai={ai}")

    spans: dict[str, tuple[int, int]] = {}
    for _ in range(count):
        entry_start = pos
        key, pos = _cbor_read_text(buf, pos)
        pos = _cbor_skip(buf, pos)
        spans[key] = (entry_start, pos)
    return spans


def rebuild_cbor_map(raw_entries: list[bytes]) -> bytes:
    """Reassemble raw CBOR key+value byte slices into a valid CBOR map."""
    n = len(raw_entries)
    if n < 24:
        hdr = bytes([0xA0 | n])
    elif n < 256:
        hdr = bytes([0xB8, n])
    else:
        hdr = b"\xb9" + struct.pack(">H", n)
    return hdr + b"".join(raw_entries)


def extract_icomponent_from_raw_state(raw_state: bytes) -> bytes:
    """Extract and decode `<IComponent>` bytes from a JUCE `VC2!` `raw_state` blob."""
    if not raw_state.startswith(b"VC2!"):
        raise ValueError(f"Unexpected JUCE raw_state magic: {raw_state[:8]!r}")
    xml_bytes = raw_state[8:].rstrip(b"\x00")
    root = ET.fromstring(xml_bytes)
    ic_el = root.find("IComponent")
    if ic_el is None or not ic_el.text:
        raise ValueError("Missing <IComponent> element in VST3 raw_state XML.")
    return juce_b64_decode(ic_el.text)


def splice_icomponent_into_raw_state(template_raw_state: bytes, new_icomponent: bytes) -> bytes:
    """Replace only the `<IComponent>` payload inside a JUCE `VC2!` `raw_state` blob."""
    if not template_raw_state.startswith(b"VC2!"):
        raise ValueError("Template raw_state does not start with VC2! header.")
    xml = template_raw_state[8:].rstrip(b"\x00")
    start_tag = b"<IComponent>"
    end_tag = b"</IComponent>"
    a = xml.index(start_tag) + len(start_tag)
    b = xml.index(end_tag)
    encoded = juce_b64_encode(new_icomponent).encode("ascii")
    new_xml = xml[:a] + encoded + xml[b:]
    return b"VC2!" + struct.pack("<I", len(new_xml)) + new_xml + b"\x00"


def serumpreset_to_raw_state(preset_bytes: bytes, template_raw_state: bytes) -> bytes:
    """Convert a `.SerumPreset` file's bytes into a Serum 2 JUCE `raw_state` blob.

    Merges `<IComponent>`'s required processor metadata key (`"component"`) with
    all synth/wavetable/FX/modulation keys from the `.SerumPreset` CBOR payload.
    """
    ic_template = extract_icomponent_from_raw_state(template_raw_state)
    ic_hdr, _, _, ic_cbor = parse_xfer_json(ic_template)
    sp_hdr, _, _, sp_cbor = parse_xfer_json(preset_bytes)

    ic_spans = parse_cbor_top_level_spans(ic_cbor)
    sp_spans = parse_cbor_top_level_spans(sp_cbor)

    merged_entries: list[bytes] = []
    for key in sorted(set(ic_spans) | set(sp_spans)):
        if key in sp_spans:
            s, e = sp_spans[key]
            merged_entries.append(sp_cbor[s:e])
        else:
            s, e = ic_spans[key]
            merged_entries.append(ic_cbor[s:e])

    merged_cbor = rebuild_cbor_map(merged_entries)
    out_hdr = dict(ic_hdr)
    if "version" in sp_hdr:
        out_hdr["version"] = sp_hdr["version"]
    if "productVersion" in sp_hdr:
        out_hdr["productVersion"] = sp_hdr["productVersion"]

    new_ic = build_xfer_json(out_hdr, merged_cbor)
    return splice_icomponent_into_raw_state(template_raw_state, new_ic)


def raw_state_to_serumpreset(
    raw_state: bytes,
    preset_name: str = "Predicted Bass",
    author: str = "Serum Inverse Synth",
    description: str = "Generated by Serum Inverse Synth",
) -> bytes:
    """Convert Serum 2's current JUCE `raw_state` into a DAW-loadable `.SerumPreset` file."""
    ic_raw = extract_icomponent_from_raw_state(raw_state)
    ic_hdr, _, _, ic_cbor = parse_xfer_json(ic_raw)
    ic_spans = parse_cbor_top_level_spans(ic_cbor)

    # Swap processor-only `"component"` key for `.SerumPreset` metadata keys
    overrides: dict[str, bytes] = {
        "fileType": _cbor_encode_text("fileType") + _cbor_encode_text("SerumPreset"),
        "presetName": _cbor_encode_text("presetName") + _cbor_encode_text(preset_name),
        "presetAuthor": _cbor_encode_text("presetAuthor") + _cbor_encode_text(author),
        "presetDescription": _cbor_encode_text("presetDescription") + _cbor_encode_text(description),
    }

    entries: list[bytes] = []
    all_keys = sorted((set(ic_spans) - {"component"}) | set(overrides))
    for key in all_keys:
        if key in overrides:
            entries.append(overrides[key])
        else:
            s, e = ic_spans[key]
            entries.append(ic_cbor[s:e])

    preset_cbor = rebuild_cbor_map(entries)
    preset_hdr: dict[str, Any] = {
        "fileType": "SerumPreset",
        "hash": "",
        "presetAuthor": author,
        "presetDescription": description,
        "presetName": preset_name,
        "product": ic_hdr.get("product", "Serum2"),
        "productVersion": ic_hdr.get("productVersion", "2.0.20"),
        "tags": ["Bass", "InverseSynth"],
        "url": ic_hdr.get("url", "https://xferrecords.com/"),
        "vendor": ic_hdr.get("vendor", "Xfer Records"),
        "version": ic_hdr.get("version", 7.0),
    }
    return build_xfer_json(preset_hdr, preset_cbor)


def crossover_serumpresets(
    base_preset_bytes: bytes,
    donor_preset_bytes: bytes,
    module_groups: Sequence[str],
    preset_name: str = "Hybrid Bass",
    author: str = "song2serum Hybridizer",
    description: str = "CBOR module hybrid generated by song2serum",
) -> bytes:
    """Splice selected CBOR module groups from `donor_preset_bytes` into `base_preset_bytes`.

    Copies raw CBOR key+value byte slices without re-encoding nested synth/wavetable data,
    rebuilds the top-level CBOR map, recompresses with Zstd, and updates the `XferJson`
    MD5 hash and metadata fields.
    """
    swap_keys: set[str] = set()
    for group in module_groups:
        key_group = PRESET_MODULE_GROUPS.get(group)
        if key_group is None:
            valid = ", ".join(sorted(PRESET_MODULE_GROUPS))
            raise ValueError(f"Unknown preset module group '{group}'. Expected one of: {valid}")
        swap_keys.update(key_group)

    base_hdr, _, _, base_cbor = parse_xfer_json(base_preset_bytes)
    _donor_hdr, _, _, donor_cbor = parse_xfer_json(donor_preset_bytes)

    base_spans = parse_cbor_top_level_spans(base_cbor)
    donor_spans = parse_cbor_top_level_spans(donor_cbor)

    overrides: dict[str, bytes] = {
        "fileType": _cbor_encode_text("fileType") + _cbor_encode_text("SerumPreset"),
        "presetName": _cbor_encode_text("presetName") + _cbor_encode_text(preset_name),
        "presetAuthor": _cbor_encode_text("presetAuthor") + _cbor_encode_text(author),
        "presetDescription": _cbor_encode_text("presetDescription") + _cbor_encode_text(description),
    }

    all_keys = sorted(
        (set(base_spans) - swap_keys - {"component"})
        | (set(donor_spans) & swap_keys)
        | set(overrides)
    )
    entries: list[bytes] = []
    for key in all_keys:
        if key in overrides:
            entries.append(overrides[key])
        elif key in swap_keys and key in donor_spans:
            s, e = donor_spans[key]
            entries.append(donor_cbor[s:e])
        elif key in base_spans:
            s, e = base_spans[key]
            entries.append(base_cbor[s:e])

    merged_cbor = rebuild_cbor_map(entries)
    out_hdr = dict(base_hdr)
    out_hdr["fileType"] = "SerumPreset"
    out_hdr["presetName"] = preset_name
    out_hdr["presetAuthor"] = author
    out_hdr["presetDescription"] = description
    return build_xfer_json(out_hdr, merged_cbor)
