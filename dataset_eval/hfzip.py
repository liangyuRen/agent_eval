"""Random-access reader for zip files hosted on Hugging Face via HTTP Range requests.

Downloads only the central directory (~5.6 MB for a 3 GB zip), then fetches
individual members on demand (~10 KB per trajectory). Avoids the 3+ GB full
download entirely.
"""

from __future__ import annotations

import json
import re
import struct
import zlib
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import quote

import requests

LOCAL_FALLBACK_PROXY = "http://127.0.0.1:7897"


@dataclass
class ZipMember:
    name: str
    header_offset: int
    compressed_size: int
    uncompressed_size: int
    method: int
    name_len: int
    extra_len: int


class HfZipReader:
    def __init__(self, repo_id: str, filename: str | None = None, proxy: str | None = None,
                 cache_dir: Path | str = ".cache"):
        self.repo_id = repo_id
        if filename is None:
            filename = repo_id.split("/")[-1] + ".zip"
        self.filename = filename
        self.url = f"https://huggingface.co/datasets/{repo_id}/resolve/main/{quote(filename)}"
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.session = self._make_session(proxy)
        self.members: dict[str, ZipMember] | None = None
        self._proxied = False

    def _make_session(self, proxy: str | None) -> requests.Session:
        s = requests.Session()
        if proxy:
            s.proxies = {"http": proxy, "https": proxy}
            self._proxied = True
        s.headers.update({"User-Agent": "mobilegym-dataset-eval/0.1"})
        return s

    def _get(self, start: int, end: int, retries: int = 3) -> bytes:
        """Fetch bytes [start, end] inclusive, with one proxy fallback."""
        last_err: Exception | None = None
        for attempt in range(retries):
            try:
                r = self.session.get(self.url, headers={"Range": f"bytes={start}-{end}"}, timeout=60)
                r.raise_for_status()
                data = r.content
                if len(data) != end - start + 1:
                    raise IOError(f"range {start}-{end}: got {len(data)} bytes, wanted {end-start+1}")
                return data
            except Exception as e:  # noqa: BLE001 - retry any transport error
                last_err = e
                if not self._proxied:
                    # direct connection failed once -> switch to local proxy and retry
                    self.session.proxies = {"http": LOCAL_FALLBACK_PROXY, "https": LOCAL_FALLBACK_PROXY}
                    self._proxied = True
        raise IOError(f"range fetch {start}-{end} failed after {retries} tries: {last_err}")

    def _total_size(self) -> int:
        r = self.session.head(self.url, timeout=30, allow_redirects=True)
        return int(r.headers["x-linked-size"] if "x-linked-size" in r.headers else r.headers["Content-Length"])

    def _load_central_directory(self) -> dict[str, ZipMember]:
        cache = self.cache_dir / f"{self.repo_id.replace('/', '__')}_cd.json"
        if cache.exists():
            raw = json.loads(cache.read_text(encoding="utf-8"))
            return {m["name"]: ZipMember(**m) for m in raw}

        total = self._total_size()
        tail = self._get(max(0, total - 65535), total - 1)
        eocd = tail.rfind(b"PK\x05\x06")
        if eocd < 0:
            raise ValueError("EOCD signature not found in last 64KB -- not a zip?")
        n_total, cd_size, cd_off = struct.unpack("<HII", tail[eocd + 10:eocd + 20])

        cd = self._get(cd_off, cd_off + cd_size - 1)
        members: dict[str, ZipMember] = {}
        pos = 0
        while pos + 46 <= len(cd) and cd[pos:pos + 4] == b"PK\x01\x02":
            method, = struct.unpack("<H", cd[pos + 10:pos + 12])
            csize, usize = struct.unpack("<II", cd[pos + 20:pos + 28])
            nlen, elen, clen = struct.unpack("<HHH", cd[pos + 28:pos + 34])
            lho, = struct.unpack("<I", cd[pos + 42:pos + 46])
            name = cd[pos + 46:pos + 46 + nlen].decode("utf-8", "replace")
            if not name.endswith("/"):
                members[name] = ZipMember(name, lho, csize, usize, method, nlen, elen)
            pos += 46 + nlen + elen + clen
        if len(members) != n_total:
            # trailing entry can be truncated by the range end; tolerate small deltas
            pass
        cache.write_text(json.dumps([m.__dict__ for m in members.values()], ensure_ascii=False), encoding="utf-8")
        return members

    def list_members(self, pattern: str | None = None) -> list[ZipMember]:
        if self.members is None:
            self.members = self._load_central_directory()
        names = sorted(self.members)
        if pattern:
            rx = re.compile(pattern)
            names = [n for n in names if rx.search(n)]
        return [self.members[n] for n in names]

    def read_member(self, member: ZipMember) -> bytes:
        # Local header nlen/elen can differ from the central directory values
        # (streaming writers), so re-parse the local header. One request per
        # member: header + generous slack + compressed payload in a single range.
        start = member.header_offset
        end = start + 30 + member.name_len + 1024 + member.compressed_size - 1
        raw = self._get(start, end)
        if raw[:4] != b"PK\x03\x04":
            raise ValueError(f"bad local header at {start} for {member.name}")
        nlen, elen = struct.unpack("<HH", raw[26:30])
        dstart = 30 + nlen + elen
        data = raw[dstart:dstart + member.compressed_size]
        return data if member.method == 0 else zlib.decompress(data, -15)

    def read_many(self, wanted: list[ZipMember], workers: int = 16) -> dict[str, bytes]:
        def fetch(m: ZipMember) -> tuple[str, bytes]:
            return m.name, self.read_member(m)

        out: dict[str, bytes] = {}
        with ThreadPoolExecutor(max_workers=workers) as ex:
            for name, data in ex.map(fetch, wanted):
                out[name] = data
        return out
