#!/usr/bin/env python3
"""Builds the slopbench corpus (assets/<category>/) from corpus/manifest.json.

Entry sources:
  url        downloaded as is
  polyhaven  resolved through api.polyhaven.com (asset, map, resolution, format), then downloaded; md5 checked
  local      copied from a path relative to --local-root (by default the folder that holds this project)

Files already present are kept, so the script can be rerun to resume or to add new entries. With --copy-from, a
file that already exists under another corpus folder (same <category>/<name>) is copied from there instead of
downloaded. --tags selects a subset (for example --tags quick --assets assets_quick for a small corpus for fast
loops). Only the Python standard library is used. Also writes <assets>/LICENSES.md with the source and licence of
every file. The synthetic categories are not in the manifest: tools/make_synthetic.py writes them.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import time
import urllib.error
import urllib.request
from collections import Counter
from pathlib import Path

USER_AGENT = "slopbench-fetch/1.0"
PROJECT = Path(__file__).resolve().parent.parent


def http_get(url: str, *, retries: int = 3) -> urllib.request.addinfourl:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    for attempt in range(retries):
        try:
            return urllib.request.urlopen(request, timeout=60)
        except (urllib.error.URLError, TimeoutError) as error:
            if attempt + 1 == retries:
                raise
            print(f"    retrying after error: {error}")
            time.sleep(2 * (attempt + 1))
    raise RuntimeError("unreachable")


def download(url: str, dest: Path, md5: str | None = None) -> None:
    part = dest.with_name(dest.name + ".part")
    digest = hashlib.md5()
    with http_get(url) as response, open(part, "wb") as out:
        total = int(response.headers.get("Content-Length") or 0)
        done = 0
        while chunk := response.read(1 << 20):
            out.write(chunk)
            digest.update(chunk)
            done += len(chunk)
            if total:
                print(f"\r    {done / 1e6:7.1f} / {total / 1e6:.1f} MB", end="", flush=True)
        if total:
            print()
    if total and done != total:
        part.unlink(missing_ok=True)
        raise RuntimeError(f"incomplete download ({done} of {total} bytes)")
    if md5 and digest.hexdigest() != md5:
        part.unlink(missing_ok=True)
        raise RuntimeError(f"md5 mismatch (expected {md5}, got {digest.hexdigest()})")
    part.replace(dest)


_polyhaven_cache: dict[str, dict] = {}


def polyhaven_file(spec: dict) -> tuple[str, str | None]:
    asset = spec["asset"]
    if asset not in _polyhaven_cache:
        with http_get(f"https://api.polyhaven.com/files/{asset}") as response:
            _polyhaven_cache[asset] = json.load(response)
    files = _polyhaven_cache[asset]
    try:
        info = files[spec["map"]][spec["res"]][spec["format"]]
    except KeyError as error:
        available = ", ".join(k for k, v in files.items() if isinstance(v, dict) and spec["res"] in v)
        raise RuntimeError(f"Poly Haven asset '{asset}' has no {spec['map']}/{spec['res']}/{spec['format']} (maps: {available})") from error
    return info["url"], info.get("md5")


def source_extension(entry: dict) -> str:
    if "url" in entry:
        return Path(entry["url"].split("?")[0]).suffix.lower()
    if "polyhaven" in entry:
        return "." + entry["polyhaven"]["format"].lower()
    return Path(entry["local"]).suffix.lower()


def source_text(entry: dict) -> str:
    if "url" in entry:
        return entry["url"]
    if "polyhaven" in entry:
        p = entry["polyhaven"]
        return f"https://polyhaven.com/a/{p['asset']} ({p['map']}, {p['res']} {p['format']})"
    return f"local: {entry['local']}"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--manifest", type=Path, default=PROJECT / "corpus" / "manifest.json")
    parser.add_argument("--assets", type=Path, default=PROJECT / "assets", help="output folder (default: assets/)")
    parser.add_argument("--local-root", type=Path, default=PROJECT.parent, help="root of the 'local' entries (default: %(default)s)")
    parser.add_argument("--categories", help="comma-separated categories to fetch (default: all)")
    parser.add_argument("--tags", help="comma-separated tags: only entries with at least one of them (default: all entries)")
    parser.add_argument("--copy-from", type=Path, help="another corpus folder; files it already has are copied instead of downloaded")
    parser.add_argument("--no-download", action="store_true", help="only copy local files")
    parser.add_argument("--no-local", action="store_true", help="only download")
    parser.add_argument("--no-large", action="store_true", help="skip entries tagged 'large'")
    parser.add_argument("--force", action="store_true", help="replace files that already exist")
    args = parser.parse_args()

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    entries = manifest["entries"]
    wanted = set(args.categories.split(",")) if args.categories else None
    wanted_tags = set(args.tags.split(",")) if args.tags else None
    if args.copy_from is not None and not args.copy_from.is_dir():
        print(f"--copy-from: {args.copy_from} is not a folder", file=sys.stderr)
        return 1

    present: Counter[str] = Counter()
    fetched: Counter[str] = Counter()
    skipped: list[str] = []
    failed: list[str] = []
    licences: list[tuple[str, str, str, str]] = []

    for entry in entries:
        category = entry["category"]
        if wanted and category not in wanted:
            continue
        if args.no_large and "large" in entry.get("tags", []):
            continue
        if wanted_tags and not wanted_tags & set(entry.get("tags", [])):
            continue
        is_local = "local" in entry
        if (is_local and args.no_local) or (not is_local and args.no_download):
            continue

        dest = args.assets / category / f"{entry['id']}{source_extension(entry)}"
        name = f"{category}/{dest.name}"
        if dest.exists() and not args.force:
            present[category] += 1
            licences.append((name, source_text(entry), entry["license"], ", ".join(entry.get("tags", []))))
            continue

        dest.parent.mkdir(parents=True, exist_ok=True)
        cached = args.copy_from / category / dest.name if args.copy_from is not None else None
        try:
            if cached is not None and cached.is_file() and cached.stat().st_size > 0:
                print(f"  copy      {name}  (from {args.copy_from})")
                part = dest.with_name(dest.name + ".part")
                shutil.copyfile(cached, part)
                part.replace(dest)
            elif is_local:
                source = args.local_root / entry["local"]
                if not source.is_file():
                    skipped.append(f"{name}: {source} not found")
                    continue
                print(f"  copy      {name}")
                shutil.copyfile(source, dest)
            elif "polyhaven" in entry:
                url, md5 = polyhaven_file(entry["polyhaven"])
                print(f"  download  {name}  ({url})")
                download(url, dest, md5)
            else:
                print(f"  download  {name}  ({entry['url']})")
                download(entry["url"], dest)
        except Exception as error:  # noqa: BLE001 - report and keep going with the other entries
            failed.append(f"{name}: {error}")
            continue
        fetched[category] += 1
        licences.append((name, source_text(entry), entry["license"], ", ".join(entry.get("tags", []))))

    args.assets.mkdir(parents=True, exist_ok=True)
    lines = [
        "# slopbench corpus: sources and licences",
        "",
        "Generated by tools/fetch_assets.py from corpus/manifest.json. These files are for local benchmarking;",
        "check each licence before redistributing anything.",
        "",
        "| File | Source | Licence | Tags |",
        "|---|---|---|---|",
    ]
    lines += [f"| {n} | {s} | {l} | {t} |" for n, s, l, t in sorted(licences)]
    (args.assets / "LICENSES.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print()
    categories = sorted(set(present) | set(fetched))
    for category in categories:
        print(f"  {category:<13} {present[category] + fetched[category]:>4} files ({fetched[category]} new)")
    for line in skipped:
        print(f"  skipped   {line}")
    for line in failed:
        print(f"  FAILED    {line}")
    print(f"\n{sum(present.values()) + sum(fetched.values())} files in {args.assets}, {len(skipped)} local entries missing, {len(failed)} failures")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
