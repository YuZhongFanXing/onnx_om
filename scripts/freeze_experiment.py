#!/usr/bin/env python3
"""Resolve selected Hugging Face ONNX paths to immutable revisions and LFS digests."""

import argparse
import json
from pathlib import Path
from urllib.parse import quote
from urllib.request import urlopen

from validate_experiment import validate


def fetch(url):
    with urlopen(url, timeout=35) as response:
        return json.load(response)


def freeze(seeds, endpoint="https://hf-mirror.com"):
    cache = {}
    cases = []
    for item in seeds["cases"]:
        repo = item["repo"]
        if repo not in cache:
            info = fetch(f"{endpoint}/api/models/{repo}")
            revision = info["sha"]
            tree = fetch(f"{endpoint}/api/models/{repo}/tree/{revision}?recursive=true")
            cache[repo] = (revision, {entry["path"]: entry for entry in tree})
        revision, files = cache[repo]
        paths = [item["path"], *item.get("external_paths", [])]
        assets = []
        for path in paths:
            entry = files[path]
            digest = entry.get("lfs", {}).get("oid")
            if digest is None:
                raise ValueError(f"No SHA256 LFS digest for {repo}/{path}")
            assets.append({
                "path": Path(path).name,
                "bytes": entry["size"],
                "sha256": digest,
                "url": f"https://huggingface.co/{repo}/resolve/{revision}/{quote(path)}",
            })
        cases.append({"id": item["id"], "group": item["group"],
                      "split": item["split"], "repo": repo, "revision": revision,
                      "source_path": item["path"], "assets": assets})
    matrix_path = Path(__file__).with_name("certification-matrix.json")
    matrix = json.loads(matrix_path.read_text())
    historical = {asset["sha256"] for case in matrix["cases"]
                  for asset in case.get("assets", [])}
    historical.update(seeds.get("excluded_sha256", []))
    catalog = {"schema_version": 1,
               "excluded_sha256": sorted(historical), "cases": cases}
    validate(catalog)
    return catalog


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seeds", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--endpoint", default="https://hf-mirror.com")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output already exists; a frozen catalog must not be overwritten")
    catalog = freeze(json.loads(args.seeds.read_text()), args.endpoint)
    args.output.write_text(json.dumps(catalog, ensure_ascii=False, indent=2) + "\n")
    print(f"Frozen {len(catalog['cases'])} ONNX sources in {args.output}")


if __name__ == "__main__":
    main()
