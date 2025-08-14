#!/usr/bin/env python3
"""
AssetMemoryManager - Semantic de-duplication for travel assets using memvid

This utility uses memvid's IndexManager (FAISS + SentenceTransformers) to:
- Canonicalize structured asset metadata into a single text representation
- Search for near-duplicates via semantic similarity
- Add unique assets to the memory index (incrementally)

It stores only the FAISS index and JSON metadata (no video is required for de-duplication).
You can later build a video from the accumulated texts if needed using memvid's encoder.

CLI examples:
  # Check if an asset already exists (without adding)
  python asset_memory_manager.py check \
    --mem-base /workspace/asset_memory/assets \
    --title "Dubai Holiday Package" \
    --destination "Dubai" \
    --landmarks "Burj Khalifa,Burj Al Arab" \
    --keywords "city break, UAE, luxury"

  # Add if unique (idempotent)
  python asset_memory_manager.py add-if-unique \
    --mem-base /workspace/asset_memory/assets \
    --asset-id OTA-12345 \
    --title "Dubai Holiday Package" \
    --destination "Dubai" \
    --landmarks "Burj Khalifa,Burj Al Arab" \
    --keywords "city break, UAE, luxury"

Notes:
- The mem-base argument is a base path without extension. The tool writes
  <mem-base>.faiss and <mem-base>.json next to it.
- Threshold default is tuned for normalized MiniLM embeddings. Adjust if needed.
"""

import argparse
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from memvid.index import IndexManager
from memvid.config import get_default_config


DEFAULT_THRESHOLD = 0.78  # ~dist < 0.28 for normalized embeddings


def compute_similarity_from_l2_distance(distance: float) -> float:
    """Mirror memvid retriever's simple conversion: score in (0,1], higher is better."""
    return 1.0 / (1.0 + float(distance))


def normalize_list(value: Optional[str]) -> List[str]:
    if not value:
        return []
    # Accept comma-separated values
    parts = [v.strip() for v in value.split(",")]
    return [p for p in parts if p]


@dataclass
class Asset:
    asset_id: Optional[str] = None
    title: Optional[str] = None
    destination: Optional[str] = None
    landmarks: Optional[List[str]] = None
    keywords: Optional[List[str]] = None
    description: Optional[str] = None
    # Arbitrary extra fields for future-proofing
    extra: Optional[Dict[str, str]] = None


def canonicalize_asset(asset: Asset) -> str:
    """
    Convert an asset into a canonical text string that is robust to phrasing.
    Include identifying metadata to maximize recall while preserving uniqueness.
    """
    lines: List[str] = []

    if asset.asset_id:
        lines.append(f"ID: {asset.asset_id}")
    if asset.title:
        lines.append(f"Title: {asset.title}")
    if asset.destination:
        lines.append(f"Destination: {asset.destination}")
    if asset.landmarks:
        lines.append("Landmarks: " + ", ".join(sorted(set(asset.landmarks))))
    if asset.keywords:
        lines.append("Keywords: " + ", ".join(sorted(set(asset.keywords))))
    if asset.description:
        lines.append("Description: " + asset.description.strip())
    if asset.extra:
        for k in sorted(asset.extra.keys()):
            v = asset.extra[k]
            if v:
                lines.append(f"{k}: {v}")

    # Add a simple redundancy line that strengthens core identity
    core_bits = [b for b in [asset.destination, *(asset.landmarks or []), *(asset.keywords or [])] if b]
    if core_bits:
        lines.append("Identity: " + " | ".join(sorted(set(core_bits))))

    return "\n".join(lines).strip()


class AssetMemoryManager:
    def __init__(self, mem_base_path: str, config: Optional[Dict] = None):
        """
        mem_base_path: base path (no extension). We'll read/write:
          - <mem_base_path>.faiss
          - <mem_base_path>.json
        """
        self.mem_base = str(Path(mem_base_path).absolute())
        self.config = config or get_default_config()
        # Force Flat index for small/incremental datasets to avoid IVF training needs
        self.config["index"]["type"] = "Flat"
        self.index_manager = IndexManager(self.config)
        self._loaded = False
        self._ensure_parent_dir()

        # Try load existing index
        self._try_load()

    def _ensure_parent_dir(self):
        Path(self.mem_base).parent.mkdir(parents=True, exist_ok=True)

    def _try_load(self):
        faiss_path = Path(self.mem_base).with_suffix(".faiss")
        json_path = Path(self.mem_base).with_suffix(".json")
        if faiss_path.exists() and json_path.exists():
            self.index_manager.load(self.mem_base)
            self._loaded = True
        else:
            self._loaded = False

    @property
    def total_assets(self) -> int:
        return len(self.index_manager.metadata)

    def _next_frame_num(self) -> int:
        # Frame numbers are just placeholders for index-only mode
        return len(self.index_manager.metadata)

    def search_duplicate_text(self, text: str, top_k: int = 1) -> List[Tuple[int, float, Dict]]:
        return self.index_manager.search(text, top_k=top_k)

    def search_duplicate(self, asset: Asset, threshold: float = DEFAULT_THRESHOLD) -> Dict:
        text = canonicalize_asset(asset)
        results = self.search_duplicate_text(text, top_k=1)

        if not results:
            return {
                "is_duplicate": False,
                "score": 0.0,
                "distance": float("inf"),
                "match": None,
            }

        chunk_id, distance, metadata = results[0]
        score = compute_similarity_from_l2_distance(distance)

        return {
            "is_duplicate": score >= threshold,
            "score": score,
            "distance": distance,
            "chunk_id": chunk_id,
            "match": metadata,  # contains text, frame, length
            "query_text": text,
        }

    def add_asset(self, asset: Asset) -> int:
        text = canonicalize_asset(asset)
        frame_num = self._next_frame_num()
        added_ids = self.index_manager.add_chunks([text], [frame_num], show_progress=False)
        if not added_ids:
            raise RuntimeError("Failed to add asset to index")
        # Persist to disk
        self.index_manager.save(self.mem_base)
        return added_ids[0]

    def add_if_unique(self, asset: Asset, threshold: float = DEFAULT_THRESHOLD) -> Dict:
        check = self.search_duplicate(asset, threshold)
        if check.get("is_duplicate"):
            check["added"] = False
            return check
        chunk_id = self.add_asset(asset)
        return {
            **check,
            "is_duplicate": False,
            "added": True,
            "chunk_id": chunk_id,
        }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Semantic de-duplication for travel assets using memvid")
    subparsers = parser.add_subparsers(dest="command", required=True)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--mem-base", required=True, help="Base path for memory index (no extension)")
    common.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD, help="Similarity threshold [0-1]")

    def add_asset_fields(p: argparse.ArgumentParser):
        p.add_argument("--asset-id")
        p.add_argument("--title")
        p.add_argument("--destination")
        p.add_argument("--landmarks", help="Comma-separated")
        p.add_argument("--keywords", help="Comma-separated")
        p.add_argument("--description")
        p.add_argument("--extra-json", help="Path to JSON with extra fields")

    # check command
    p_check = subparsers.add_parser("check", parents=[common], help="Check for duplicates without adding")
    add_asset_fields(p_check)

    # add-if-unique command
    p_add = subparsers.add_parser("add-if-unique", parents=[common], help="Add only if unique")
    add_asset_fields(p_add)

    # stats command
    p_stats = subparsers.add_parser("stats", parents=[common], help="Show memory stats")

    return parser.parse_args()


def build_asset_from_args(args: argparse.Namespace) -> Asset:
    extra: Optional[Dict[str, str]] = None
    if args.extra_json:
        with open(args.extra_json, "r", encoding="utf-8") as f:
            extra = json.load(f)

    return Asset(
        asset_id=args.asset_id,
        title=args.title,
        destination=args.destination,
        landmarks=normalize_list(args.landmarks),
        keywords=normalize_list(args.keywords),
        description=args.description,
        extra=extra,
    )


def main() -> int:
    args = parse_args()

    manager = AssetMemoryManager(args.mem_base)

    if args.command == "stats":
        print(json.dumps({
            "mem_base": manager.mem_base,
            "total_assets": manager.total_assets,
            "loaded": manager._loaded,
        }, indent=2))
        return 0

    asset = build_asset_from_args(args)

    if args.command == "check":
        result = manager.search_duplicate(asset, threshold=args.threshold)
        print(json.dumps(result, indent=2))
        return 0

    if args.command == "add-if-unique":
        result = manager.add_if_unique(asset, threshold=args.threshold)
        print(json.dumps(result, indent=2))
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())