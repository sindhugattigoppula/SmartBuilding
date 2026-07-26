"""
idf_cache.py
ThermoLLM — Baseline & Runtime IDF Caching Manager.

Satisfies the requirement: "i need baseline building file as well as the modified
versions generated during runtime evaluation ... cache them too"

At startup:
  - Copies the original IDF as: data/cached/baseline_building.idf
  - Records cache metadata (timestamp, IDF hash, zone count)

During runtime (on demand):
  - Saves modified IDF snapshots as: data/cached/runtime_modified_{step}_{timestamp}.idf
  - Maintains a manifest JSON with all cached file entries

Design:
  - Thread-safe (uses a threading.Lock)
  - Never overwrites the baseline — only creates new files
  - Manifest is always flushed to disk for post-run analysis
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import threading
from datetime import datetime
from typing import Dict, List, Optional

from src.utils.logger import get_logger

log = get_logger("idf_cache")

MANIFEST_FILENAME = "cache_manifest.json"


class IDFCacheManager:
    """
    Manages baseline + runtime IDF file caching.

    Usage:
        cache = IDFCacheManager("data/cached")
        cache.save_baseline("models/modified/5Zone_Transformer.idf")
        # Later during runtime:
        cache.save_runtime_snapshot(
            idf_path="models/modified/5Zone_Transformer.idf",
            step=42,
            reason="Post-KG-patch: zone setpoint bounds adjusted"
        )
    """

    def __init__(self, cache_dir: str = "data/cached"):
        self.cache_dir = cache_dir
        self._lock = threading.Lock()
        self._manifest: Dict[str, dict] = {}
        self._baseline_saved: bool = False

        os.makedirs(cache_dir, exist_ok=True)
        self._load_manifest()

    # ------------------------------------------------------------------
    # Baseline caching
    # ------------------------------------------------------------------

    def save_baseline(self, idf_path: str) -> str:
        """
        Copy the original IDF as baseline_building.idf if not already cached.
        Returns the path to the cached baseline file.
        """
        dest = os.path.join(self.cache_dir, "baseline_building.idf")
        with self._lock:
            if self._baseline_saved and os.path.exists(dest):
                log.debug(f"[Cache] Baseline already cached at {dest}")
                return dest

            try:
                shutil.copy2(idf_path, dest)
                idf_hash = self._file_hash(dest)
                entry = {
                    "type": "baseline",
                    "source": idf_path,
                    "cached_path": dest,
                    "timestamp": datetime.now().isoformat(),
                    "md5": idf_hash,
                    "description": "Original unmodified baseline building IDF",
                }
                self._manifest["baseline"] = entry
                self._save_manifest()
                self._baseline_saved = True
                log.info(f"[Cache] Baseline IDF cached: {dest} (md5={idf_hash[:8]}...)")
            except Exception as e:
                log.warning(f"[Cache] Could not cache baseline IDF: {e}")

        return dest

    # ------------------------------------------------------------------
    # Runtime snapshot caching
    # ------------------------------------------------------------------

    def save_runtime_snapshot(
        self,
        idf_path: str,
        step: int,
        reason: str = "runtime_evaluation",
        zone_count: Optional[int] = None,
    ) -> Optional[str]:
        """
        Save a snapshot of the current IDF to the cache directory.
        Returns the cached file path, or None if caching failed.

        Called during runtime evaluation to preserve modified IDF versions.
        """
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"runtime_modified_step{step:05d}_{timestamp}.idf"
        dest = os.path.join(self.cache_dir, filename)

        with self._lock:
            try:
                shutil.copy2(idf_path, dest)
                idf_hash = self._file_hash(dest)
                key = f"runtime_{step}_{timestamp}"
                entry = {
                    "type": "runtime_snapshot",
                    "source": idf_path,
                    "cached_path": dest,
                    "step": step,
                    "timestamp": datetime.now().isoformat(),
                    "md5": idf_hash,
                    "reason": reason,
                    "zone_count": zone_count,
                    "description": f"Runtime IDF snapshot at step {step}: {reason}",
                }
                self._manifest[key] = entry
                self._save_manifest()
                log.info(f"[Cache] Runtime IDF cached at step {step}: {filename}")
                return dest
            except Exception as e:
                log.warning(f"[Cache] Could not cache runtime IDF snapshot: {e}")
                return None

    # ------------------------------------------------------------------
    # Manifest management
    # ------------------------------------------------------------------

    def get_manifest(self) -> Dict[str, dict]:
        with self._lock:
            return dict(self._manifest)

    def list_cached_files(self) -> List[str]:
        with self._lock:
            return [e["cached_path"] for e in self._manifest.values()]

    def get_baseline_path(self) -> Optional[str]:
        entry = self._manifest.get("baseline")
        if entry and os.path.exists(entry.get("cached_path", "")):
            return entry["cached_path"]
        return None

    def _load_manifest(self):
        path = os.path.join(self.cache_dir, MANIFEST_FILENAME)
        if os.path.exists(path):
            try:
                with open(path, "r", encoding="utf-8") as fh:
                    self._manifest = json.load(fh)
                self._baseline_saved = "baseline" in self._manifest
                log.debug(f"[Cache] Loaded manifest with {len(self._manifest)} entries.")
            except Exception as e:
                log.warning(f"[Cache] Could not load manifest: {e}")
                self._manifest = {}

    def _save_manifest(self):
        path = os.path.join(self.cache_dir, MANIFEST_FILENAME)
        try:
            with open(path, "w", encoding="utf-8") as fh:
                json.dump(self._manifest, fh, indent=2)
        except Exception as e:
            log.warning(f"[Cache] Could not save manifest: {e}")

    @staticmethod
    def _file_hash(path: str) -> str:
        h = hashlib.md5()
        try:
            with open(path, "rb") as fh:
                for chunk in iter(lambda: fh.read(8192), b""):
                    h.update(chunk)
        except Exception:
            return "unknown"
        return h.hexdigest()


# ---------------------------------------------------------------------------
# Module-level singleton for easy import
# ---------------------------------------------------------------------------
_default_cache: Optional[IDFCacheManager] = None


def get_cache(cache_dir: str = "data/cached") -> IDFCacheManager:
    """Get or create the module-level IDF cache singleton."""
    global _default_cache
    if _default_cache is None:
        _default_cache = IDFCacheManager(cache_dir)
    return _default_cache
