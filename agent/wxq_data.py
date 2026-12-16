from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
_DEFAULT_CANDIDATES = (
    PROJECT_ROOT / "resource" / "data" / "commander_ranking_default.json",
    PROJECT_ROOT / "assets" / "resource" / "data" / "commander_ranking_default.json",
)
DEFAULT_DATA_PATH = next((p for p in _DEFAULT_CANDIDATES if p.is_file()), _DEFAULT_CANDIDATES[0])
CACHE_DATA_PATH = PROJECT_ROOT / "config" / "commander_ranking.json"

SORT_METRICS = ("win_rate", "top4_rate", "avg_rank")


@dataclass
class CommanderStat:
    name: str
    win_rate: float = 0.0
    top4_rate: float = 0.0
    avg_rank: float = 9.0
    aliases: list[str] = field(default_factory=list)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> Optional["CommanderStat"]:
        name = str(raw.get("name", "")).strip()
        if not name:
            return None
        aliases_raw = raw.get("aliases") or []
        aliases = [str(a).strip() for a in aliases_raw if str(a).strip()]
        return cls(
            name=name,
            win_rate=float(raw.get("win_rate", 0.0) or 0.0),
            top4_rate=float(raw.get("top4_rate", 0.0) or 0.0),
            avg_rank=float(raw.get("avg_rank", 9.0) or 9.0),
            aliases=aliases,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "aliases": self.aliases,
            "win_rate": self.win_rate,
            "top4_rate": self.top4_rate,
            "avg_rank": self.avg_rank,
        }


@dataclass
class RankingDataset:
    season: str
    source: str
    source_url: str
    updated_at: str
    commanders: list[CommanderStat]

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "RankingDataset":
        items: list[CommanderStat] = []
        for entry in raw.get("commanders") or []:
            if isinstance(entry, dict):
                stat = CommanderStat.from_dict(entry)
                if stat is not None:
                    items.append(stat)
        return cls(
            season=str(raw.get("season", "S2")),
            source=str(raw.get("source", "unknown")),
            source_url=str(raw.get("source_url", "")),
            updated_at=str(raw.get("updated_at", "")),
            commanders=items,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": 1,
            "season": self.season,
            "source": self.source,
            "source_url": self.source_url,
            "updated_at": self.updated_at,
            "commanders": [c.to_dict() for c in self.commanders],
        }

    def sorted_commanders(self, sort_by: str = "win_rate") -> list[CommanderStat]:
        metric = sort_by if sort_by in SORT_METRICS else "win_rate"
        if metric == "avg_rank":
            return sorted(self.commanders, key=lambda c: (c.avg_rank, -c.win_rate))
        return sorted(
            self.commanders,
            key=lambda c: (-getattr(c, metric), c.avg_rank),
        )


def _normalize_text(text: str) -> str:
    return "".join(ch for ch in text.strip() if not ch.isspace())


def _load_json_file(path: Path) -> Optional[dict[str, Any]]:
    if not path.is_file():
        return None
    try:
        with path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else None
    except (OSError, json.JSONDecodeError) as exc:
        print(f"[wxq_data] Failed to read {path}: {exc}")
        return None


def _save_json_file(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=4)


def fetch_remote_dataset(
    source_url: str,
    timeout: float = 10.0,
) -> Optional[RankingDataset]:
    """Fetch a public JSON ranking dataset from a configured HTTP(S) URL."""
    url = source_url.strip()
    if not url:
        return None

    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": "MaaWanXiang/1.0",
            "Accept": "application/json",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw_text = resp.read().decode("utf-8")
        payload = json.loads(raw_text)
        if not isinstance(payload, dict) or not payload.get("commanders"):
            print(f"[wxq_data] Invalid remote payload from {url}: missing 'commanders'")
            return None

        dataset = RankingDataset.from_dict(payload)
        if not dataset.commanders:
            return None
        dataset.source_url = url
        if not dataset.updated_at:
            dataset.updated_at = datetime.now(timezone.utc).astimezone().isoformat()
        return dataset
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, ValueError) as exc:
        print(f"[wxq_data] Remote fetch failed ({url}): {exc}")
        return None


def load_local_dataset(
    cache_path: Path = CACHE_DATA_PATH,
    default_path: Path = DEFAULT_DATA_PATH,
) -> RankingDataset:
    """Load cached ranking dataset, falling back to the bundled default."""
    raw = _load_json_file(cache_path) or _load_json_file(default_path)
    if raw is None:
        return RankingDataset(
            season="S2",
            source="empty-fallback",
            source_url="",
            updated_at="",
            commanders=[],
        )
    return RankingDataset.from_dict(raw)


def refresh_commander_ranking(
    source_url: Optional[str] = None,
    cache_path: Path = CACHE_DATA_PATH,
    default_path: Path = DEFAULT_DATA_PATH,
    timeout: float = 10.0,
) -> RankingDataset:
    """Refresh ranking data on every run if a public source_url is configured.

    Resolution order for source_url:
      1. Explicit `source_url` argument
      2. Environment variable `WXQ_RANKING_URL`
      3. `source_url` stored in local cache or default JSON
    Always falls back cleanly to local cache / default if remote fetch fails.
    """
    local_dataset = load_local_dataset(cache_path=cache_path, default_path=default_path)
    effective_url = (
        (source_url or "").strip()
        or os.environ.get("WXQ_RANKING_URL", "").strip()
        or local_dataset.source_url.strip()
    )

    if effective_url:
        remote = fetch_remote_dataset(effective_url, timeout=timeout)
        if remote is not None:
            _save_json_file(cache_path, remote.to_dict())
            print(
                f"[wxq_data] Updated {len(remote.commanders)} commanders "
                f"from {effective_url} (updated_at={remote.updated_at})"
            )
            return remote
        print("[wxq_data] Using cached/default commander ranking due to fetch failure.")
    else:
        # Ensure cache file exists so users/tools have a predictable local path to inspect or sync.
        if not cache_path.is_file() and local_dataset.commanders:
            _save_json_file(cache_path, local_dataset.to_dict())
        print(
            f"[wxq_data] No remote source_url configured; loaded {len(local_dataset.commanders)} "
            f"commanders from local data ({cache_path})."
        )

    return local_dataset


def match_commander_stat(
    ocr_text: str,
    dataset: RankingDataset,
) -> Optional[CommanderStat]:
    """Match an OCR-recognized text string against known commanders and aliases."""
    norm_ocr = _normalize_text(ocr_text)
    if not norm_ocr:
        return None

    # 1. Exact match on canonical name or alias
    for stat in dataset.commanders:
        candidates = [stat.name, *stat.aliases]
        for label in candidates:
            if norm_ocr == _normalize_text(label):
                return stat

    # 2. Substring match (handles OCR noise like '棋手·杨玉环' or extra suffixes)
    for stat in dataset.commanders:
        candidates = [stat.name, *stat.aliases]
        for label in candidates:
            norm_label = _normalize_text(label)
            if norm_label and (norm_label in norm_ocr or norm_ocr in norm_label):
                return stat

    return None


def pick_best_candidate(
    candidates: Iterable[tuple[str, Any]],
    dataset: RankingDataset,
    sort_by: str = "win_rate",
) -> Optional[tuple[str, Any, Optional[CommanderStat]]]:
    """Given `(ocr_text, payload)` candidates, return the highest-ranked match."""
    ordered = dataset.sorted_commanders(sort_by=sort_by)
    rank_index = {stat.name: idx for idx, stat in enumerate(ordered)}

    matched: list[tuple[int, str, Any, CommanderStat]] = []
    fallback: Optional[tuple[str, Any]] = None

    for text, payload in candidates:
        if fallback is None:
            fallback = (text, payload)
        stat = match_commander_stat(text, dataset)
        if stat is not None:
            matched.append((rank_index.get(stat.name, 9999), text, payload, stat))

    if matched:
        matched.sort(key=lambda item: item[0])
        _, best_text, best_payload, best_stat = matched[0]
        return best_text, best_payload, best_stat

    if fallback is not None:
        return fallback[0], fallback[1], None
    return None
