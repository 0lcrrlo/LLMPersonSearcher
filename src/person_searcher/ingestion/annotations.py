import json
from pathlib import Path
from typing import Dict, Iterator, Optional


class AnnotationReader:
    """Read the dataset's frame annotations and resolve source images."""

    def __init__(
        self,
        annotation_root: Path,
        image_root: Path,
        *,
        frame_stride: int = 1,
        max_per_video: int = 0,
        max_per_person: int = 0,
    ) -> None:
        """``frame_stride``/``max_per_*`` (0 = unlimited) spread a limited
        ingestion budget over many videos and people instead of consecutive
        frames of the first video."""

        if frame_stride < 1 or max_per_video < 0 or max_per_person < 0:
            raise ValueError("frame_stride must be >= 1 and max_per_* must be >= 0.")
        self.annotation_root = annotation_root
        self.image_root = image_root
        self.frame_stride = frame_stride
        self.max_per_video = max_per_video
        self.max_per_person = max_per_person
        self._image_index: Optional[Dict[tuple, Path]] = None

    def records(self) -> Iterator[Dict[str, object]]:
        for annotation_path in sorted(self.annotation_root.rglob("annotation_*.json")):
            payload = json.loads(annotation_path.read_text(encoding="utf-8"))
            video_id = annotation_path.stem
            if video_id.startswith("annotation_"):
                video_id = video_id[len("annotation_") :]
            split = self._find_split(annotation_path)
            event_class = self._find_event_class(annotation_path)
            video_count = 0
            person_counts: Dict[str, int] = {}
            frames = payload.get("frames", [])
            for frame_index, frame in enumerate(frames):
                if frame_index % self.frame_stride:
                    continue
                if self.max_per_video and video_count >= self.max_per_video:
                    break
                image_path = self._find_image(video_id, frame["image"])
                if image_path is None:
                    continue
                for index, annotation in enumerate(frame.get("annotations", [])):
                    category = annotation.get("category", {})
                    if category.get("code") not in {"person", "child"}:
                        continue
                    person = self._global_id(category) or f"{video_id}_{frame['number']}_{index}"
                    if self.max_per_person and person_counts.get(person, 0) >= self.max_per_person:
                        continue
                    if self.max_per_video and video_count >= self.max_per_video:
                        break
                    person_counts[person] = person_counts.get(person, 0) + 1
                    video_count += 1
                    label = annotation.get("label", {})
                    yield {
                        "split": split,
                        "event_class": event_class,
                        "video_id": video_id,
                        "source_video": payload.get("file", ""),
                        "frame_number": frame["number"],
                        "image_path": str(image_path),
                        "category": category.get("code"),
                        "annotation_index": index,
                        "global_id": self._global_id(category)
                        or f"{video_id}_{frame['number']}_{index}",
                        "x": label.get("x", 0),
                        "y": label.get("y", 0),
                        "width": label.get("width", 0),
                        "height": label.get("height", 0),
                    }

    def _find_image(self, video_id: str, image_name: str) -> Optional[Path]:
        # One directory walk instead of an rglob over ~70k frames per lookup.
        if self._image_index is None:
            self._image_index = {}
            for path in self.image_root.rglob("*"):
                if path.suffix.lower() in {".jpg", ".jpeg", ".png"}:
                    self._image_index.setdefault((path.parent.name, path.name), path)
        return self._image_index.get((video_id, image_name))

    @staticmethod
    def _find_split(annotation_path: Path) -> str:
        for parent in annotation_path.parents:
            if parent.name in {"Training", "Validation", "Test"}:
                return parent.name.lower()
        return "unknown"

    @staticmethod
    def _find_event_class(annotation_path: Path) -> str:
        for parent in annotation_path.parents:
            if parent.name not in {"Training", "Validation", "Test"}:
                if parent.name.startswith("[라벨]"):
                    return parent.parent.name
        return "unknown"

    @staticmethod
    def _global_id(category: Dict[str, object]) -> Optional[str]:
        for attribute in category.get("attributes", []):
            if attribute.get("code") == "global_id":
                return str(attribute.get("value"))
        return None
