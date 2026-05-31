import json
from pathlib import Path

import numpy as np
from riichienv import MjaiReplay


class DataStreamer:
    def __init__(self, data_dir: str, batch_size: int = 256,
                 progress_file: str = "data/progress.json"):
        self.data_dir = Path(data_dir)
        self.batch_size = batch_size
        self.progress_path = Path(progress_file)
        self.processed_files: set[str] = set()
        self.total_samples = 0
        self.epoch = 0
        self._files: list[Path] = []

    def _get_mjson_files(self) -> list[Path]:
        return sorted(self.data_dir.rglob("*.mjson"))

    def _load_progress(self):
        if self.progress_path.exists():
            data = json.loads(self.progress_path.read_text())
            self.processed_files = set(data.get("processed_files", []))
            self.total_samples = data.get("total_samples", 0)
            self.epoch = data.get("epoch", 0)

    def _save_progress(self):
        data = {
            "processed_files": sorted(self.processed_files),
            "total_samples": self.total_samples,
            "epoch": self.epoch,
        }
        self.progress_path.parent.mkdir(parents=True, exist_ok=True)
        self.progress_path.write_text(json.dumps(data, indent=2))

    def reset_epoch(self):
        self.epoch += 1
        self.processed_files.clear()
        self._save_progress()

    def all_done(self) -> bool:
        if not self._files:
            self._files = self._get_mjson_files()
        unprocessed = [
            f for f in self._files
            if str(f.relative_to(self.data_dir)) not in self.processed_files
        ]
        return len(unprocessed) == 0

    def get_batches(self, resume: bool = False):
        if resume:
            self._load_progress()
            print(f"Resuming: {len(self.processed_files)} files already processed, "
                  f"{self.total_samples} samples seen, epoch {self.epoch}")

        self._files = self._get_mjson_files()
        print(f"Found {len(self._files)} .mjson files in {self.data_dir}")

        unprocessed = [
            f for f in self._files
            if str(f.relative_to(self.data_dir)) not in self.processed_files
        ]
        print(f"Unprocessed: {len(unprocessed)} files")

        batch_obs = []
        batch_actions = []
        batch_masks = []

        for fpath in unprocessed:
            rel = str(fpath.relative_to(self.data_dir))
            try:
                replay = MjaiReplay.from_jsonl(str(fpath))
                for kyoku in replay.take_kyokus():
                    for pid, obs, action in kyoku.steps():
                        ext = np.frombuffer(
                            obs.encode_extended(), dtype=np.float32
                        ).copy()
                        mask = np.frombuffer(obs.mask(), dtype=np.uint8).copy()
                        action_id = action.encode()

                        batch_obs.append(ext)
                        batch_actions.append(action_id)
                        batch_masks.append(mask)
                        self.total_samples += 1

                        if len(batch_actions) >= self.batch_size:
                            yield (np.array(batch_obs, dtype=np.float32),
                                   np.array(batch_actions, dtype=np.int64),
                                   np.array(batch_masks, dtype=np.float32))
                            batch_obs.clear()
                            batch_actions.clear()
                            batch_masks.clear()

                self.processed_files.add(rel)
                self._save_progress()

            except Exception as e:
                print(f"  Skipping {rel}: {e}")
                self.processed_files.add(rel)
                self._save_progress()
                continue

        if batch_actions:
            yield (np.array(batch_obs, dtype=np.float32),
                   np.array(batch_actions, dtype=np.int64),
                   np.array(batch_masks, dtype=np.float32))
