from dataclasses import dataclass, field


def difference(target, counts):
    return {key: counts.get(key, 0) - expected for key, expected in target.items()}


@dataclass
class BasketCheck:
    target: dict
    min_frames: int
    min_seconds: float
    max_gap: float = 3.0
    frames: int = field(default=0, init=False)
    started: float = field(default=0, init=False)
    last_at: float = field(default=0, init=False)
    sequence: int = field(default=0, init=False)
    candidate: str | None = field(default=None, init=False)
    snapshot_id: str | None = field(default=None, init=False)

    def observe(self, sequence, at, counts, frame_id):
        if sequence <= self.sequence:
            return None
        self.sequence = sequence
        if self.candidate is not None:
            return self.candidate
        if not any(self.target.values()) or any(difference(self.target, counts).values()):
            self.frames = 0
            return None
        if not self.frames or at - self.last_at > self.max_gap:
            self.started = at
            self.frames = 0
        self.last_at = at
        self.frames += 1
        if self.frames >= self.min_frames and at - self.started >= self.min_seconds:
            self.candidate = frame_id
        return self.candidate

    def confirm(self, snapshot_id):
        if self.candidate is None:
            raise ValueError("Нет подтверждённого кадра.")
        self.snapshot_id = snapshot_id
