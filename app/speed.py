from dataclasses import dataclass, field


@dataclass
class SpeedCheck:
    axis: int
    lines: tuple[float, float]
    distance_m: float
    limit_kmh: float
    previous: dict = field(default_factory=dict)
    entries: dict = field(default_factory=dict)
    measured: set = field(default_factory=set)

    def observe(self, track_id, position, timestamp):
        if track_id in self.measured:
            return None
        coordinate = position[self.axis]
        previous = self.previous.get(track_id)
        self.previous[track_id] = timestamp, coordinate
        if previous is None:
            return None
        previous_time, previous_coordinate = previous
        if timestamp - previous_time > 0.5:
            self.entries.pop(track_id, None)
            return None
        if coordinate == previous_coordinate:
            return None
        forward = coordinate > previous_coordinate
        first, second = self.lines if forward else self.lines[::-1]
        entry = self.entries.get(track_id)
        if entry and entry[0] != forward:
            self.entries.pop(track_id)
            entry = None
        for line in (first, second):
            crossed = (previous_coordinate < line <= coordinate if forward else
                       coordinate <= line < previous_coordinate)
            if not crossed:
                continue
            fraction = (line - previous_coordinate) / (coordinate - previous_coordinate)
            crossing = previous_time + fraction * (timestamp - previous_time)
            if line == first:
                entry = forward, crossing
                self.entries[track_id] = entry
            elif entry:
                self.entries.pop(track_id)
                elapsed = crossing - entry[1]
                if elapsed < 0.4:
                    return None
                self.measured.add(track_id)
                speed = 3.6 * self.distance_m / elapsed
                if speed > self.limit_kmh:
                    return {
                        "rule": "speeding", "start_time": round(entry[1], 2),
                        "time": round(crossing, 2), "speed_kmh": round(speed, 1),
                        "limit_kmh": self.limit_kmh,
                    }
        return None
