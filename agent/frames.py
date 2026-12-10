"""Camera frames. Only the newest frame matters, so older ones are replaced."""
import time


class FrameStore:
    """A one-slot buffer: a new frame replaces the old one.

    That is the server's backpressure for video: if nothing reads frames for a
    while, stale ones are dropped instead of queuing up. Phase 2 will replace
    this with keyframe selection.
    """

    def __init__(self):
        self.latest = None        # newest JPEG bytes
        self.latest_t = 0.0       # when it arrived (monotonic)
        self.received = 0         # frames since the last summary
        self.bytes = 0

    def put(self, jpeg: bytes):
        self.latest = jpeg
        self.latest_t = time.monotonic()
        self.received += 1
        self.bytes += len(jpeg)

    def take_stats(self):
        """Return and reset the counters for the transport summary."""
        stats = (self.received, self.bytes)
        self.received = 0
        self.bytes = 0
        return stats
