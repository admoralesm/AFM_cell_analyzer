"""Low-overhead, session-local timing for Streamlit operations."""
import contextlib
import inspect
import time


def duration(seconds):
    seconds = max(0, int(round(seconds)))
    minutes, seconds = divmod(seconds, 60)
    hours, minutes = divmod(minutes, 60)
    return (f"{hours}h {minutes:02d}m {seconds:02d}s" if hours else
            f"{minutes}m {seconds:02d}s" if minutes else f"{seconds}s")


@contextlib.contextmanager
def timed_spinner(ui, text):
    start = time.monotonic()
    kwargs = {}
    if 'show_time' in inspect.signature(ui.spinner).parameters:
        kwargs['show_time'] = True
    with ui.spinner(text, **kwargs):
        yield
    ui.caption(f"Elapsed: {duration(time.monotonic() - start)}")


class TimedProgress:
    """Estimate remaining work from observed progress, not video duration.

    The estimate is for the current measured phase, not final processing.
    UI messages are rate-limited; computation is never delayed.
    """
    def __init__(self, ui, value=0.0, text=None, clock=time.monotonic):
        self.ui, self.clock = ui, clock
        self.start = self.last = clock()
        self.base_time = self.start
        self.base = self.previous = self.fraction(value)
        self.label = text or 'Working…'
        self.bar = ui.progress(value, text=f'{self.label} · estimating time…')
        self.closed = False

    @staticmethod
    def fraction(value):
        return float(value) / 100 if isinstance(value, int) else float(value)

    def progress(self, value, text=None):
        now = self.clock()
        f = min(1., max(0., self.fraction(value)))
        if f < self.previous:
            self.base, self.base_time = f, now
        self.previous = f
        if now - self.last < .5 and f < 1.:
            return self
        self.last = now
        elapsed = now - self.start
        delta = f - self.base
        if f >= 1.:
            eta = 'finishing current stage…'
        elif delta >= .02 and now - self.base_time >= 2:
            eta = f'~{duration((now-self.base_time)*(1-f)/delta)} remaining in this stage'
        else:
            eta = 'estimating time…'
        self.bar.progress(value, text=f'{text or self.label} · {duration(elapsed)} elapsed · {eta}')
        return self

    def empty(self):
        if not self.closed:
            self.closed = True
            self.bar.empty()
            self.ui.caption(f'{self.label} — elapsed: {duration(self.clock()-self.start)}')
