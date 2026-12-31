"""Exceptions raised by the simulator."""

CAPACITY_REASONS = ('total_pad_overflow', 'maxg_overflow', 'max_keys_overflow',
                    'max_buckets_overflow')


class CapacityOverflow(RuntimeError):
    """An event exceeds one of the simulator's fixed capacities.

    Raised by the loader (``total_pad``) and by ``process_event`` (``maxg``,
    ``max_keys``, ``max_buckets``). It is the only exception
    ``production/run_batch.py`` skips an event for; any other exception fails
    the run.

    Parameters
    ----------
    reason : str
        Which capacity: one of ``CAPACITY_REASONS``.
    message : str
        What was exceeded and by how much.
    """

    def __init__(self, reason, message):
        if reason not in CAPACITY_REASONS:
            raise ValueError(f'unknown capacity overflow reason {reason!r}')
        super().__init__(message)
        self.reason = reason

    def __reduce__(self):
        return (type(self), (self.reason, str(self)))
