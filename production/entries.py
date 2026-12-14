"""
Entry naming and identity attributes of production files (sensor, hits,
step_deposit, corr).

Format 4 (this version): step_deposit rows in step-file order with an explicit
``group`` column (volume groups numbered by first row); hits groups numbered per
plane (block position, no ``group_ids``); the corr file links them. Format 3:
``group_runs`` and volume-level hits ``group_ids``.

* ``config.attrs['format_version']`` is :data:`FORMAT_VERSION`.
* One group per event, named ``entry_NNNNNN``: NNNNNN is the entry's position
  in the file (0-based, input order), nothing more.  An event that was skipped
  (listed in the file's ``skipped`` group) leaves a gap.
* What the event *is* lives in attributes of the entry group:

  ``source_index``      which input file it came from: an index into
                        ``config/source_files``
  ``source_event_idx``  its index (row) within that input file
  ``event_id``          its identifier.  With dprod inputs (a step file
                        carrying ``/dprod/events``) this is the event id that
                        is unique within the production campaign; otherwise
                        the event's running index over all inputs plus
                        ``--event-id-offset``
  ``job_id``            dprod inputs only: the production job that generated
                        the event
  ``job_event``         dprod inputs only: the event's number within that job
"""

FORMAT_VERSION = 4


def entry_key(index):
    """Group name of entry *index*."""
    return f'entry_{int(index):06d}'


def entry_keys(f):
    """The file's entry group names, in entry order."""
    return sorted(k for k in f.keys() if k.startswith('entry_'))
