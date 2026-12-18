"""Panel's optional unlocked frame writer."""

import asyncio


def _panel_unlocked():
    """A :class:`_PanelUnlocked` if Panel writes the changes made in a locked Bokeh callback
    without the document lock, else None.

    From Panel 1.11 on, changes made inside ``unlocked()`` in a callback Bokeh runs on a worker
    thread with the lock held are serialised there and written from the event loop, so Bokeh
    releases the lock when the callback returns. Panel 1.10 hands them back to Bokeh, which
    writes them before it releases the lock, as without ``unlocked``.
    """
    try:
        import panel
        from packaging.version import Version
        from panel.io import document
    except ImportError:
        return None
    if Version(panel.__version__).release < (1, 11):
        return None
    if not all(hasattr(document, name) for name in ("unlocked", "_WRITE_EVENTS", "_WRITE_LOCK")):
        return None
    return _PanelUnlocked(document)


class _PanelUnlocked:
    """Panel's ``unlocked`` for ``DatashaderRenderer.on_aggregate_request``.

    Its events are collected rather than combined, so they are written in the order they were
    made. ``queued`` tells the renderer when Panel put the frame behind batches it is still
    writing, where the socket's write lock does not show when the frame has been written.
    """

    def __init__(self, document):
        self._document = document

    def __call__(self):
        return self._document.unlocked(policy="collect")

    def queued(self, doc):
        d = self._document
        with d._WRITE_LOCK:
            batches = d._WRITE_EVENTS.get(doc)
            if not batches:
                return None
            batch = batches[-1]

        async def written():
            # Panel's dispatcher removes a batch once it has written it.
            while not getattr(doc.session_context, "destroyed", True):
                with d._WRITE_LOCK:
                    if d._WRITE_EVENTS.get(doc) is not batches or not any(b is batch for b in batches):
                        return
                await asyncio.sleep(0.005)

        return written
