"""Distribui eventos (result, log, vitals) para os navegadores conectados em /events."""
import collections
import threading

try:
    import queue
except ImportError:  # pragma: no cover
    import Queue as queue  # noqa: N813


class EventHub(object):
    def __init__(self, history=50):
        self._lock = threading.Lock()
        self._subscribers = []
        self._results = collections.deque(maxlen=history)
        self._logs = collections.deque(maxlen=200)
        self._vitals = None

    def publish(self, kind, data):
        with self._lock:
            if kind == "result":
                self._results.append(data)
            elif kind == "log":
                self._logs.append(data)
            elif kind == "vitals":
                self._vitals = data
            subscribers = list(self._subscribers)
        for q in subscribers:
            q.put((kind, data))

    def subscribe(self):
        """Fila nova, já com o histórico: resultados (antigos primeiro), últimas linhas do log e os sinais vitais."""
        q = queue.Queue()
        with self._lock:
            for r in self._results:
                q.put(("result", r))
            for line in self._logs:
                q.put(("log", line))
            if self._vitals is not None:
                q.put(("vitals", self._vitals))
            self._subscribers.append(q)
        return q

    def unsubscribe(self, q):
        with self._lock:
            if q in self._subscribers:
                self._subscribers.remove(q)
