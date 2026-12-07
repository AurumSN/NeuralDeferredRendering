import logging
import threading
import time
import uuid

log = logging.getLogger("ml-service")

ACTIVE = ("queued", "running")


class JobNotFound(KeyError):
    pass


class JobBusy(RuntimeError):
    pass


class Job:
    def __init__(self, kind, request):
        self.id = uuid.uuid4().hex[:12]
        self.kind = kind
        self.request = request
        self.status = "queued"
        self.created_at = time.time()
        self.started_at = self.finished_at = None
        self.history = []
        self.epochs = request.get("epochs")
        self.result = None
        self.error = None
        self.stop = threading.Event()

    def add_epoch(self, rec):
        self.history.append(rec)

    def to_dict(self, with_history=True):
        d = {
            "id": self.id, "kind": self.kind, "status": self.status, "request": self.request,
            "created_at": self.created_at, "started_at": self.started_at, "finished_at": self.finished_at,
            "epoch": len(self.history), "epochs": self.epochs,
            "cancel_requested": self.stop.is_set(), "result": self.result, "error": self.error,
        }

        if with_history:
            d["history"] = list(self.history)

        return d


class JobManager:
    def __init__(self, keep=50):
        self._jobs, self._lock, self._keep = {}, threading.Lock(), keep

    def submit(self, kind, request, fn):
        with self._lock:
            busy = next((j for j in self._jobs.values() if j.status in ACTIVE), None)

            if busy is not None:
                raise JobBusy(f"job {busy.id} is still {busy.status}; wait for it or cancel it")

            job = Job(kind, request)
            self._jobs[job.id] = job
            self._evict()

        threading.Thread(target=self._run, args=(job, fn), name=f"job-{job.id}", daemon=True).start()

        return job

    def _evict(self):
        done = sorted((j for j in self._jobs.values() if j.status not in ACTIVE), key=lambda j: j.created_at)

        for j in done[:max(0, len(self._jobs) - self._keep)]:
            del self._jobs[j.id]

    def _run(self, job, fn):
        job.started_at, job.status = time.time(), "running"
        log.info("job %s (%s) started", job.id, job.kind)

        try:
            job.result = fn(job)
            job.status = "cancelled" if job.stop.is_set() and job.result.get("cancelled") else "done"
        except Exception as e:
            log.exception("job %s failed", job.id)
            job.error, job.status = f"{type(e).__name__}: {e}", "failed"

        job.finished_at = time.time()
        log.info("job %s -> %s", job.id, job.status)

    def get(self, job_id):
        try:
            return self._jobs[job_id]
        except KeyError:
            raise JobNotFound(job_id) from None

    def list(self):
        return sorted(self._jobs.values(), key=lambda j: j.created_at, reverse=True)

    def cancel(self, job_id):
        job = self.get(job_id)

        if job.status in ACTIVE:
            job.stop.set()

        return job

    def counts(self):
        out = {}

        for j in self._jobs.values():
            out[j.status] = out.get(j.status, 0) + 1

        return out
