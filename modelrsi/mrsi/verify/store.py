"""Version history as an append-only, hash-chained event log. State is always rebuilt from the log, so a crash cannot
leave it half-updated, and an altered line is detected.

Two pointers: `certified` moves only on a certificate; `exploratory` may include uncertified edits."""
import json
import os

from .spec import digest

STATUS = ("candidate", "screened", "probation", "certified", "rejected", "inconclusive", "rolled_back")
MAX_STACK = 5


class StoreError(RuntimeError):
    pass


class EventLog:
    def __init__(self, path):
        self.path, self.rows, self.head = path, [], "0" * 64
        if os.path.exists(path):
            raw = open(path, "rb").read()
            whole = raw[:raw.rfind(b"\n") + 1]
            if len(whole) < len(raw):  # half-written last line from a crash: it was never acknowledged
                with open(path, "r+b") as f:
                    f.truncate(len(whole))
            for line in whole.decode().splitlines():
                r = json.loads(line)
                h = r.pop("hash")
                if r["prev"] != self.head or digest(r) != h:
                    raise StoreError("event log was altered")
                self.head = h
                self.rows.append(r)

    def append(self, event, /, **data):
        r = {"i": len(self.rows), "kind": event, "prev": self.head, "data": json.loads(json.dumps(data))}
        h = digest(r)
        with open(self.path, "a") as f:
            f.write(json.dumps({**r, "hash": h}) + "\n")
            f.flush()
            os.fsync(f.fileno())
        self.rows.append(r)
        self.head = h
        return r


class VersionStore:
    def __init__(self, log, base):
        self.log, self.v, self.certified, self.exploratory = log, {}, None, None
        for r in log.rows:
            self._apply(r)
        if self.certified is None:
            self._do("root", system=base)
        elif digest(self.v["v0"]["system"]) != digest(base):
            raise StoreError("log belongs to another starting system")

    def _do(self, event, /, **data):
        self._apply(self.log.append(event, **data))

    def _apply(self, r):
        k, d = r["kind"], r["data"]
        if k == "root":
            self.v["v0"] = {"system": d["system"], "parent": None, "status": "certified", "edit": None, "why": "starting system"}
            self.certified = self.exploratory = "v0"
        elif k == "propose":
            self.v[d["id"]] = {"system": d["system"], "parent": d["parent"], "status": "candidate", "edit": d["edit"], "why": ""}
        elif k == "status":
            self.v[d["id"]].update(status=d["status"], why=d["why"])
            if d["status"] == "screened":
                self.exploratory = d["id"]
            elif d["status"] == "certified":
                self.certified = self.exploratory = d["id"]
        elif k == "rollback":
            for i in d["ids"]:
                self.v[i].update(status="rolled_back", why=d["why"])
            self.certified, self.exploratory = d["certified"], d["to"]

    # ---- queries
    def system(self, vid):
        return json.loads(json.dumps(self.v[vid]["system"]))

    def stack(self):
        """Uncertified versions between the certified and the exploratory pointer, oldest first."""
        out, i = [], self.exploratory
        while i != self.certified:
            out.append(i)
            i = self.v[i]["parent"]
        return out[::-1]

    def certified_chain(self):
        out, i = [], self.certified
        while i is not None:
            if self.v[i]["status"] == "certified":
                out.append(i)
            i = self.v[i]["parent"]
        return out[::-1]

    # ---- transitions
    def propose(self, system, edit):
        if len(self.stack()) >= MAX_STACK:
            raise StoreError(f"{MAX_STACK} uncertified edits are stacked: certify or roll back first")
        vid = f"v{len(self.v)}"
        self._do("propose", id=vid, system=system, parent=self.exploratory, edit=edit)
        return vid

    ALLOWED = {"candidate": ("screened", "rejected", "inconclusive"), "screened": ("probation",), "probation": ("certified",)}

    def set(self, vid, status, why=""):
        old = self.v[vid]
        if status not in self.ALLOWED.get(old["status"], ()):
            raise StoreError(f"{vid}: {old['status']} -> {status} is not allowed")
        if status == "screened" and old["parent"] != self.exploratory:
            raise StoreError(f"{vid} was built on a version that is no longer current")
        if status in ("probation", "certified") and vid != self.exploratory:
            raise StoreError("only the exploratory head can advance")
        self._do("status", id=vid, status=status, why=why)

    def rollback(self, why, to=None):
        """Default: drop the uncertified stack. `to`: an earlier certified version, dropping everything above it."""
        to = to or self.certified
        if to not in self.certified_chain():
            raise StoreError("can only roll back to a certified ancestor")
        ids, i = [], self.exploratory
        while i != to:
            ids.append(i)
            i = self.v[i]["parent"]
        self._do("rollback", ids=ids, to=to, certified=to, why=why)
        return ids
