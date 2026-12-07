"""Keep strategy data on the server; the signed cookie contains only its ID.

Deployments spanning multiple hosts must point SESSION_STORAGE_ROOT at a shared
volume, using the same FLASK_SECRET_KEY on each host. A persistent volume also
keeps strategies, historical inputs, and reports across application restarts.
"""

import os
import fcntl
from pathlib import Path
import re
import tempfile
import uuid

from flask import request
from flask.sessions import SecureCookieSessionInterface


class FileSessionInterface(SecureCookieSessionInterface):
    def _session_path(self, app, sid):
        return Path(app.config["SESSION_STORAGE_ROOT"]) / sid / "session.json"

    def open_session(self, app, request):
        if "amg.session" in request.environ:
            return request.environ["amg.session"]
        cookie_session = super().open_session(app, request)
        if cookie_session is None:
            return None
        sid = cookie_session.get("sid")
        if not isinstance(sid, str) or not re.fullmatch(r"[0-9a-f]{32}", sid):
            sid = uuid.uuid4().hex
        path = self._session_path(app, sid)
        path.parent.mkdir(parents=True, exist_ok=True)
        lock = (path.parent / "session.lock").open("a")
        request.environ["amg.session_lock"] = lock
        # Serialize requests for the same strategy across threads and workers.
        # Atomic writes alone would still allow two submissions to lose a leg.
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            data = self.serializer.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            # Preserve existing cookie-based sessions during the transition.
            data = dict(cookie_session)
        data["sid"] = sid
        stored_session = self.session_class(data)
        stored_session.modified = cookie_session.modified or dict(cookie_session) != {"sid": sid}
        request.environ["amg.session"] = stored_session
        return stored_session

    def release_session(self, exception=None):
        lock = request.environ.pop("amg.session_lock", None)
        if lock is not None:
            lock.close()

    def save_session(self, app, session, response):
        if session.accessed:
            response.vary.add("Cookie")
        if not self.should_set_cookie(app, session):
            return
        sid = session["sid"]
        path = self._session_path(app, sid)
        path.parent.mkdir(parents=True, exist_ok=True)
        # Atomic replacement keeps other Gunicorn workers from reading partial JSON.
        fd, temporary_path = tempfile.mkstemp(dir=path.parent, prefix=".session-")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as output:
                output.write(self.serializer.dumps(dict(session)))
            os.replace(temporary_path, path)
        finally:
            if os.path.exists(temporary_path):
                os.unlink(temporary_path)
        # HTTPS embeds need SameSite=None. Partitioning keeps the strategy
        # available even when the browser blocks ordinary third-party cookies.
        # Hosted TLS termination commonly forwards the original scheme.
        secure = (self.get_cookie_secure(app) or request.is_secure
                  or request.headers.get("X-Forwarded-Proto", "").split(",")[0].strip() == "https")
        response.set_cookie(
            self.get_cookie_name(app),
            self.get_signing_serializer(app).dumps({"sid": sid}),
            expires=self.get_expiration_time(app, session),
            httponly=self.get_cookie_httponly(app),
            domain=self.get_cookie_domain(app),
            path=self.get_cookie_path(app),
            secure=secure,
            samesite="None" if secure else "Lax",
            partitioned=secure,
        )
        response.vary.add("Cookie")
