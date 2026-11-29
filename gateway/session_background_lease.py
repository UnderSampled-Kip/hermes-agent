"""A native background worker's own claim on its session's approval surface.

The canonical approval path (``SessionAuthority.register_approval`` / ``respond``) is fenced to a RUNNING
execution generation, which is right for work a turn does. A native Claude sub-agent outlives the turn that
launched it, so when it later needs consent no generation is running and none may be borrowed (a newer turn's
generation is another conversation turn's). The lease is that worker's own fence: issued by the owning authority
while the launching generation is running, bound to the exact profile, session and launching generation, valid
until the worker ends, the session is stopped, the owner retires or the runtime drains. It adds no queue, waiter
or transport: prompts are the ordinary ``approval.request`` controls, answered by ``SessionAuthority.respond``
through the same capability and subscription checks, and the blocking wait is the ordinary gateway approval
waiter keyed by ``route``.
"""
from __future__ import annotations

import uuid

from persistence.core.errors import AuthorityRefusal


class BackgroundLease:
    def __init__(self, authority, session_id: str, generation: int, route: str):
        self.authority, self.session_id, self.generation = authority, session_id, generation
        self.id = uuid.uuid4().hex
        # Its own approval key: the lease's waiters never share a queue with, nor get woken by, the teardown
        # of a foreground turn's key.
        self.route = f"{route}#bg:{self.id[:12]}"
        self.revoked = False
        self.timeout_s = None  # the prompt countdown a local viewer shows, as for a foreground approval

    def valid(self) -> bool:
        authority = self.authority
        if self.revoked or authority.background_leases.get(self.id) is not self:
            return False
        if getattr(authority, "retired", False) or self.session_id not in authority.sessions:
            return False
        try:
            authority._require_admission_open()  # retiring or draining owners issue and honour nothing
        except AuthorityRefusal:
            return False
        return True

    def notify(self, approval_data: dict) -> None:
        """The waiter's notifier: publish the prompt as a canonical control, or raise (the waiter then denies
        as 'no approval surface', never as the user's refusal)."""
        self.authority.register_background_approval(self, approval_data, timeout_s=self.timeout_s)

    def revoke(self) -> None:
        self.authority.revoke_background_lease(self)
