"""A fake of the parts of the FPL API with an entry's chips."""

from airsenal.remote.errors import RemoteError


class ChipFetcher:
    """An entry's chips, from the logged in API or its public history."""

    def __init__(self, names=(), active=None, history=None, logged_in=True):
        self.names = list(names)
        self.active = active
        self.history = history
        self.logged_in = logged_in

    def get_chips(self, fpl_team_id=None):  # noqa: ARG002
        if not self.logged_in:
            msg = "log in"
            raise RemoteError(msg)
        chips = [{"name": n, "status_for_entry": "available"} for n in self.names]
        if self.active:
            chips.append({"name": self.active, "status_for_entry": "active"})
        return chips

    def get_available_chips(self, fpl_team_id=None):
        return [
            chip["name"]
            for chip in self.get_chips(fpl_team_id)
            if chip["status_for_entry"] == "available"
        ]

    def get_fpl_team_history_data(self, fpl_team_id=None):  # noqa: ARG002
        if self.history is None:
            msg = "down"
            raise RemoteError(msg)
        return {"chips": self.history}
