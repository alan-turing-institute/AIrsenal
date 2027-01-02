"""Tests for logging in to FPL, with a fake login server."""

import json
from types import SimpleNamespace

import pytest

from airsenal.remote import fpl_auth
from airsenal.remote.fpl_auth import (
    LOGIN_URLS,
    STANDARD_CONNECTION_ID,
    FPLAuth,
    generate_code_challenge,
)

LOGIN_PAGE = (
    '{"accessToken":"page-token"} <input type="hidden" name="state" value="the-state">'
)
START = LOGIN_URLS["start"]
STANDARD = LOGIN_URLS["login"].format(STANDARD_CONNECTION_ID)
CONNECTION = LOGIN_URLS["login"].format("connection-1")


def response(body, headers=None):
    text = body if isinstance(body, str) else json.dumps(body)
    return SimpleNamespace(
        status_code=200,
        text=text,
        content=text.encode(),
        headers=headers or {},
        json=lambda: json.loads(text),
    )


class LoginServer:
    """
    A session that answers each step of a login.

    Set an item of `answers` to change the response for a step. The URL for the second
    step is used twice, so is followed by the number of times it has been used.
    """

    def __init__(self):
        self.requests = []
        self.answers = {
            LOGIN_URLS["auth"]: response(LOGIN_PAGE),
            START: response({"interactionId": "interaction-1", "id": "id-1"}),
            f"{STANDARD} 1": response({"id": "id-2"}),
            f"{STANDARD} 2": response({"id": "id-3", "connectionId": "connection-1"}),
            CONNECTION: response({"dvResponse": "dv-1"}),
            LOGIN_URLS["resume"]: response(
                "", {"Location": "https://fantasy.premierleague.com/?a=b&code=abc&c=d"}
            ),
            LOGIN_URLS["token"]: response({"access_token": "team-token"}),
            LOGIN_URLS["me"]: response({"player": {"entry": 123}}),
        }

    def get(self, url, **kwargs):
        return self._answer(url, kwargs)

    def post(self, url, **kwargs):
        return self._answer(url, kwargs)

    def _answer(self, url, kwargs):
        self.requests.append((url, kwargs))
        if url == STANDARD:
            url = f"{url} {len(self.sent_to(url))}"
        return self.answers[url]

    def sent_to(self, url):
        return [kwargs for sent_url, kwargs in self.requests if sent_url == url]


@pytest.fixture
def server():
    return LoginServer()


@pytest.fixture
def auth(server):
    auth = FPLAuth(server)
    auth.FPL_LOGIN = "someone@example.com"
    auth.FPL_PASSWORD = "secret"
    return auth


@pytest.fixture
def answer_prompts(monkeypatch):
    """Answer the prompts with these, and return the settings that are saved."""

    def answer(*answers, password="typed-password"):
        remaining = iter(answers)
        saved = {}
        monkeypatch.setattr("builtins.input", lambda _prompt: next(remaining))
        monkeypatch.setattr(fpl_auth.getpass, "getpass", lambda _prompt: password)
        monkeypatch.setattr(fpl_auth, "save_env", saved.__setitem__)
        return saved

    return answer


def test_login_uses_token_for_later_requests(auth, server):
    auth.login()

    assert auth.logged_in
    assert not auth.login_failed
    assert auth.headers == {"X-API-Authorization": "Bearer team-token"}
    (me,) = server.sent_to(LOGIN_URLS["me"])
    assert me["headers"] == auth.headers


def test_each_step_uses_values_from_the_last(auth, server):
    auth.login()

    assert server.sent_to(START)[0]["headers"]["Authorization"] == "Bearer page-token"
    first, second = server.sent_to(STANDARD)
    assert (first["json"]["id"], second["json"]["id"]) == ("id-1", "id-2")
    assert first["headers"] == second["headers"] == {"interactionId": "interaction-1"}
    assert server.sent_to(CONNECTION)[0]["json"]["id"] == "id-3"
    assert server.sent_to(LOGIN_URLS["resume"])[0]["data"] == {
        "dvResponse": "dv-1",
        "state": "the-state",
    }
    assert server.sent_to(LOGIN_URLS["token"])[0]["data"]["code"] == "abc"


def test_code_challenge_matches_verifier(auth, server):
    """The server checks that these match before giving us a token."""
    auth.login()

    challenge = server.sent_to(LOGIN_URLS["auth"])[0]["params"]["code_challenge"]
    verifier = server.sent_to(LOGIN_URLS["token"])[0]["data"]["code_verifier"]
    assert challenge == generate_code_challenge(verifier)


def test_code_challenge():
    """The example from RFC 7636, appendix B."""
    verifier = "dBjftJeZ4CVP-mB92K27uhbUJU1p1r_wW1gFWFOEjXk"
    expected = "E9Melhoa2OwvFrEMTJguCHaoeK1t8URWbuGJSstw-cM"
    assert generate_code_challenge(verifier) == expected


def test_password_is_only_sent_once(auth, server):
    auth.login()

    sent = [url for url, kwargs in server.requests if "secret" in str(kwargs)]
    assert sent == [STANDARD]


@pytest.mark.parametrize(
    ("step", "answer", "message"),
    [
        (LOGIN_URLS["auth"], "", "access token"),
        (LOGIN_URLS["auth"], '"accessToken":"page-token"', "extract state"),
        (START, "not json", "interaction ID"),
        (f"{STANDARD} 1", {}, "Post 1 Failed"),
        # this is what happens if the password is wrong
        (f"{STANDARD} 2", {"id": "id-3"}, "Post 2 Failed"),
        (CONNECTION, {}, "Post 3 Failed"),
        (LOGIN_URLS["resume"], "", "auth code"),
        (LOGIN_URLS["token"], {"error": "invalid"}, "retrieve access token"),
        (LOGIN_URLS["me"], {"detail": "no"}, "team data retrieval failed"),
    ],
)
def test_failed_step_is_logged_and_not_tried_again(
    auth, server, caplog, step, answer, message
):
    """AIrsenal continues without a login, so there is a warning and no error."""
    server.answers[step] = response(answer)

    auth.login()

    assert not auth.logged_in
    assert auth.login_failed
    assert message in caplog.text
    assert "secret" not in caplog.text

    n_requests = len(server.requests)
    auth.login()
    assert len(server.requests) == n_requests
    assert "login previously failed" in caplog.text


def test_only_logs_in_once(auth, server):
    auth.login()
    n_requests = len(server.requests)
    auth.login()
    assert len(server.requests) == n_requests


def test_login_can_be_declined(auth, server, answer_prompts):
    auth.FPL_PASSWORD = None
    answer_prompts("n")

    auth.login()

    assert auth.login_failed
    assert server.requests == []


@pytest.mark.parametrize("save", ["y", "n"])
def test_missing_credentials_are_asked_for(auth, server, answer_prompts, save):
    """They are only saved if the user agrees, and invalid answers are asked again."""
    auth.FPL_LOGIN = None
    saved = answer_prompts("maybe", "Y", "typed@example.com", save)

    auth.login()

    assert auth.logged_in
    parameters = server.sent_to(STANDARD)[1]["json"]["parameters"]
    assert parameters["username"] == "typed@example.com"
    assert parameters["password"] == "typed-password"
    assert saved == (
        {"FPL_LOGIN": "typed@example.com", "FPL_PASSWORD": "typed-password"}
        if save == "y"
        else {}
    )
