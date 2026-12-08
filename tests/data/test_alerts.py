"""Alerts, against a fake SMTP server and a fake Slack webhook: nothing is ever sent."""

import io
import json
import smtplib
import urllib.error
import urllib.request
from types import SimpleNamespace
from typing import ClassVar

import pytest

from primer.data import alerts


class FakeSMTP:
    """Same constructor as ``smtplib.SMTP``, which takes no ``context`` (only SMTP_SSL does)."""

    sent: ClassVar[list] = []
    instances: ClassVar[list] = []

    def __init__(self, host, port, timeout=None):
        self.host, self.port, self.calls = host, port, []
        FakeSMTP.instances.append(self)

    def starttls(self, context=None):
        self.calls.append("starttls")

    def login(self, user, password):
        password.encode("ascii")   # like SMTP.auth: a non-ASCII password raises UnicodeEncodeError
        self.calls.append(("login", user))

    def send_message(self, msg):
        FakeSMTP.sent.append(msg)
        return {}

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.calls.append("closed")
        return False


class FakeSMTPSSL(FakeSMTP):
    def __init__(self, host, port, timeout=None, context=None):
        super().__init__(host, port, timeout)


@pytest.fixture
def smtp(monkeypatch):
    FakeSMTP.sent, FakeSMTP.instances = [], []
    monkeypatch.setattr(smtplib, "SMTP", FakeSMTP)
    monkeypatch.setattr(smtplib, "SMTP_SSL", FakeSMTPSSL)
    for var in ("PRIMER_ALERT_EMAILS", "PRIMER_SMTP_HOST", "PRIMER_SMTP_PORT", "PRIMER_SMTP_USER",
                "PRIMER_SMTP_PASSWORD", "PRIMER_ALERT_FROM"):
        monkeypatch.delenv(var, raising=False)
    return FakeSMTP


def configure(monkeypatch, **extra):
    env = {"PRIMER_ALERT_EMAILS": "a@example.com, b@example.com", "PRIMER_SMTP_USER": "bot@example.com",
           "PRIMER_SMTP_PASSWORD": "x", **extra}
    for k, v in env.items():
        monkeypatch.setenv(k, v)


def test_off_until_recipients_are_set(smtp, caplog):
    assert not alerts.EmailConfig.from_env().enabled
    assert alerts.send_alert("hello", "body") is False
    assert smtp.instances == []                      # never connects
    assert "Alerts are off" in caplog.text and "[primer] hello" in caplog.text


def test_sends_over_starttls_by_default(smtp, monkeypatch):
    configure(monkeypatch)
    assert alerts.send_alert("Data drift: 2 warnings", "details") is True
    [server] = smtp.instances
    assert (server.host, server.port) == ("smtp.gmail.com", 587)
    assert server.calls == ["starttls", ("login", "bot@example.com"), "closed"]
    [msg] = smtp.sent
    assert msg["Subject"] == "[primer] Data drift: 2 warnings"
    assert msg["To"] == "a@example.com, b@example.com" and msg["From"] == "bot@example.com"
    assert msg.get_content().strip() == "details"


def test_port_465_uses_ssl_without_starttls(smtp, monkeypatch):
    configure(monkeypatch, PRIMER_SMTP_PORT="465", PRIMER_SMTP_HOST="mail.example.com",
              PRIMER_ALERT_FROM="primer@example.com")
    assert alerts.send_alert("s", "b")
    [server] = smtp.instances
    assert (server.host, server.port) == ("mail.example.com", 465)
    assert "starttls" not in server.calls
    assert smtp.sent[0]["From"] == "primer@example.com"


def test_a_broken_mail_server_never_raises(smtp, monkeypatch, caplog):
    configure(monkeypatch)

    def refuse(self, user, password):
        raise smtplib.SMTPAuthenticationError(535, b"bad credentials")

    monkeypatch.setattr(FakeSMTP, "login", refuse)
    assert alerts.send_alert("s", "the alert text") is False
    assert "Could not send alert email" in caplog.text and "the alert text" in caplog.text


def test_an_unreachable_mail_server_never_raises(smtp, monkeypatch, caplog):
    configure(monkeypatch)

    def unreachable(self, host, port, timeout=None):
        raise ConnectionRefusedError(111, "Connection refused")   # an OSError, not an SMTPException

    monkeypatch.setattr(FakeSMTP, "__init__", unreachable)
    assert alerts.send_alert("s", "the alert text") is False
    assert "Could not send alert email" in caplog.text and "the alert text" in caplog.text


def test_a_failed_starttls_still_closes_the_connection(smtp, monkeypatch):
    configure(monkeypatch)

    def fail(self, context=None):
        raise smtplib.SMTPNotSupportedError("STARTTLS extension not supported by server.")

    monkeypatch.setattr(FakeSMTP, "starttls", fail)
    assert alerts.send_alert("s", "b") is False
    [server] = smtp.instances
    assert server.calls == ["closed"]


@pytest.mark.parametrize("env", [
    {"PRIMER_SMTP_PORT": "587  # starttls"},           # a trailing comment in .env: int() raises
    {"PRIMER_ALERT_FROM": "bot@example.com\nBcc: x"},  # a header with a newline: EmailMessage raises
    {"PRIMER_SMTP_PASSWORD": "pässword"},               # non-ASCII: login raises UnicodeEncodeError
])
def test_bad_settings_are_logged_not_raised(smtp, monkeypatch, caplog, env):
    configure(monkeypatch, **env)
    assert alerts.send_alert("s", "the alert text") is False
    assert "the alert text" in caplog.text
    assert smtp.sent == []


def test_partly_refused_recipients_are_logged(smtp, monkeypatch, caplog):
    configure(monkeypatch)
    monkeypatch.setattr(FakeSMTP, "send_message", lambda self, msg: {"b@example.com": (550, b"no such user")})
    assert alerts.send_alert("s", "b") is True
    assert "refused for b@example.com" in caplog.text


def test_task_failure_callback_emails_the_failure(smtp, monkeypatch):
    configure(monkeypatch)
    ti = SimpleNamespace(
        dag_id="primer_data_pipeline",
        task_id="quickdraw.validate",
        try_number=1,
        log_url="http://localhost:8080/log",
    )
    alerts.notify_task_failure(
        {"ti": ti, "run_id": "manual__1", "exception": ValueError("3 rows without ids")}
    )
    [msg] = smtp.sent
    assert msg["Subject"] == "[primer] Task failed: primer_data_pipeline.quickdraw.validate"
    body = msg.get_content()
    assert "manual__1" in body and "3 rows without ids" in body and "http://localhost:8080/log" in body


def test_a_multi_line_error_stays_readable_in_the_email(smtp, monkeypatch):
    configure(monkeypatch)
    ti = SimpleNamespace(dag_id="primer_data_pipeline", task_id="check_data", try_number=1)
    error = RuntimeError("2 schema errors in the data.\n- ERROR drawings [label]: a\n- ERROR words: b")
    alerts.notify_task_failure({"ti": ti, "run_id": "r", "exception": error})
    body = smtp.sent[0].get_content()
    assert "\n- ERROR drawings [label]: a\n- ERROR words: b" in body and "\\n" not in body
    assert "Error:  RuntimeError" in body


# ------------------------------------------------------------------ Slack, against a fake webhook

WEBHOOK = "https://hooks.slack.com/services/T000/B000/not-a-real-secret"


class FakeWebhook:
    """Stands in for ``urllib.request.urlopen``: records each request, or raises ``error``."""

    def __init__(self):
        self.requests, self.error = [], None

    def __call__(self, request, timeout=None):
        if self.error is not None:
            raise self.error
        self.requests.append((request, timeout))
        return io.BytesIO(b"ok")

    @property
    def payloads(self):
        return [json.loads(r.data) for r, _ in self.requests]


@pytest.fixture
def webhook(monkeypatch, smtp):
    fake = FakeWebhook()
    monkeypatch.setattr(urllib.request, "urlopen", fake)
    return fake


def test_slack_is_off_until_its_webhook_is_set(webhook, caplog):
    assert not alerts.SlackConfig.from_env().enabled
    assert alerts.send_alert("hello", "body") is False
    assert webhook.requests == []


def test_slack_alone_posts_the_alert(webhook, monkeypatch, smtp):
    monkeypatch.setenv("PRIMER_SLACK_WEBHOOK_URL", WEBHOOK)
    assert alerts.send_alert("Data drift: 2 warnings", "drawings: 2 columns drifted") is True
    [(request, timeout)] = webhook.requests
    assert request.full_url == WEBHOOK and request.get_method() == "POST" and timeout == 10
    assert request.get_header("Content-type") == "application/json"
    expected = "*[primer] Data drift: 2 warnings*\n```\ndrawings: 2 columns drifted\n```"
    assert webhook.payloads == [{"text": expected}]
    assert smtp.instances == []                      # email is off: no connection


def test_an_alert_goes_to_email_and_slack_when_both_are_on(webhook, monkeypatch, smtp):
    configure(monkeypatch, PRIMER_SLACK_WEBHOOK_URL=WEBHOOK)
    assert alerts.send_alert("s", "the alert text") is True
    assert smtp.sent[0].get_content().strip() == "the alert text"
    assert "the alert text" in webhook.payloads[0]["text"]


def test_a_failing_webhook_never_raises_never_logs_its_url_and_still_emails(webhook, monkeypatch, smtp,
                                                                            caplog):
    configure(monkeypatch, PRIMER_SLACK_WEBHOOK_URL=WEBHOOK)
    webhook.error = urllib.error.HTTPError(WEBHOOK, 404, "Not Found", {}, None)
    assert alerts.send_alert("s", "the alert text") is True     # the email went
    assert len(smtp.sent) == 1
    assert "Could not post the alert to Slack (HTTPError" in caplog.text and "the alert text" in caplog.text
    assert "not-a-real-secret" not in caplog.text


def test_slack_alone_failing_reports_not_sent(webhook, monkeypatch, caplog):
    monkeypatch.setenv("PRIMER_SLACK_WEBHOOK_URL", WEBHOOK)
    webhook.error = urllib.error.URLError(OSError(11001, "getaddrinfo failed"))
    assert alerts.send_alert("s", "the alert text") is False
    assert "the alert text" in caplog.text and "not-a-real-secret" not in caplog.text


def test_an_error_that_quotes_the_webhook_url_is_logged_with_it_masked(webhook, monkeypatch, caplog):
    monkeypatch.setenv("PRIMER_SLACK_WEBHOOK_URL", WEBHOOK)
    webhook.error = ValueError(f"cannot reach {WEBHOOK}")
    assert alerts.send_alert("s", "the alert text") is False
    assert "cannot reach <PRIMER_SLACK_WEBHOOK_URL>" in caplog.text and "not-a-real-secret" not in caplog.text


def test_a_webhook_that_is_not_https_is_refused_without_a_request(webhook, monkeypatch, caplog):
    monkeypatch.setenv("PRIMER_SLACK_WEBHOOK_URL", "http://hooks.slack.com/services/T000/B000/x")
    assert alerts.send_alert("s", "the alert text") is False
    assert webhook.requests == []
    assert "must be an https:// URL" in caplog.text and "the alert text" in caplog.text


def test_the_webhook_url_stays_out_of_the_configs_repr(monkeypatch):
    monkeypatch.setenv("PRIMER_SLACK_WEBHOOK_URL", WEBHOOK)
    assert "not-a-real-secret" not in repr(alerts.SlackConfig.from_env())


def test_the_slack_message_escapes_control_characters_and_keeps_its_code_block():
    text = alerts.slack_message("1 < 2 & more", "label <NA> in a & b\n```not a fence```")["text"]
    assert text.startswith("*1 &lt; 2 &amp; more*\n```\n")
    assert "label &lt;NA&gt; in a &amp; b" in text and text.count("```") == 2 and text.endswith("\n```")


def test_a_long_body_is_cut_for_slack_only(webhook, monkeypatch, smtp):
    configure(monkeypatch, PRIMER_SLACK_WEBHOOK_URL=WEBHOOK)
    body = "\n".join(f"- ERROR dataset{i} [column]: out of range" for i in range(400))
    assert alerts.send_alert("400 schema errors", body)
    posted = webhook.payloads[0]["text"]
    assert len(posted) < alerts.SLACK_MAX_CHARS + 200 and "the email and the task log have it all" in posted
    assert smtp.sent[0].get_content().strip() == body       # the email keeps every line


def test_task_failure_callback_posts_the_failure_to_slack(webhook, monkeypatch):
    monkeypatch.setenv("PRIMER_SLACK_WEBHOOK_URL", WEBHOOK)
    ti = SimpleNamespace(dag_id="primer_data_pipeline", task_id="quickdraw.validate", try_number=1)
    alerts.notify_task_failure(
        {"ti": ti, "run_id": "manual__1", "exception": ValueError("3 rows without ids")}
    )
    [payload] = webhook.payloads
    assert payload["text"].startswith("*[primer] Task failed: primer_data_pipeline.quickdraw.validate*")
    assert "3 rows without ids" in payload["text"]
