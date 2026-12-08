"""Alerts for pipeline failures and data anomalies, by email and to a Slack channel.

Each channel is configured from environment variables (put them in `.env`, which the Airflow
containers load) and is off until set. An alert goes to every channel that is on.

Email, over plain ``smtplib``:

    PRIMER_ALERT_EMAILS       comma-separated recipients; email is off while this is empty
    PRIMER_SMTP_HOST          default smtp.gmail.com
    PRIMER_SMTP_PORT          default 587 (STARTTLS); 465 uses SSL
    PRIMER_SMTP_USER          the sending account
    PRIMER_SMTP_PASSWORD      for Gmail, an app password (Google account → Security → App passwords)
    PRIMER_ALERT_FROM         default PRIMER_SMTP_USER

Slack, through an incoming webhook (the channel's app → Incoming Webhooks):

    PRIMER_SLACK_WEBHOOK_URL  https://hooks.slack.com/services/...; Slack is off while this is empty.
                              A secret: anyone with it can post to the channel, so it is never logged.

When every channel is off, or sending fails, the alert is logged instead. An alert never raises:
a broken mail server or webhook must not fail a pipeline task or hide the error being reported.
"""

from __future__ import annotations

import json
import logging
import os
import smtplib
import ssl
import urllib.request
from dataclasses import dataclass, field
from email.message import EmailMessage
from typing import Any

log = logging.getLogger(__name__)

SUBJECT_PREFIX = "[primer]"
#: Slack shows long messages collapsed, and an anomaly list can run to pages: past this many characters
#: the Slack copy is cut. The email and the task log keep the whole text.
SLACK_MAX_CHARS = 3000


@dataclass(frozen=True)
class EmailConfig:
    recipients: tuple[str, ...]
    host: str = "smtp.gmail.com"
    port: int = 587
    user: str = ""
    password: str = ""
    sender: str = ""

    @classmethod
    def from_env(cls) -> EmailConfig:
        env = os.environ
        user = env.get("PRIMER_SMTP_USER", "").strip()
        return cls(
            recipients=tuple(r.strip() for r in env.get("PRIMER_ALERT_EMAILS", "").split(",") if r.strip()),
            host=env.get("PRIMER_SMTP_HOST", "").strip() or cls.host,
            port=int(env.get("PRIMER_SMTP_PORT", "").strip() or cls.port),
            user=user,
            password=env.get("PRIMER_SMTP_PASSWORD", ""),
            sender=env.get("PRIMER_ALERT_FROM", "").strip() or user,
        )

    @property
    def enabled(self) -> bool:
        return bool(self.recipients and self.sender)


@dataclass(frozen=True)
class SlackConfig:
    webhook_url: str = field(default="", repr=False)  # a secret: kept out of reprs and logs

    @classmethod
    def from_env(cls) -> SlackConfig:
        return cls(webhook_url=os.environ.get("PRIMER_SLACK_WEBHOOK_URL", "").strip())

    @property
    def enabled(self) -> bool:
        return bool(self.webhook_url)


def send_alert(subject: str, body: str, config: EmailConfig | None = None,
               slack: SlackConfig | None = None) -> bool:
    """Send ``body`` to every alert channel that is on: email and Slack. Returns True if any delivered it.

    Never raises: bad settings (a non-numeric port, a newline in a header, a non-ASCII password, a
    webhook that isn't https) and server failures are logged together with the alert, so a channel
    that fails never stops the other.
    """
    subject = f"{SUBJECT_PREFIX} {subject}"
    slack = slack or SlackConfig.from_env()
    emailed = _email(subject, body, config)
    posted = _post_to_slack(subject, body, slack) if slack.enabled else False
    if emailed is None and not slack.enabled:
        log.warning("Alerts are off (set PRIMER_ALERT_EMAILS and PRIMER_SMTP_USER for email, or "
                    "PRIMER_SLACK_WEBHOOK_URL for Slack). Alert: %s\n%s", subject, body)
    return bool(emailed) or posted


def _email(subject: str, body: str, config: EmailConfig | None) -> bool | None:
    """Email the alert. True if sent, False if it failed (logged with the alert), None if email is off."""
    try:
        config = config or EmailConfig.from_env()
    except Exception:  # logged with the traceback: an alert must never fail the task
        log.exception("Email alert settings are invalid. Alert: %s\n%s", subject, body)
        return False
    if not config.enabled:
        return None

    try:
        msg = EmailMessage()
        msg["Subject"], msg["From"], msg["To"] = subject, config.sender, ", ".join(config.recipients)
        msg.set_content(body)
        if config.port == 465:
            server: smtplib.SMTP = smtplib.SMTP_SSL(config.host, config.port, timeout=30,
                                                    context=ssl.create_default_context())
        else:
            server = smtplib.SMTP(config.host, config.port, timeout=30)
        with server:  # entered before STARTTLS, so a failed handshake still closes the connection
            if config.port != 465:
                server.starttls(context=ssl.create_default_context())
            if config.user:
                server.login(config.user, config.password)
            refused = server.send_message(msg)
    except Exception:  # not just OSError/SMTPException: an alert must never fail the task
        log.exception("Could not send alert email via %s:%s. Alert: %s\n%s",
                      config.host, config.port, subject, body)
        return False
    if refused:
        log.error("Alert email refused for %s: %s", ", ".join(refused), subject)
    log.info("Alert emailed to %s: %s", ", ".join(r for r in config.recipients if r not in refused), subject)
    return True


def slack_message(subject: str, body: str) -> dict[str, str]:
    """The webhook payload: the subject in bold, the body as a code block so aligned lists stay aligned.

    ``&``, ``<`` and ``>`` are escaped, as Slack requires, so text like ``<NA>`` isn't read as a link
    or a mention, and a body past ``SLACK_MAX_CHARS`` is cut with a note saying where the rest is.
    """
    if len(body) > SLACK_MAX_CHARS:
        body = body[:SLACK_MAX_CHARS].rstrip() + "\n… (cut here; the email and the task log have it all)"

    def escape(text: str) -> str:
        return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")

    body = escape(body).replace("```", "'''")  # a fence inside the body would end the code block
    return {"text": f"*{escape(subject)}*\n```\n{body}\n```"}


def _post_to_slack(subject: str, body: str, config: SlackConfig) -> bool:
    """Post the alert to the Slack webhook. True if Slack accepted it; failures are logged with the alert."""
    if not config.webhook_url.startswith("https://"):
        log.error("PRIMER_SLACK_WEBHOOK_URL must be an https:// URL; not posting to it. Alert: %s\n%s",
                  subject, body)
        return False
    request = urllib.request.Request(
        config.webhook_url, data=json.dumps(slack_message(subject, body)).encode("utf-8"),
        headers={"Content-Type": "application/json"}, method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=10) as response:
            response.read()
    # Any error, not just URLError: an alert must never fail the task. No traceback (log.exception): the
    # URL is a secret, so only the error's type and its message, with the URL masked, are logged.
    except Exception as exc:  # noqa: BLE001
        reason = str(exc).replace(config.webhook_url, "<PRIMER_SLACK_WEBHOOK_URL>")
        log.error("Could not post the alert to Slack (%s: %s). Alert: %s\n%s",
                  type(exc).__name__, reason, subject, body)
        return False
    log.info("Alert posted to Slack: %s", subject)
    return True


def task_failure_body(context: dict[str, Any]) -> tuple[str, str]:
    """Subject and body for a failed Airflow task, from its callback context."""
    ti = context["ti"]
    task = f"{ti.dag_id}.{ti.task_id}"
    lines = [
        f"Task:   {task}",
        f"Run:    {context.get('run_id')}",
        f"Try:    {getattr(ti, 'try_number', '?')}",
    ]
    if url := getattr(ti, "log_url", None):
        lines.append(f"Logs:   {url}")
    if (exc := context.get("exception")) is not None:
        # str(), not repr(): a multi-line message (the anomaly list) must stay readable.
        lines += ["", f"Error:  {type(exc).__name__}", "", str(exc)]
    return f"Task failed: {task}", "\n".join(lines)


def notify_task_failure(context: dict[str, Any]) -> None:
    """Airflow ``on_failure_callback``: log the failure and send it to every alert channel that is on."""
    subject, body = task_failure_body(context)
    log.error("%s\n%s", subject, body)
    send_alert(subject, body)
