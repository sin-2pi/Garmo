"""Pull Garmin Connect data into the local SQLite store."""
import json
import os
import shutil
from datetime import date, timedelta

# Force garth's telemetry off before it loads, regardless of ambient env. It's
# off by default (gated on this var), but we guarantee it — garmo never phones home.
os.environ["GARTH_TELEMETRY_ENABLED"] = "false"

from garminconnect import Garmin

from . import db

TOKENSTORE = os.path.expanduser(os.environ.get("GARMO_TOKENSTORE", "~/.garminconnect"))


def resume(tokenstore=TOKENSTORE):
    """Resume a cached session. Returns a logged-in Garmin, or None if no valid token.

    Try this first every run: once a token is cached, you never hit Garmin's
    login endpoint again, which is what avoids the 429 IP rate-limiting.
    """
    try:
        g = Garmin()
        g.login(tokenstore)  # resumes from cached OAuth tokens
        return g
    except Exception:
        return None


def sign_out(tokenstore=TOKENSTORE):
    """Delete the cached OAuth token so the account is fully logged out locally.

    The token is bearer access to your Garmin account until it expires; this wipes
    it on demand. Next sync will ask for email/password again.
    """
    shutil.rmtree(tokenstore, ignore_errors=True)


def start_login(email, password, tokenstore=TOKENSTORE):
    """Begin a fresh login. Returns (g, needs_mfa).

    needs_mfa is True when Garmin wants an MFA code — keep `g` and pass it (with
    the code) to finish_mfa. The MFA state lives on g itself, not in a returned
    value: garminconnect 0.3.6 returns client_state=None and stashes it on g.client.
    """
    if not email or not password:
        raise RuntimeError("No cached Garmin session — provide email and password.")
    # retry_attempts=1: don't multiply login requests per click — repeated
    # retries are what escalate Garmin's 429 IP block. ponytail: bump if a
    # single flaky attempt becomes a real problem.
    g = Garmin(email=email, password=password, return_on_mfa=True, retry_attempts=1)
    # Use only the SSO embed-widget strategy: it's the one login path with no clientId,
    # so Garmin's per-account 429 (which kills mobile/portal since ~Mar 2026) doesn't apply.
    # ponytail: drop this skip to restore the full fallback chain if Garmin lifts the block.
    g.client.skip_strategies = {"mobile+cffi", "mobile+requests", "portal+cffi", "portal+requests"}
    result, _ = g.login(tokenstore)  # return_on_mfa -> never blocks on input()
    if result == "needs_mfa":
        return g, True
    # return_on_mfa makes login() return early WITHOUT its own token dump, so persist
    # it here — otherwise every Sync re-hits Garmin SSO and earns a 429 IP block.
    g.client.dump(os.path.expanduser(tokenstore))
    return g, False


def finish_mfa(g, mfa_code, tokenstore=TOKENSTORE):
    """Complete an MFA login with the emailed/SMS code, then cache the token."""
    g.resume_login(None, mfa_code)  # client_state arg is ignored; MFA state is on g.client
    g.client.dump(os.path.expanduser(tokenstore))  # resume_login doesn't persist
    return g


def _num(x):
    try:
        return None if x is None else int(x)
    except (TypeError, ValueError):
        return None


def _daily_row(g, cdate):
    stats = {}
    sleep = {}
    try:
        stats = g.get_stats(cdate) or {}
    except Exception:
        pass
    try:
        sleep = (g.get_sleep_data(cdate) or {}).get("dailySleepDTO", {}) or {}
    except Exception:
        pass
    score = (sleep.get("sleepScores") or {}).get("overall", {}).get("value")
    return {
        "date": cdate,
        "steps": _num(stats.get("totalSteps")),
        "resting_hr": _num(stats.get("restingHeartRate")),
        "sleep_seconds": _num(sleep.get("sleepTimeSeconds")),
        "sleep_score": _num(score),
        "stress_avg": _num(stats.get("averageStressLevel")),
        "body_battery": _num(stats.get("bodyBatteryMostRecentValue")),
        "raw": json.dumps(stats),
    }


def _activity_row(a):
    return {
        "activity_id": a.get("activityId"),
        "date": (a.get("startTimeLocal") or "")[:10],
        "type": (a.get("activityType") or {}).get("typeKey"),
        "duration_s": a.get("duration"),
        "distance_m": a.get("distance"),
        "avg_hr": _num(a.get("averageHR")),
        "max_hr": _num(a.get("maxHR")),
        "calories": a.get("calories"),
        "raw": json.dumps(a),
    }


def sync(conn, g, days=30):
    """Pull the last `days` of daily metrics + activities. Returns (#days, #activities)."""
    today = date.today()
    n_days = 0
    for i in range(days):
        cdate = (today - timedelta(days=i)).isoformat()
        db.upsert_daily(conn, _daily_row(g, cdate))
        n_days += 1
    start = (today - timedelta(days=days)).isoformat()
    acts = g.get_activities_by_date(start, today.isoformat()) or []
    for a in acts:
        if a.get("activityId") is not None:
            db.upsert_activity(conn, _activity_row(a))
    return n_days, len(acts)
