"""Admin daily report. Aggregates only: see app/services/insights.py for what is (and is not) in it."""
import hmac
import logging
from datetime import date, timedelta

from fastapi import APIRouter, Depends, Header, HTTPException, status

from app.core.config import get_settings
from app.core.deps import CurrentUser, rate_limit, require_admin
from app.services import insights

log = logging.getLogger("insights")
router = APIRouter(prefix="/admin/insights", tags=["admin"])


def _day(day: str | None) -> date:
    if not day:
        return insights.today_ist()
    try:
        d = date.fromisoformat(day)
    except ValueError:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, "day must be YYYY-MM-DD") from None
    if d > insights.today_ist() or d < insights.today_ist() - timedelta(days=365):
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, "day out of range")
    return d


@router.get("", dependencies=[Depends(rate_limit("insights", 30, 300))])
def report(day: str | None = None, admin: CurrentUser = Depends(require_admin)):
    d = _day(day)
    # Past days come from the saved copy when there is one (exactly what was true that day).
    return (d < insights.today_ist() and insights.saved(d)) or insights.build(d)


@router.get("/history")
def history(days: int = 60, admin: CurrentUser = Depends(require_admin)):
    return {"items": insights.history(min(max(days, 1), 366))}


@router.post("/snapshot", dependencies=[Depends(rate_limit("insights-cron", 6, 3600))])
def snapshot(x_cron_token: str | None = Header(default=None)):
    """Called once a day by the scheduled job: saves yesterday's (IST) report and returns only
    the headline numbers and alerts for the morning email."""
    expected = get_settings().insights_cron_token
    if not expected or not x_cron_token or not hmac.compare_digest(x_cron_token, expected):
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Not found")
    r = insights.build(insights.today_ist() - timedelta(days=1))
    insights.save_snapshot(r)
    log.info("daily report saved for %s", r["day"])
    return {"day": r["day"], "headline": r["headline"], "alerts": r["alerts"]}
