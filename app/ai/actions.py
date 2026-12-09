"""Ask-before-acting: Kisaan AI may *suggest* adding something to the app, never do it.

The model can write one line `ACTION: {json}` when the farmer asks it to add or record something.
Here it is parsed and strictly validated; the result is only a proposal shown to the farmer with
editable fields. Nothing is saved unless the farmer taps Confirm, and then the app calls the normal
API (same validation, rate limits and ownership checks as filling the form by hand). The model has
no tool that writes, so a prompt injection can at most suggest a card the farmer can ignore.
"""
import json
import logging
import re
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal
from typing import Literal

from pydantic import BaseModel, Field, ValidationError, field_validator

from app.ai import guardrails
from app.services import crop_calendar as cal

log = logging.getLogger("actions")
_LINE = re.compile(r"^\s*[*_`]*ACTION[*_`]*\s*[:：]\s*(\{.*\})\s*`*\s*$", re.M)
_TEXT = re.compile(r"[<>{}\[\]]")


def today_ist() -> date:
    return (datetime.now(timezone.utc) + timedelta(hours=5, minutes=30)).date()


def _clean(v: str) -> str:
    return guardrails.redact_pii(_TEXT.sub("", str(v)).strip())[0]


class AddStock(BaseModel):
    type: Literal["add_stock"]
    product_name: str = Field(min_length=1, max_length=80)
    category: Literal["produce", "seed", "fertiliser", "pesticide", "equipment", "other"] = "produce"
    variety: str = Field(default="", max_length=80)
    quantity: Decimal = Field(gt=0, le=10_000_000)
    unit: Literal["kg", "quintal", "tonne", "litre", "piece", "packet"] = "kg"
    price: Decimal = Field(default=Decimal(0), ge=0, le=100_000_000)

    _c = field_validator("product_name", "variety")(lambda cls, v: _clean(v))

    def out(self) -> dict:
        return {"type": self.type, "productName": self.product_name, "category": self.category,
                "variety": self.variety or self.product_name, "quantity": float(self.quantity),
                "unit": self.unit, "price": float(self.price)}


class StartCrop(BaseModel):
    type: Literal["start_crop"]
    crop: str
    sown_on: date
    area_acres: float = Field(gt=0, le=200)

    @field_validator("crop")
    @classmethod
    def _known(cls, v):
        key = str(v).strip().lower()
        cal.get_crop(key)  # raises CalendarError for unknown crops
        return key

    @field_validator("sown_on")
    @classmethod
    def _sane(cls, v):
        if v > today_ist() or (today_ist() - v).days > 400:
            raise ValueError("sowing date out of range")
        return v

    def out(self) -> dict:
        return {"type": self.type, "crop": self.crop, "sownOn": self.sown_on.isoformat(), "areaAcres": self.area_acres}


class ReportProblem(BaseModel):
    type: Literal["report_problem"]
    crop: str = Field(min_length=1, max_length=60)
    category: Literal["pest", "disease", "economic", "tools", "local_people", "weather", "soil_climate", "biohazard",
                      "transport", "bribery", "natural_calamity", "wildfire", "forest", "other"] = "other"
    severity: Literal["low", "medium", "high", "critical"] = "medium"
    description: str = Field(min_length=10, max_length=2000)

    _c = field_validator("crop", "description")(lambda cls, v: _clean(v))

    def out(self) -> dict:
        return {"type": self.type, "crop": self.crop, "category": self.category, "severity": self.severity,
                "description": self.description}


KINDS = {"add_stock": AddStock, "start_crop": StartCrop, "report_problem": ReportProblem}

PROMPT = """10. Only if the farmer asks you to add, save or record something in the app, put ONE line at the very end:
   ACTION: {{json}}
   using exactly one of these shapes (fill what the farmer said; leave out what you don't know):
   {{"type": "add_stock", "product_name": "...", "category": "produce|seed|fertiliser|pesticide|equipment|other",
     "variety": "...", "quantity": 10, "unit": "kg|quintal|tonne|litre|piece|packet", "price": 0}}
   {{"type": "start_crop", "crop": "{crops}", "sown_on": "YYYY-MM-DD", "area_acres": 1}}
   {{"type": "report_problem", "crop": "...", "category": "pest|disease|weather|soil_climate|tools|transport|economic|other",
     "severity": "low|medium|high|critical", "description": "what is happening, in the farmer's words"}}
   Today is {today}. Never say it is already saved: tell the farmer to check the details and tap Confirm."""


def prompt_rule() -> str:
    return PROMPT.format(crops="|".join(cal.CROPS), today=today_ist().isoformat())


def split_actions(reply: str) -> tuple[str, list[dict]]:
    """Remove ACTION lines from the reply; return the valid proposals (at most one)."""
    found = []
    for m in _LINE.finditer(reply):
        try:
            data = json.loads(m.group(1))
            model = KINDS[data.get("type")]
            found.append(model.model_validate(data).out())
        except (json.JSONDecodeError, KeyError, ValidationError, cal.CalendarError, TypeError, AttributeError):
            log.info("dropped an invalid action proposal")
    return _LINE.sub("", reply).rstrip(), found[:1]
