"""Request/response models.

JSON uses camelCase to match the existing React components. Every inbound
field has explicit length and format limits; unknown fields are rejected.
"""
import re
import unicodedata
from datetime import date, timedelta
from decimal import Decimal
from typing import Literal

from pydantic import BaseModel, ConfigDict, EmailStr, Field, field_validator, model_validator
from pydantic.alias_generators import to_camel

from app.ai.guardrails import redact_pii
from app.ai.languages import Language

SAFE_TEXT = re.compile(r"^[^\x00-\x08\x0b\x0c\x0e-\x1f\x7f]*$")  # no control characters


class ApiModel(BaseModel):
    model_config = ConfigDict(alias_generator=to_camel, populate_by_name=True, extra="forbid",
                              str_strip_whitespace=True)


# The 24 districts of Jharkhand, used to validate district fields.
JHARKHAND_DISTRICTS = [
    "Bokaro", "Chatra", "Deoghar", "Dhanbad", "Dumka", "East Singhbhum", "Garhwa", "Giridih", "Godda", "Gumla",
    "Hazaribagh", "Jamtara", "Khunti", "Koderma", "Latehar", "Lohardaga", "Pakur", "Palamu", "Ramgarh", "Ranchi",
    "Sahibganj", "Seraikela Kharsawan", "Simdega", "West Singhbhum",
]

# AgriStack Farmer ID (Jharkhand Farmer Registry): 11 digits. Older free-form farm IDs
# (up to 4 letters + 6-12 digits) are still accepted so existing profiles stay valid.
FARM_ID_RE = r"^(\d{11}|[A-Z]{0,4}\d{6,12})$"


def _clean(v: str | None) -> str | None:
    if v is not None and not SAFE_TEXT.match(v):
        raise ValueError("contains control characters")
    return v


def _name_char(ch: str) -> bool:
    # Python's \w leaves out vowel signs, so it would refuse "धान". Marks (M) and joiners are letters' parts.
    return unicodedata.category(ch)[0] in "LMN" or ch in "_ ()'-\u200c\u200d"


def _validate_crops(v: list[str] | None) -> list[str] | None:
    if v is None:
        return v
    cleaned = []
    for c in v:
        c = c.strip()
        if not (1 <= len(c) <= 40) or not all(_name_char(ch) for ch in c):
            raise ValueError("invalid crop name")
        cleaned.append(c)
    return list(dict.fromkeys(cleaned))


# --- Auth -------------------------------------------------------------------

PHONE_RE = r"^(\+91[- ]?)?[6-9]\d{9}$"
_RETIRED_IDENTITY_KEYS = {"aadhar_id", "aadharId", "pan_card_number", "panCardNumber"}


class RegisterRequest(ApiModel):
    username: str = Field(min_length=3, max_length=40, pattern=r"^[\w .'-]+$")
    email: EmailStr
    # Optional: used only so an admin can call about a report the farmer filed.
    phone_number: str | None = Field(default=None, pattern=PHONE_RE)
    password: str = Field(min_length=1, max_length=128)
    farm_id: str | None = Field(default=None, pattern=FARM_ID_RE)
    preferred_crops: list[str] = Field(default_factory=list, max_length=30)
    user_type: Literal["Farmer", "Home Gardener"] = "Farmer"

    _crops = field_validator("preferred_crops")(lambda cls, v: _validate_crops(v))

    @model_validator(mode="before")
    @classmethod
    def _drop_retired_identity_fields(cls, data):
        # Aadhaar and PAN are no longer collected. Older cached app builds may still send them: ignore, don't reject.
        if isinstance(data, dict):
            return {k: v for k, v in data.items() if k not in _RETIRED_IDENTITY_KEYS}
        return data


class AccountDelete(ApiModel):
    password: str = Field(min_length=1, max_length=128)


class LoginRequest(ApiModel):
    email: EmailStr
    password: str = Field(min_length=1, max_length=128)


class UserOut(ApiModel):
    model_config = ConfigDict(alias_generator=to_camel, populate_by_name=True)
    id: str
    username: str
    email: str
    phone_number: str | None = None
    user_type: str
    role: str
    preferred_crops: list[str] = []
    farm_id: str | None = None
    created_at: str
    disabled: bool = False
    has_password: bool = True  # False for accounts that sign in with Google


class TokenResponse(ApiModel):
    model_config = ConfigDict(alias_generator=to_camel, populate_by_name=True)
    access_token: str
    token_type: str = "bearer"
    expires_in: int
    user: UserOut


class ProfileUpdate(ApiModel):
    username: str | None = Field(default=None, min_length=3, max_length=40, pattern=r"^[\w .'-]+$")
    phone_number: str | None = Field(default=None, pattern=f"^({PHONE_RE[1:-1]})?$")  # "" removes it
    farm_id: str | None = Field(default=None, pattern=FARM_ID_RE)
    preferred_crops: list[str] | None = Field(default=None, max_length=30)

    _crops = field_validator("preferred_crops")(lambda cls, v: _validate_crops(v))


class PasswordChange(ApiModel):
    current_password: str = Field(min_length=1, max_length=128)
    new_password: str = Field(min_length=1, max_length=128)


class AdminUserUpdate(ApiModel):
    role: Literal["user", "admin"] | None = None
    disabled: bool | None = None


# --- Inventory --------------------------------------------------------------

INVENTORY_CATEGORIES = Literal["produce", "seed", "fertiliser", "pesticide", "equipment", "other"]
INVENTORY_UNITS = Literal["kg", "quintal", "tonne", "litre", "piece", "packet"]


class InventoryIn(ApiModel):
    product_name: str = Field(min_length=1, max_length=80)
    category: INVENTORY_CATEGORIES = "produce"
    unit: INVENTORY_UNITS = "kg"
    variety: str = Field(min_length=1, max_length=80)
    quantity: Decimal = Field(ge=0, le=10_000_000, max_digits=12, decimal_places=2)
    price: Decimal = Field(ge=0, le=100_000_000, max_digits=12, decimal_places=2)
    harvest_date: date | None = None
    quality_grade: str = Field(default="", max_length=20)
    packaging_type: str = Field(default="", max_length=30)

    _c = field_validator("product_name", "variety", "quality_grade", "packaging_type")(lambda cls, v: _clean(v))

    @field_validator("harvest_date")
    @classmethod
    def _not_future(cls, v):
        if v and v > date.today() + timedelta(days=1):  # a day of slack for time zones
            raise ValueError("cannot be in the future")
        return v


class InventoryOut(ApiModel):
    model_config = ConfigDict(alias_generator=to_camel, populate_by_name=True)
    id: str
    product_name: str
    category: str = "produce"
    unit: str = "kg"
    variety: str
    quantity: float
    price: float
    harvest_date: str | None
    quality_grade: str
    packaging_type: str
    updated_at: str


# --- Forum ------------------------------------------------------------------

class PostIn(ApiModel):
    text: str = Field(min_length=1, max_length=2000)
    # Forum posts are seen by every member: Aadhaar, PAN, phone numbers and emails are removed.
    _c = field_validator("text")(lambda cls, v: redact_pii(_clean(v))[0])


class ReplyOut(ApiModel):
    model_config = ConfigDict(alias_generator=to_camel, populate_by_name=True)
    id: str
    text: str
    author_id: str
    author_name: str
    created_at: str


class PostOut(ApiModel):
    model_config = ConfigDict(alias_generator=to_camel, populate_by_name=True)
    id: str
    text: str
    author_id: str
    author_name: str
    likes: int
    liked_by_me: bool = False
    reply_count: int
    created_at: str
    edited_at: str | None = None
    replies: list[ReplyOut] = []


class PostPage(ApiModel):
    model_config = ConfigDict(alias_generator=to_camel, populate_by_name=True)
    items: list[PostOut]
    next_cursor: str | None = None


# --- Crop issue reports -----------------------------------------------------

REPORT_CATEGORIES = Literal[
    "pest", "disease", "economic", "tools", "local_people", "weather", "soil_climate",
    "biohazard", "transport", "bribery", "natural_calamity", "wildfire", "forest", "crop_progress", "other",
]


class ReportOut(ApiModel):
    model_config = ConfigDict(alias_generator=to_camel, populate_by_name=True)
    id: str
    owner_id: str
    crop: str
    category: str
    severity: str
    description: str
    district: str | None
    status: str
    photo_urls: list[str] = []
    admin_note: str | None = None
    owner_name: str | None = None   # admin views only
    owner_phone: str | None = None  # admin views only, so an officer can call the farmer
    created_at: str
    updated_at: str


class ReportStatusUpdate(ApiModel):
    status: Literal["open", "in_review", "resolved", "rejected"]
    admin_note: str | None = Field(default=None, max_length=1000)


# --- AI ---------------------------------------------------------------------

CONVERSATION_ID_PATTERN = r"^([a-f0-9]{32}|earlier)$"  # "earlier": chats saved before conversations existed

class AskRequest(ApiModel):
    question: str = Field(min_length=2, max_length=1000)
    language: Language = "en"
    district: Literal[tuple(JHARKHAND_DISTRICTS)] | None = None  # type: ignore[valid-type]
    # Continue this conversation; omitted or null starts a new one.
    conversation_id: str | None = Field(None, pattern=CONVERSATION_ID_PATTERN)


class Source(ApiModel):
    model_config = ConfigDict(alias_generator=to_camel, populate_by_name=True)
    title: str
    document: str
    score: float
    url: str | None = None
    kind: Literal["guide", "web", "weather", "farm", "community"] = "guide"


class AgentStep(ApiModel):
    model_config = ConfigDict(alias_generator=to_camel, populate_by_name=True)
    tool: str
    query: str
    results: int


class AskResponse(ApiModel):
    model_config = ConfigDict(alias_generator=to_camel, populate_by_name=True)
    answer: str
    sources: list[Source]
    grounded: bool
    steps: list[AgentStep] = []
    follow_ups: list[str] = []
    actions: list[dict] = []  # proposals only: the farmer confirms, then the app calls the normal API
    schemes: list[str] = []   # Schemes-screen cards this answer is about
    conversation_id: str | None = None
    message_id: str | None = None  # for translating this answer later


class TranslateRequest(ApiModel):
    message_id: str = Field(pattern=r"^\d{15}#[a-f0-9]{8}$")
    language: Language


class Prediction(ApiModel):
    label: str
    probability: float


class VisionResponse(ApiModel):
    model_config = ConfigDict(alias_generator=to_camel, populate_by_name=True)
    predictions: list[Prediction]
    model_version: str
