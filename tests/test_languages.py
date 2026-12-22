import pytest
from pydantic import ValidationError

from app.ai import tools
from app.schemas import ProfileUpdate


def test_names_and_crops_can_be_written_in_any_script():
    p = ProfileUpdate(username="आशा देवी", preferred_crops=["धान", "मक्का", "ᱦᱳᱲᱳ", "Rice"])
    assert p.username == "आशा देवी" and p.preferred_crops == ["धान", "मक्का", "ᱦᱳᱲᱳ", "Rice"]
    for bad in ("<script>", "a;b", "x\u202ey"):
        with pytest.raises(ValidationError):
            ProfileUpdate(preferred_crops=[bad])


def test_geocoder_prefers_india_but_covers_the_world(monkeypatch):
    oregon = {"name": "Salem", "admin1": "Oregon", "country": "United States", "country_code": "US", "latitude": 44.9, "longitude": -123.0}
    tamil = {"name": "Salem", "admin1": "Tamil Nadu", "country": "India", "country_code": "IN", "latitude": 11.6, "longitude": 78.1}
    monkeypatch.setattr(tools, "_get", lambda url, params: {"results": [oregon, tamil]})
    assert tools.geocode("Salem") == ("Salem, Tamil Nadu", 11.6, 78.1)
    monkeypatch.setattr(tools, "_get", lambda url, params: {"results": [oregon]})
    assert tools.geocode("Salem") == ("Salem, Oregon, United States", 44.9, -123.0)
    monkeypatch.setattr(tools, "_get", lambda url, params: {})
    assert tools.geocode("Nowhere") is None
