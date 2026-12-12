
from datetime import timedelta

import jwt
import pytest

from backend.app.services.token_service import (
    create_access_token,
    decode_access_token,
)


def test_create_access_token():
    token = create_access_token(subject="1")

    assert isinstance(token, str)
    assert len(token) > 0


def test_decode_access_token():
    token = create_access_token(subject="1")

    payload = decode_access_token(token)

    assert payload["sub"] == "1"
    assert payload["type"] == "access"
    assert "iat" in payload
    assert "exp" in payload


def test_access_token_with_custom_expiry():
    token = create_access_token(
        subject="1",
        expires_delta=timedelta(minutes=5),
    )

    payload = decode_access_token(token)

    assert payload["sub"] == "1"


def test_expired_token_is_rejected():
    token = create_access_token(
        subject="1",
        expires_delta=timedelta(seconds=-1),
    )

    with pytest.raises(jwt.ExpiredSignatureError):
        decode_access_token(token)


def test_tampered_token_is_rejected():
    token = create_access_token(subject="1")

    tampered_token = token[:-1] + (
        "a" if token[-1] != "a" else "b"
    )

    with pytest.raises(jwt.InvalidTokenError):
        decode_access_token(tampered_token)


def test_wrong_token_type_is_rejected():
    from datetime import datetime, timezone

    from backend.app.core.config import settings

    now = datetime.now(timezone.utc)

    payload = {
        "sub": "1",
        "iat": now,
        "exp": now + timedelta(minutes=5),
        "type": "refresh",
    }

    token = jwt.encode(
        payload,
        settings.JWT_SECRET_KEY.get_secret_value(),
        algorithm=settings.JWT_ALGORITHM,
    )

    with pytest.raises(jwt.InvalidTokenError):
        decode_access_token(token)
