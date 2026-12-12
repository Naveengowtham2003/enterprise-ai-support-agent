
from backend.app.core.security import (
    hash_password,
    verify_password,
)


def test_hash_password_does_not_return_plain_text():
    password = "StrongPassword@2026"

    hashed = hash_password(password)

    assert hashed != password


def test_hash_password_uses_argon2id():
    password = "StrongPassword@2026"

    hashed = hash_password(password)

    assert hashed.startswith("$argon2id$")


def test_verify_password_with_correct_password():
    password = "StrongPassword@2026"

    hashed = hash_password(password)

    assert verify_password(password, hashed) is True


def test_verify_password_with_incorrect_password():
    password = "StrongPassword@2026"

    hashed = hash_password(password)

    assert verify_password("WrongPassword@2026", hashed) is False


def test_same_password_produces_different_hashes():
    password = "StrongPassword@2026"

    first_hash = hash_password(password)
    second_hash = hash_password(password)

    assert first_hash != second_hash
