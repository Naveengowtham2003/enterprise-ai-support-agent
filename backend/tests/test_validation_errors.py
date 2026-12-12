
def test_invalid_email_returns_standardized_error(client, auth_headers):
    response = client.post(
        "/api/v1/tickets/",
        headers=auth_headers,
        json={
            "title": "Application login issue",
            "description": "Unable to log into the application.",
            "priority": "high",
            "email": "invalid-email",
        },
    )

    assert response.status_code == 422

    data = response.json()

    assert data["error"]["code"] == "VALIDATION_ERROR"
    assert data["error"]["message"] == "Request validation failed."
    assert isinstance(data["error"]["details"], list)

    assert any(
        detail["field"] == "email"
        for detail in data["error"]["details"]
    )


def test_multiple_validation_errors_are_returned(client, auth_headers):
    response = client.post(
        "/api/v1/tickets/",
        headers=auth_headers,
        json={
            "title": "Bug",
            "description": "Error",
            "priority": "urgent",
            "email": "invalid-email",
        },
    )

    assert response.status_code == 422

    details = response.json()["error"]["details"]

    assert len(details) >= 3

    fields = {detail["field"] for detail in details}

    assert "title" in fields
    assert "description" in fields
    assert "priority" in fields
    assert "email" in fields


def test_validation_error_contains_request_id(client, auth_headers):
    response = client.post(
        "/api/v1/tickets/",
        headers=auth_headers,
        json={
            "title": "Bug",
            "description": "Error",
            "priority": "high",
            "email": "invalid-email",
        },
    )

    assert response.status_code == 422
    assert "X-Request-ID" in response.headers


def test_validation_error_does_not_expose_input_values(client, auth_headers):
    response = client.post(
        "/api/v1/tickets/",
        headers=auth_headers,
        json={
            "title": "Application login issue",
            "description": "Unable to log into the application.",
            "priority": "high",
            "email": "private-invalid-email",
        },
    )

    assert response.status_code == 422
    assert "private-invalid-email" not in response.text
