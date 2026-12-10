
import uuid


def test_response_contains_valid_request_id(client):
    response = client.get("/health")

    assert response.status_code == 200
    request_id = response.headers.get("X-Request-ID")

    assert request_id is not None
    assert str(uuid.UUID(request_id)) == request_id


def test_each_request_gets_unique_request_id(client):
    first_response = client.get("/health")
    second_response = client.get("/health")

    first_id = first_response.headers["X-Request-ID"]
    second_id = second_response.headers["X-Request-ID"]

    assert first_id != second_id


def test_error_response_contains_request_id(client):
    response = client.get("/api/v1/tickets/99999")

    assert response.status_code == 404
    assert "X-Request-ID" in response.headers
    assert response.json()["error"]["code"] == "TICKET_NOT_FOUND"
