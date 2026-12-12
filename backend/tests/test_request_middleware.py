
import uuid

from fastapi.testclient import TestClient

from backend.app.main import app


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


def test_error_response_contains_request_id(client, auth_headers):
    response = client.get(
        "/api/v1/tickets/99999",
        headers=auth_headers,
    )

    assert response.status_code == 404
    assert "X-Request-ID" in response.headers
    assert response.json()["error"]["code"] == "TICKET_NOT_FOUND"


def test_unhandled_exception_response_contains_request_id():
    test_path = "/__test/unhandled-error"

    def raise_unhandled_error():
        raise RuntimeError("Simulated unexpected failure")

    app.add_api_route(
        test_path,
        raise_unhandled_error,
        methods=["GET"],
    )

    try:
        with TestClient(
            app,
            raise_server_exceptions=False,
        ) as test_client:
            response = test_client.get(test_path)
    finally:
        app.router.routes[:] = [
            route
            for route in app.router.routes
            if getattr(route, "path", None) != test_path
        ]

    assert response.status_code == 500
    assert "X-Request-ID" in response.headers
