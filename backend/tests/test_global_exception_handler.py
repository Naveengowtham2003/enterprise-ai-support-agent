
def test_unhandled_exception_returns_standardized_json(client):
    from backend.app.main import app

    test_path = "/__test/global-error"

    def raise_unhandled_error():
        raise RuntimeError("Sensitive internal database failure")

    app.add_api_route(
        test_path,
        raise_unhandled_error,
        methods=["GET"],
    )

    try:
        response = client.get(test_path)
    finally:
        app.router.routes[:] = [
            route
            for route in app.router.routes
            if getattr(route, "path", None) != test_path
        ]

    assert response.status_code == 500

    assert response.json() == {
        "error": {
            "code": "INTERNAL_SERVER_ERROR",
            "message": "An unexpected error occurred.",
            "details": None,
        }
    }


def test_unhandled_exception_does_not_expose_internal_details(client):
    from backend.app.main import app

    test_path = "/__test/internal-error"

    def raise_unhandled_error():
        raise RuntimeError("Sensitive internal database failure")

    app.add_api_route(
        test_path,
        raise_unhandled_error,
        methods=["GET"],
    )

    try:
        response = client.get(test_path)
    finally:
        app.router.routes[:] = [
            route
            for route in app.router.routes
            if getattr(route, "path", None) != test_path
        ]

    assert "Sensitive internal database failure" not in response.text
    assert "RuntimeError" not in response.text
