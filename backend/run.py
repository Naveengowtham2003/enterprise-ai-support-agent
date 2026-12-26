
import uvicorn


def main() -> None:
    uvicorn.run(
        "backend.app.main:app",
        host="127.0.0.1",
        port=8000,
        reload=False,
        loop="backend.app.core.event_loop:create_selector_event_loop",
    )


if __name__ == "__main__":
    main()
