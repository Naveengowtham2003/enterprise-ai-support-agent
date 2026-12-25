
import numpy as np
import pytest

from unittest.mock import Mock

from backend.app.rag.embeddings.embedding_service import (
    EmbeddingService,
)


@pytest.fixture
def service():
    return EmbeddingService()


@pytest.fixture
def mock_model(service):
    model = Mock()
    service._model = model
    return model


def test_model_is_not_loaded_during_initialization(service):
    assert service._model is None


def test_embed_texts_returns_expected_vectors(service, mock_model):
    mock_model.encode.return_value = np.array(
        [[0.6, 0.8] + [0.0] * 382],
        dtype=np.float32,
    )

    result = service.embed_texts(["VPN connection issue"])

    assert len(result) == 1
    assert len(result[0]) == 384
    mock_model.encode.assert_called_once()


def test_embed_text_returns_single_vector(service, mock_model):
    mock_model.encode.return_value = np.array(
        [[0.6, 0.8] + [0.0] * 382],
        dtype=np.float32,
    )

    result = service.embed_text("Network issue")

    assert len(result) == 384


def test_empty_batch_returns_empty_list(service, mock_model):
    assert service.embed_texts([]) == []
    mock_model.encode.assert_not_called()


def test_rejects_string_instead_of_sequence(service):
    with pytest.raises(TypeError):
        service.embed_texts("This is not a batch")


def test_rejects_non_string_input(service):
    with pytest.raises(TypeError):
        service.embed_texts(["Valid text", 123])


def test_rejects_empty_text(service):
    with pytest.raises(ValueError):
        service.embed_texts(["   "])


def test_rejects_incorrect_embedding_dimension(service, mock_model):
    mock_model.encode.return_value = np.zeros(
        (1, 128),
        dtype=np.float32,
    )

    with pytest.raises(ValueError, match="Unexpected embedding shape"):
        service.embed_texts(["Network problem"])


def test_rejects_non_finite_embeddings(service, mock_model):
    invalid_vector = np.zeros((1, 384), dtype=np.float32)
    invalid_vector[0, 0] = np.nan

    mock_model.encode.return_value = invalid_vector

    with pytest.raises(ValueError, match="non-finite"):
        service.embed_texts(["Network problem"])


def test_uses_normalized_embedding_configuration(service, mock_model):
    mock_model.encode.return_value = np.array(
        [[0.6, 0.8] + [0.0] * 382],
        dtype=np.float32,
    )

    service.embed_texts(["VPN troubleshooting"])

    _, kwargs = mock_model.encode.call_args

    assert kwargs["normalize_embeddings"] is True
    assert kwargs["convert_to_numpy"] is True
    assert kwargs["show_progress_bar"] is False
