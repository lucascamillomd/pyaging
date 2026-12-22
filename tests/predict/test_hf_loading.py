from unittest.mock import Mock, call

import pytest
import torch

from pyaging.predict._pred_utils import load_clock
from pyaging.utils._hf import PyAgingDownloadError, PyAgingResourceNotFoundError
from pyaging.utils._utils import load_clock_metadata


def test_load_clock_downloads_lowercase_hf_file_and_prepares_model(monkeypatch, tmp_path):
    returned_path = str(tmp_path / "resolved" / "horvath2013.pt")
    download_clock_weights = Mock(return_value=returned_path)
    model = Mock()
    torch_load = Mock(return_value=model)
    logger = Mock()
    monkeypatch.setattr("pyaging.predict._pred_utils.download_clock_weights", download_clock_weights)
    monkeypatch.setattr("pyaging.predict._pred_utils.torch.load", torch_load)

    result = load_clock("Horvath2013", "cuda", str(tmp_path), logger, indent_level=2)

    assert result is model
    download_clock_weights.assert_called_once_with("horvath2013", str(tmp_path), logger, indent_level=2)
    torch_load.assert_called_once_with(returned_path, weights_only=False, map_location="cpu", mmap=True)
    assert model.to.call_args_list == [call(torch.float64), call("cuda")]
    model.eval.assert_called_once_with()


def test_load_clock_translates_only_missing_resource_to_chained_name_error(monkeypatch, tmp_path):
    missing_error = PyAgingResourceNotFoundError("missing clock")
    logger = Mock()
    monkeypatch.setattr(
        "pyaging.predict._pred_utils.download_clock_weights",
        Mock(side_effect=missing_error),
    )

    with pytest.raises(NameError, match="Clock horvath2013 is not available") as error:
        load_clock("Horvath2013", "cpu", str(tmp_path), logger, indent_level=2)

    message = str(error.value)
    from pyaging import __version__

    assert f"Clock horvath2013 is not available on pyaging {__version__}" in message
    assert "may require a newer pyaging release" in message
    assert "check PyPI" in message
    assert "pip install --upgrade pyaging" in message
    assert error.value.__cause__ is missing_error
    logger.error.assert_called_once()
    assert "Clock horvath2013 is not available on pyaging" in logger.error.call_args.args[0]
    assert logger.error.call_args.kwargs == {"indent_level": 3}


def test_load_clock_propagates_download_error_unchanged(monkeypatch, tmp_path):
    download_error = PyAgingDownloadError("network unavailable")
    logger = Mock()
    monkeypatch.setattr(
        "pyaging.predict._pred_utils.download_clock_weights",
        Mock(side_effect=download_error),
    )

    with pytest.raises(PyAgingDownloadError) as error:
        load_clock("Horvath2013", "cpu", str(tmp_path), logger, indent_level=2)

    assert error.value is download_error
    logger.error.assert_not_called()


def test_load_clock_metadata_downloads_hf_file_and_loads_returned_path(monkeypatch, tmp_path):
    returned_path = str(tmp_path / "resolved" / "all_clock_metadata.pt")
    download_hf_file = Mock(return_value=returned_path)
    metadata = {"horvath2013": {"year": 2013}}
    torch_load = Mock(return_value=metadata)
    logger = Mock()
    monkeypatch.setattr("pyaging.utils._utils.download_hf_file", download_hf_file)
    monkeypatch.setattr("torch.load", torch_load)

    result = load_clock_metadata(str(tmp_path), logger, indent_level=2)

    assert result == metadata
    assert result["horvath2013"] is not metadata["horvath2013"]
    download_hf_file.assert_called_once_with("all_clock_metadata.pt", str(tmp_path), logger, indent_level=2)
    torch_load.assert_called_once_with(returned_path, weights_only=True)


@pytest.mark.parametrize("zip_format", [True, False], ids=["mapped", "legacy-format"])
def test_load_clock_reads_both_weight_formats_without_writing_to_the_file(monkeypatch, tmp_path, zip_format):
    path = tmp_path / "clock.pt"
    saved = torch.nn.Linear(3, 1).double()
    torch.save(saved, path, _use_new_zipfile_serialization=zip_format)
    contents = path.read_bytes()
    monkeypatch.setattr("pyaging.predict._pred_utils.download_clock_weights", Mock(return_value=str(path)))

    clock = load_clock("clock", logger=Mock())

    torch.testing.assert_close(clock.weight, saved.weight, rtol=0, atol=0)
    with torch.no_grad():
        clock.weight.zero_()
    assert path.read_bytes() == contents
