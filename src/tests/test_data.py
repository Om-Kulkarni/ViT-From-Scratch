import pytest
from unittest.mock import MagicMock, patch
from src.data.gtsrb_datamodule import GTSRBDataModule


class MockConfig:
    """Mock configuration object for testing GTSRBDataModule."""

    def __init__(self, data_dir="data/GTSRB"):
        self.data_dir = data_dir
        self.train_url = "http://example.com/train.zip"
        self.train_zip = "train.zip"
        self.test_url = "http://example.com/test.zip"
        self.test_zip = "test.zip"
        self.mean = [0.5, 0.5, 0.5]
        self.std = [0.5, 0.5, 0.5]
        self.num_workers = 2


def test_gtsrb_datamodule_init():
    """Tests GTSRBDataModule initialization.

    Verifies that paths and configuration are correctly set during initialization.
    """
    config = MockConfig(data_dir="/tmp/data/GTSRB")
    dm = GTSRBDataModule(config=config)

    assert str(dm.gtsrb_path) == "/tmp/data/GTSRB"
    assert dm.config == config


@patch("src.data.gtsrb_datamodule.requests.get")
@patch("src.data.gtsrb_datamodule.zipfile.ZipFile")
@patch("src.data.gtsrb_datamodule.shutil.move")
@patch("pathlib.Path.unlink")
@patch("pathlib.Path.mkdir")
@patch("pathlib.Path.is_dir")
@patch("pathlib.Path.is_file")
def test_gtsrb_datamodule_prepare_data(
    mock_is_file,
    mock_is_dir,
    mock_mkdir,
    mock_unlink,
    mock_move,
    mock_zip,
    mock_get,
    tmp_path,
):
    """Tests the prepare_data method.

    Simulates a missing dataset scenario to verify that the download, extraction,
    and cleanup processes are triggered correctly.
    """
    # Setup mocks to simulate data NOT existing, triggering download
    mock_is_dir.return_value = False
    mock_is_file.return_value = False

    # Mock requests response
    mock_response = MagicMock()
    mock_response.__enter__.return_value = mock_response
    mock_response.iter_content.return_value = [b"chunk"]
    mock_get.return_value = mock_response

    # Mock zip file
    mock_zip_instance = MagicMock()
    mock_zip.return_value.__enter__.return_value = mock_zip_instance

    config = MockConfig(data_dir="/tmp/data/GTSRB")
    dm = GTSRBDataModule(config=config)

    # We mock open as well since it writes to file
    with patch("builtins.open", MagicMock()):
        dm.prepare_data()

    # Verification
    assert mock_get.call_count == 2  # Train and Test
    assert mock_zip.call_count == 2


@patch("src.data.gtsrb_datamodule.ImageFolder")
def test_gtsrb_datamodule_dataloaders(mock_image_folder):
    """Tests dataloader creation.

    Verifies that train and validation dataloaders are created with the correct
    batch size and split ratio.
    """
    # Mock ImageFolder
    mock_dataset = MagicMock()
    mock_dataset.__len__.return_value = 100
    mock_image_folder.return_value = mock_dataset

    # Mock random_split to return train and val datasets
    with patch("src.data.gtsrb_datamodule.random_split") as mock_split:
        train_ds = MagicMock()
        train_ds.__len__.return_value = 80
        val_ds = MagicMock()
        val_ds.__len__.return_value = 20
        mock_split.return_value = [train_ds, val_ds]

        config = MockConfig(data_dir="/tmp/data/GTSRB")
        dm = GTSRBDataModule(config=config)

        # Test get_dataloaders
        train_loader, val_loader = dm.get_dataloaders(batch_size=4)

        assert train_loader.batch_size == 4
        assert val_loader.batch_size == 4
        assert train_loader.dataset == train_ds
        assert val_loader.dataset == val_ds
