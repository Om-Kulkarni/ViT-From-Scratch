import os
import requests
import zipfile
import shutil
from pathlib import Path
import torch
from torchvision.datasets import ImageFolder
from torchvision import transforms
from torch.utils.data import DataLoader, random_split


class GTSRBDataModule:
    """Handles downloading, extracting, and loading the GTSRB dataset.

    Args:
        config (DictConfig): Hydra configuration object containing data parameters.
    """

    def __init__(self, config):
        self.config = config
        self.root_data_path = Path(config.data_dir).parent  # 'data/' from 'data/GTSRB'
        self.gtsrb_path = Path(config.data_dir)

        # Ensure directories exist
        self.train_folder = self.gtsrb_path / "Train"
        self.test_folder = self.gtsrb_path / "Test"

    def prepare_data(self) -> None:
        """Downloads and extracts the dataset if not already present."""
        if (
            self.gtsrb_path.is_dir()
            and self.train_folder.is_dir()
            and self.test_folder.is_dir()
        ):
            print(
                f"Dataset Path '{self.gtsrb_path}' with 'Train' and 'Test' folders already exists. Skipping Download."
            )
            return

        print(f"Creating dataset directory '{self.gtsrb_path}'...")
        self.gtsrb_path.mkdir(parents=True, exist_ok=True)

        self._download_and_extract(
            self.config.train_url,
            self.config.train_zip,
            "Final_Training",
            self.train_folder,
        )

        self._download_and_extract(
            self.config.test_url, self.config.test_zip, "Final_Test", self.test_folder
        )

        # Cleanup intermediate folder if empty
        intermediate_dir = self.gtsrb_path / "GTSRB"
        if intermediate_dir.is_dir() and not any(intermediate_dir.iterdir()):
            intermediate_dir.rmdir()

    def _download_and_extract(
        self, url, zip_filename, expected_folder_name, target_folder
    ):
        zip_path = self.gtsrb_path / zip_filename

        if not zip_path.is_file():
            print(f"Downloading dataset from {url}...")
            # Streaming download to avoid high memory usage for large files
            with requests.get(url, stream=True) as r:
                r.raise_for_status()
                with open(zip_path, "wb") as f:
                    for chunk in r.iter_content(chunk_size=8192):
                        f.write(chunk)

        print(f"Unzipping {zip_filename}....")
        with zipfile.ZipFile(zip_path, "r") as zip_ref:
            zip_ref.extractall(self.gtsrb_path)

        zip_path.unlink()  # Delete zip file

        # Move extracted folder
        # GTSRB zip files structure: GTSRB/Final_Training/Images
        # We want to move GTSRB/Final_Training (or Final_Test) to target_folder

        # Note: The zip extracts to a "GTSRB" folder in dest
        extracted_path = self.gtsrb_path / "GTSRB" / expected_folder_name

        if extracted_path.is_dir():
            if target_folder.exists():
                shutil.rmtree(target_folder)
            shutil.move(str(extracted_path), str(target_folder))
            print(f"Moved '{extracted_path}' to '{target_folder}'")

    def get_dataloaders(self, batch_size: int = 32) -> tuple[DataLoader, DataLoader]:
        """Returns train and validation dataloaders.

        Args:
            batch_size (int): Batch size. Defaults to 32.

        Returns:
            tuple[DataLoader, DataLoader]: Train and validation dataloaders.
        """
        transform = transforms.Compose(
            [
                transforms.Resize((64, 64)),
                transforms.ToTensor(),
                transforms.Normalize(mean=self.config.mean, std=self.config.std),
            ]
        )

        train_dataset = ImageFolder(
            root=self.train_folder / "Images", transform=transform
        )

        # 80-20 Split
        train_size = int(0.8 * len(train_dataset))
        val_size = len(train_dataset) - train_size
        train_subset, val_subset = random_split(train_dataset, [train_size, val_size])

        train_loader = DataLoader(
            train_subset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=self.config.num_workers,
        )

        val_loader = DataLoader(
            val_subset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=self.config.num_workers,
        )

        return train_loader, val_loader

    def get_test_loader(self):
        # NOTE: The GTSRB test data in 'Test/Images' structure is slightly different
        # normally or just a single folder. The notebook treats 'Test' folder
        # but ImageFolder requires subfolders for classes.
        # The notebook didn't actively use the Test set for evaluation in a clean way
        # (it split Train into Train/Val).
        # The Test zip usually contains just images, without class folders,
        # requiring a separate csv to map filename to class.
        # For this refactor, I will validly stick to the Train/Val split logic from the notebook
        # but I will add a placeholder for Test if needed.
        pass
