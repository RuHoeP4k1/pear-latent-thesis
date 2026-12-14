import numpy as np
import polars as pl
import pytest

torch = pytest.importorskip("torch")

from pearlatent.resnet_bn_check import (  # noqa: E402
    recompute_batchnorm,
    train_and_measure,
    verdict,
)


class TinyNet(torch.nn.Module):
    """Same constructor arguments as Hugo's ResNet3D, so no clone is needed."""

    def __init__(self, output_size=2, base_channels=4, dropout=0.0):
        super().__init__()
        self.conv = torch.nn.Conv3d(1, base_channels, 3)
        self.bn = torch.nn.BatchNorm3d(base_channels)
        self.dropout = torch.nn.Dropout(dropout)
        self.fc = torch.nn.Linear(base_channels, output_size)

    def forward(self, x):
        return self.fc(self.dropout(self.bn(self.conv(x)).relu().mean(dim=(2, 3, 4))))


class Tiny:
    def __init__(self, n, seed):
        g = torch.Generator().manual_seed(seed)
        self.x = torch.rand(n, 1, 8, 8, 8, generator=g)
        self.y = torch.tensor([i % 2 for i in range(n)])

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return self.x[i], self.y[i]


SETTINGS = {
    "base_channels": 4,
    "dropout": 0.2,
    "epochs": 10,
    "batch_size": 4,
    "lr": 1e-2,
    "weight_decay": 0.0,
    "early_stop_patience": 99,
    "min_epochs": 0,
    "amp": False,
}


def test_recompute_repairs_wrong_averages_and_leaves_the_model_alone():
    model = TinyNet()
    model.bn.running_mean.fill_(100.0)
    data = Tiny(8, 0)
    loader = torch.utils.data.DataLoader(data, batch_size=4)
    fresh = recompute_batchnorm(model, loader, "cpu", False)
    expected = model.conv(data.x).mean(dim=(0, 2, 3, 4))
    torch.testing.assert_close(fresh.bn.running_mean, expected)
    assert (model.bn.running_mean == 100.0).all()
    for a, b in zip(model.parameters(), fresh.parameters(), strict=True):
        assert torch.equal(a, b)


def test_training_is_the_same_as_in_the_baseline(tmp_path):
    """The extra measurement must not change the training: same losses as `train_one_fold`."""
    from pearlatent.resnet_baseline import train_one_fold

    data = {"train": Tiny(10, 1), "validation": Tiny(6, 2)}
    torch.manual_seed(3)
    epochs, per_fruit = train_and_measure(TinyNet, data, SETTINGS, "cpu", 10)
    torch.manual_seed(3)
    train_one_fold(TinyNet, data, SETTINGS, "cpu", 0, tmp_path / "log.csv")
    log = pl.read_csv(tmp_path / "log.csv")
    np.testing.assert_allclose(epochs["train_loss"], log["train_loss"], rtol=1e-6)
    np.testing.assert_allclose(epochs["loss_stored"], log["validation_loss"], rtol=1e-6)
    assert per_fruit.height == 10 * 6


def test_verdict_counts_removed_spikes():
    epochs = pl.DataFrame(
        {
            "epoch": [5, 11, 12, 13],
            "loss_stored": [9.0, 3.0, 4.0, 0.3],
            "loss_recomputed": [0.2, 0.4, 2.0, 0.3],
        }
    )
    out = verdict(epochs)
    assert (out["spikes_stored"], out["spikes_removed"]) == (2, 1)
    assert out["spikes_recomputed"] == 1
