from torch import nn

from unet import UNet as _UNetWithFeatures


class UNet(nn.Module):
    def __init__(self, input_channels: int = 3, num_classes: int = 1, **kwargs) -> None:
        super().__init__()
        self.model = _UNetWithFeatures(
            input_channels=input_channels,
            num_classes=num_classes,
            **kwargs,
        )

    @property
    def backbone(self):
        return self.model

    def forward_features(self, x):
        return self.model(x)

    def forward(self, x, return_features: bool = False):
        output = self.model(x)
        if return_features:
            return output
        if isinstance(output, (tuple, list)):
            return output[0]
        return output
