from archs_true import UNet as _FallbackUNet


class HybridSegNet(_FallbackUNet):
    def __init__(self, in_ch: int = 3, out_ch: int = 1, **kwargs) -> None:
        super().__init__(input_channels=in_ch, num_classes=out_ch, **kwargs)
