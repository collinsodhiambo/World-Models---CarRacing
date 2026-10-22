import torch
from torch import nn
from torch.nn import functional as F

class Conv(nn.Module):
    def __init__(self,
                 in_channels: int = 3,
                 out_channels: int = 32,
                 stride: int = 1,
                 padding: int = 1):
        super().__init__()
        
        self.bn = nn.BatchNorm2d(out_channels)
        self.conv = nn.Conv2d(
            kernel_size=3,
            in_channels=in_channels,
            out_channels=out_channels,
            stride=stride,
            padding=padding
        )

    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        x = F.relu(x)
        return x

class ConvBlock(nn.Module):
    def __init__(self,
                 in_channels: int = 3,
                 out_channels: int = 32,
                 stride: int = 2,
                 n_repeats: int = 4,
                 padding: int = 1,
                 use_residual: bool = False):
        super().__init__()

        self.use_residual = use_residual
        layers = [Conv(in_channels=in_channels,
                       out_channels=out_channels,
                       padding=padding,
                       stride=stride
                       )]
        for i in range(1, n_repeats): # e.g., next 3 layers
            layers.append(Conv(in_channels=out_channels,
                               out_channels=out_channels,
                               stride=1,
                               padding=padding))

        self.layers = nn.ModuleList(layers)

        # if we are using residual, we will need to project the first layers output from H to H/2
        self.conv_proj = nn.Conv2d(kernel_size=1,
                                   in_channels=in_channels,
                                   out_channels=out_channels,
                                   stride=2) if use_residual else nn.Identity()

    def _init_weights(self, m):
        pass

    def forward(self, x):
        identity = self.conv_proj(x)
        for layer in self.layers:
            x = layer(x)

        x = identity + x

        return x

class Encoder(nn.Module):
    def __init__(self,
                 use_residual: bool = False):
        super().__init__()

        # ((H - k) + 2P) / S + 1 = 61 / 2
        self.conv1  = ConvBlock(in_channels=3,
                               out_channels=32,
                               n_repeats=4,
                               stride=2,
                               padding=1,
                               use_residual=use_residual
                               ) # (64, 64, 3) => (32, 32, 32)

        self.conv2  = ConvBlock(in_channels=32,
                                 out_channels=64,use_residual=use_residual
                                 ) # (32, 32, 32) => (16, 16, 64)

        self.conv3  = ConvBlock(in_channels=64,
                                out_channels=128,
                                use_residual=use_residual
                                ) # (16, 16, 64) => (8, 8, 128)

        self.conv4  = ConvBlock(in_channels=128,
                                out_channels=256,
                                use_residual=use_residual) # => (4, 4, 256)

        self.mu     = nn.Sequential(nn.Conv2d(kernel_size=3,
                                              stride=1,
                                              in_channels=256,
                                              out_channels=256,
                                              ), # ( 4 - 3 + 1) => 2x2x256
                                    nn.BatchNorm2d(256)
                                    )
        self.sigma  = nn.Sequential(nn.Conv2d(kernel_size=3,
                                              stride=1,
                                              in_channels=256,
                                              out_channels=256), # 2x2x256
                                    nn.BatchNorm2d(256)
                                    )

    def forward(self, x):
        x     = self.conv1(x)
        x     = self.conv2(x)
        x     = self.conv3(x)
        x     = self.conv4(x)

        mu    = self.mu(x)
        sigma = self.sigma(x)

        return mu, sigma


if __name__ == "__main__":
    enc =  Encoder(use_residual=True)

    print(f"Number of parameters: {sum([p.numel() for p in enc.parameters()])}")

    x = torch.randn(32, 3, 64, 64)
    y = enc(x)
    print(y[0].shape, y[1].shape)







