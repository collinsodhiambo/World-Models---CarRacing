import torch
from torch import nn
from torch.nn import functional as F

class Conv(nn.Module):
    def __init__(self,
                 in_channels: int = 3,
                 out_channels: int = 32,
                 stride: int = 1,
                 padding: int = 1,
                 use_residual: bool = True):
        super().__init__()
        
        self.bn = nn.BatchNorm2d(out_channels)
        self.conv = nn.Conv2d(
            kernel_size=3,
            in_channels=in_channels,
            out_channels=out_channels,
            stride=stride,
            padding=padding
        )

        # if we are using residual, we will need to project the first layers output from H to H/2
        self.conv_proj = None
        if use_residual and (stride != 1 and in_channels != out_channels):
            self.conv_proj = nn.Conv2d(kernel_size=1,
                                   in_channels=in_channels,
                                   out_channels=out_channels,
                                   stride=stride
                                       )
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Conv2d):
            nn.init.kaiming_normal_(m.weight,
                                    a=0.2,
                                    nonlinearity="leaky_relu"
                                    )
            if m.bias is not None:
                nn.init.zeros_(m.bias)

        elif isinstance(m, nn.BatchNorm2d):
            nn.init.ones_(m.weight)
            nn.init.zeros_(m.bias)


    def forward(self, x):
        identity = x
        x = self.conv(x)
        x = self.bn(x)
        x = F.leaky_relu(x)

        if self.conv_proj is not None:
            identity = self.conv_proj(identity) if self.conv_proj is not None else identity
            x = identity + x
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

        self.mu     = nn.Conv2d(kernel_size=3,
                                stride=1,
                                in_channels=256,
                                out_channels=256,
                                ) # ( 4 - 3 + 1) => 2x2x256
        self.sigma  = nn.Conv2d(kernel_size=3,
                                stride=1,
                                in_channels=256,
                                out_channels=256) # 2x2x256

    def forward(self, x):
        x     = self.conv1(x)
        x     = self.conv2(x)
        x     = self.conv3(x)
        x     = self.conv4(x)

        mu    = self.mu(x)
        sigma = self.sigma(x)

        return mu, sigma


class DeConvBlock(nn.Module):
    def __init__(self,
                 in_channels: int = 256,
                 out_channels: int = 128,
                 use_residual: bool = True,
                 kernel_size: int = 3,
                 padding: int = 1,
                 n_repeats: int = 4):
        super().__init__()

        self.conv = ConvBlock(in_channels=in_channels,
                              out_channels=out_channels,
                              padding=padding,
                              stride=1,
                              n_repeats=n_repeats,
                              use_residual=use_residual)
        self.conv.conv_proj = nn.Conv2d(kernel_size=1,
                                   in_channels=in_channels,
                                   out_channels=out_channels,
                                   stride=1) if use_residual else nn.Identity()

    def forward(self, x):
        x = F.interpolate(x, scale_factor=2)
        x = self.conv(x)
        return x

class Decoder(nn.Module):
    def __init__(self,
                 use_residual: bool = True
                 ):
        super().__init__()

        self.conv1 = DeConvBlock(in_channels=256,
                                 out_channels=128,
                                 padding=1,
                                 n_repeats=5,
                                 use_residual=True) # (B, 256, 2, 2) => (B, 128, 4, 4)
        self.conv2 = DeConvBlock(in_channels=128,
                                 out_channels=64,
                                 n_repeats=5,
                                 use_residual=True
                                 ) # (128, 4, 4) => (64, 8, 8)
        self.conv3 = DeConvBlock(in_channels=64,
                                 out_channels=32,
                                 n_repeats=6,
                                 use_residual=True
                                 ) # (64, 8, 8) => (32, 16, 16)
        self.conv4 = DeConvBlock(in_channels=32,
                                 out_channels=8,
                                 n_repeats=6,
                                 use_residual=True
                                 ) # (32, 16, 16) => (8, 32, 32)
        self.conv5 = DeConvBlock(in_channels=8,
                                 out_channels=3,
                                 n_repeats=6,
                                 use_residual=use_residual) # (3, 64, 64)

    def forward(self, x):
        # x is (B, 2, 2, 256)
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x = self.conv4(x)
        x = self.conv5(x)
        x = F.sigmoid(x)
        return x


class AutoEncoder(nn.Module):
    def __init__(self,
                 use_residual: bool = True):
        super().__init__()

        self.encoder = Encoder(use_residual=use_residual)
        self.decoder = Decoder(use_residual=use_residual)

    def reparameterize(self,
                       mu: torch.Tensor,
                       sigma: torch.Tensor):
        std = torch.exp(0.5 * sigma)
        noise = torch.randn_like(std)
        z = mu + std * noise
        return z

    def forward(self, x):
        mu, sigma = self.encoder(x)
        z         = self.reparameterize(mu, sigma)
        x_hat     = self.decoder(z)
        return x_hat, mu, sigma



if __name__ == "__main__":
    enc =  Encoder(use_residual=True)
    dec =  Decoder(use_residual=True)
    aut = AutoEncoder(use_residual=True)

    print(f"Number of parameters in Encoder: {sum([p.numel() for p in enc.parameters()])}")
    print(f"Number of parameters in Decoder: {sum([p.numel() for p in dec.parameters()])}")
    print(f"Number of parameters in AutoEncoder: {sum([p.numel() for p in aut.parameters()])}")

    x = torch.randn(32, 3, 64, 64)
    y = enc(x)
    z = dec(y[0])

    x_hat, mu, sigma = aut(x)
    print(y[0].shape, y[1].shape, z.shape)
    print(x_hat.shape, mu.shape, sigma.shape)







