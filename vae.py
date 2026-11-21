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
        self.use_residual = use_residual
        if use_residual and (stride != 1 or in_channels != out_channels):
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

        if self.use_residual:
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
                       stride=stride,
                       use_residual=use_residual
                       )]
        for i in range(1, n_repeats): # e.g., next 3 layers
            layers.append(Conv(in_channels=out_channels,
                               out_channels=out_channels,
                               stride=1,
                               padding=padding,
                               use_residual=use_residual))

        self.layers = nn.ModuleList(layers)


    def forward(self, x):
        for layer in self.layers:
            x = layer(x)

        return x

class Encoder(nn.Module):
    def __init__(self,
                 use_residual: bool = True):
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

        self.mu     = nn.Linear(4 * 4 * 256, 32)
        self.logvar  = nn.Linear(4 * 4 * 256, 32)

        nn.init.xavier_uniform_(self.mu.weight)
        nn.init.zeros_(self.mu.bias)
        nn.init.xavier_uniform_(self.logvar.weight)
        nn.init.zeros_(self.logvar.bias)


    def forward(self, x):
        x     = self.conv1(x)
        x     = self.conv2(x)
        x     = self.conv3(x)
        x     = self.conv4(x)

        x = x.contiguous().view(x.size(0), -1) # (B, C, H, W) => (B, 4096)
        mu    = self.mu(x)
        logvar = self.logvar(x)

        return mu, logvar


class DeConvBlock(nn.Module):
    def __init__(self,
                 in_channels: int = 256,
                 out_channels: int = 128,
                 use_residual: bool = True,
                 n_repeats: int = 4):
        super().__init__()

        self.use_residual = use_residual
        layers = []
        for i in range(0, n_repeats - 1): # e.g., next 3 layers
            layers.append(Conv(in_channels=in_channels,
                               out_channels=in_channels,
                               stride=1,
                               padding=1,
                               use_residual=use_residual))


        layers.append(Conv(in_channels=in_channels,
                           out_channels=out_channels,
                           stride=1,
                           padding=1,
                           use_residual=use_residual
                           ))
        self.layers = nn.ModuleList(layers)

    def forward(self, x):
        x = F.interpolate(x, scale_factor=2)
        for layer in self.layers:
            x = layer(x)

        return x

class Decoder(nn.Module):
    def __init__(self,
                 use_residual: bool = True
                 ):
        super().__init__()

        self.layer1= nn.Linear(32, 4096)
        self.conv1 = DeConvBlock(in_channels=256,
                                 out_channels=128,
                                 n_repeats=4,
                                 use_residual=use_residual) # (B, 256, 4, 4) => (B, 128, 8, 8)
        self.conv2 = DeConvBlock(in_channels=128,
                                 out_channels=64,
                                 n_repeats=5,
                                 use_residual=use_residual
                                 ) # (128, 8, 8) => (64, 16, 16)
        self.conv3 = DeConvBlock(in_channels=64,
                                 out_channels=32,
                                 n_repeats=5,
                                 use_residual=use_residual
                                 ) # (64, 16, 16) => (32, 32, 32), 
        self.conv4 = DeConvBlock(in_channels=32,
                                 out_channels=16,
                                 n_repeats=5,
                                 use_residual=use_residual
                                 ) # (32, 32, 32) => (32, 64, 64)
        self.conv5 = nn.Conv2d(kernel_size=3,
                               in_channels=16,
                               out_channels=3,
                               stride=1,
                               padding=1)

        nn.init.xavier_uniform_(self.conv5.weight)
        if self.conv5.bias is not None:
            nn.init.zeros_(self.conv5.bias)


    def forward(self, x):
        x = self.layer1(x).view(-1, 256, 4, 4)
        # x is (B, 4, 4, 256)
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x = self.conv4(x)
        x = F.sigmoid(self.conv5(x))
        return x


class AutoEncoder(nn.Module):
    def __init__(self,
                 use_residual: bool = True):
        super().__init__()

        self.encoder = Encoder(use_residual=use_residual)
        self.decoder = Decoder(use_residual=use_residual)

    def reparameterize(self,
                       mu: torch.Tensor,
                       logvar: torch.Tensor):
        std   = torch.exp(0.5 * logvar)
        noise = torch.randn_like(std)
        z     = mu + std * noise
        return z

    def encode(self, x):
        mu, logvar = self.encoder(x)
        logvar     = logvar.clamp(min=-10.0, max=2.0)
        z          = self.reparameterize(mu, logvar)
        return z

    def decode(self, z):
        return self.decoder(z)

    def forward(self, x):
        mu, logvar = self.encoder(x)
        logvar     = logvar.clamp(min=-10.0, max=2.0)
        z          = self.reparameterize(mu, logvar)
        x_hat      = self.decoder(z)
        return x_hat, mu, logvar

    def load_weights(self,
                           file_path: str = "autoencoder_weights.pt"):
        import os
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"Provided file path {file_path} does not exists!")
        if not os.path.isfile(file_path):
            raise FileNotFoundError(f"{file_path} is not a file!")

        sd = torch.load(file_path,
                        map_location="cpu",
                        weights_only=True
                        )
        self.encoder.load_state_dict(sd['encoder_state_dict'])
        self.decoder.load_state_dict(sd['decoder_state_dict'])

        print("Weights loaded successfully")

    def save_weights(self,
                     file_path: str = "autoencoder_weights.pt"):
        data = {
            "encoder_state_dict": self.encoder.state_dict(),
            "decoder_state_dict": self.decoder.state_dict()
        }

        torch.save(data, file_path)



if __name__ == "__main__":
    from matplotlib import pyplot as plt
    import numpy as np
    enc =  Encoder(use_residual=True)
    dec =  Decoder(use_residual=True)
    aut = AutoEncoder(use_residual=True)
    aut.load_weights()
    print(aut.encoder.logvar.weight.max())

    print(f"Number of parameters in Encoder: {sum([p.numel() for p in enc.parameters()])}")
    print(f"Number of parameters in Decoder: {sum([p.numel() for p in dec.parameters()])}")
    print(f"Number of parameters in AutoEncoder: {sum([p.numel() for p in aut.parameters()])}")

    import time
    x = torch.randn(16, 3, 64, 64)
    t0 = time.time()
    y = enc(x)
    print(time.time() - t0)
    t1 = time.time()
    z = dec(y[0])
    print(time.time() - t1)

    x_hat, mu, sigma = aut(x)
    print(y[0].shape, y[1].shape, z.shape)
    print(x_hat.shape, mu.mean(), torch.exp(sigma.mean()))

    fig, axes = plt.subplots(nrows=4,
                             ncols=4,
                             figsize=(20, 20),
                             sharey=True,
                             sharex=True
                             )
    axes = axes.flatten()
    # x_hat is of the shape (B, C, H, W). Permute to (B, H, W, C) for plotting and convert to numpy
    x_hat = x_hat.detach().permute(0, 2, 3, 1).numpy()
    for i, (ax, x) in enumerate(zip(axes, x_hat)):
        ax.imshow(x)

    plt.show()







