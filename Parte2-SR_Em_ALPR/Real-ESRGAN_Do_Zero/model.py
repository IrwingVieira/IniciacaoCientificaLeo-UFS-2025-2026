import torch
from torch import nn
import torch.nn.functional as F
from torch.nn.utils import spectral_norm


class ConvBlock(nn.Module):
    """
    Bloco básico de Convolução + Ativação (LeakyReLU).
    Usado repetidamente dentro dos blocos densos (DenseResidualBlock).
    """

    def __init__(self, in_channels, out_channels, use_act=True, **kwargs):
        super().__init__()
        self.cnn = nn.Conv2d(
            in_channels,
            out_channels,
            **kwargs,
            bias=True,
        )
        # Se use_act for True, aplica LeakyReLU com inclinação 0.2 para negativos.
        # Se for False (última camada do bloco denso), passa direto (Identity).
        self.act = nn.LeakyReLU(0.2, inplace=True) if use_act else nn.Identity()

    def forward(self, x):
        return self.act(self.cnn(x))


class UpsampleBlock(nn.Module):
    """
    Bloco que dobra a resolução espacial (Altura e Largura) da imagem.
    Usa interpolação 'nearest' seguida de Convolução para evitar artefatos de 'tabuleiro de xadrez'
    (checkerboard artifacts) que costumam ocorrer com ConvTranspose2d.
    """

    def __init__(self, in_channels, scale_factor=2):
        super().__init__()
        self.upsample = nn.Upsample(scale_factor=scale_factor, mode="nearest")
        self.conv = nn.Conv2d(
            in_channels, in_channels, kernel_size=3, stride=1, padding=1, bias=True
        )
        self.act = nn.LeakyReLU(0.2, inplace=True)

    def forward(self, x):
        return self.act(self.conv(self.upsample(x)))


class DenseResidualBlock(nn.Module):
    """
    Bloco Residual Denso (5 convoluções conectadas densamente).
    Cada camada recebe como entrada a concatenação de TODAS as camadas anteriores do bloco.
    """

    def __init__(self, in_channels, channels=32, residual_beta=0.2):
        super().__init__()
        self.residual_beta = residual_beta
        self.blocks = nn.ModuleList()

        for i in range(5):
            self.blocks.append(
                ConvBlock(
                    # A cada passo i, somamos 'channels' (32) ao número de canais de entrada
                    in_channels=in_channels + channels * i,
                    # As 4 primeiras camadas geram 32 canais; a última (i=4) volta para in_channels (64)
                    out_channels=channels if i <= 3 else in_channels,
                    kernel_size=3,
                    stride=1,
                    padding=1,
                    # A última camada (i=4) não usa ativação antes de somar ao resíduo
                    use_act=True if i <= 3 else False,
                )
            )

    def forward(self, x):
        new_inputs = x
        for block in self.blocks:
            out = block(new_inputs)
            # Concatena na dimensão dos canais (dim=1)
            new_inputs = torch.cat([new_inputs, out], dim=1)

        # Residual Scaling: multiplica por 0.2 antes de somar à entrada original x
        return self.residual_beta * out + x


class RRDB(nn.Module):
    """
    Residual in Residual Dense Block (RRDB).
    Empilha 3 DenseResidualBlocks em sequência com mais uma conexão residual por fora.
    """

    def __init__(self, in_channels, residual_beta=0.2):
        super().__init__()
        self.residual_beta = residual_beta
        self.rrdb = nn.Sequential(
            *[DenseResidualBlock(in_channels, residual_beta=residual_beta) for _ in range(3)]
        )

    def forward(self, x):
        return self.rrdb(x) * self.residual_beta + x


class Generator(nn.Module):
    """
    Gerador do Real-ESRGAN (também chamado de RRDBNet no artigo de Xintao Wang).
    Suporta fatores de escala x4, x2 e x1 usando PixelUnshuffle conforme a Figura 4 do paper.
    """

    def __init__(self, in_channels=3, num_channels=64, num_blocks=23, scale=4):
        super().__init__()
        self.scale = scale

        # Implementação da Figura 4 do artigo Real-ESRGAN:
        # Se a escala for x2 ou x1, reduzimos o tamanho espacial da entrada e jogamos para os canais
        if scale == 2:
            self.pixel_unshuffle = nn.PixelUnshuffle(downscale_factor=2)
            conv_in_channels = in_channels * 4  # 3 * (2^2) = 12 canais
        elif scale == 1:
            self.pixel_unshuffle = nn.PixelUnshuffle(downscale_factor=4)
            conv_in_channels = in_channels * 16  # 3 * (4^2) = 48 canais
        else:
            # Escala padrão x4: não precisa de PixelUnshuffle
            self.pixel_unshuffle = nn.Identity()
            conv_in_channels = in_channels

        # 1. Primeira convolução (extração rasa de características)
        self.initial = nn.Conv2d(
            conv_in_channels,
            num_channels,
            kernel_size=3,
            stride=1,
            padding=1,
            bias=True,
        )

        # 2. Tronco principal com os blocos RRDB (extração profunda)
        self.residual = nn.Sequential(
            *[RRDB(num_channels) for _ in range(num_blocks)]
        )
        self.conv_body = nn.Conv2d(
            num_channels, num_channels, kernel_size=3, stride=1, padding=1
        )

        # 3. Upsampling (sempre aumenta 4x: 2x no primeiro bloco + 2x no segundo bloco)
        self.upsamples = nn.Sequential(
            UpsampleBlock(num_channels, scale_factor=2),
            UpsampleBlock(num_channels, scale_factor=2),
        )

        # 4. Camadas finais de reconstrução para voltar a 3 canais (RGB)
        self.final = nn.Sequential(
            nn.Conv2d(num_channels, num_channels, kernel_size=3, stride=1, padding=1, bias=True),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(num_channels, in_channels, kernel_size=3, stride=1, padding=1, bias=True),
        )

    def forward(self, x):
        # Aplica PixelUnshuffle (se scale=2 ou 1) ou passa direto (se scale=4)
        feat = self.pixel_unshuffle(x)

        initial = self.initial(feat)
        # Conexão residual global ao redor de todos os blocos RRDB
        body_out = self.conv_body(self.residual(initial)) + initial

        upsampled = self.upsamples(body_out)
        return self.final(upsampled)


class Discriminator(nn.Module):
    """
    Discriminador U-Net com Spectral Normalization (UNetDiscriminatorSN)
    implementado exatamente conforme a Figura 6 e Seção 3.4 do artigo Real-ESRGAN.
    Mantemos o nome da classe 'Discriminator' para compatibilidade direta com o train.py!
    """

    def __init__(self, in_channels=3, num_feat=64, skip_connection=True):
        super().__init__()
        self.skip_connection = skip_connection
        norm = spectral_norm

        # Camada inicial (mantém resolução H x W)
        self.conv0 = nn.Conv2d(in_channels, num_feat, kernel_size=3, stride=1, padding=1)

        # Downsampling (Encoder da U-Net)
        self.conv1 = norm(nn.Conv2d(num_feat, num_feat * 2, kernel_size=4, stride=2, padding=1, bias=False))
        self.conv2 = norm(nn.Conv2d(num_feat * 2, num_feat * 4, kernel_size=4, stride=2, padding=1, bias=False))
        self.conv3 = norm(nn.Conv2d(num_feat * 4, num_feat * 8, kernel_size=4, stride=2, padding=1, bias=False))

        # Upsampling (Decoder da U-Net)
        self.conv4 = norm(nn.Conv2d(num_feat * 8, num_feat * 4, kernel_size=3, stride=1, padding=1, bias=False))
        self.conv5 = norm(nn.Conv2d(num_feat * 4, num_feat * 2, kernel_size=3, stride=1, padding=1, bias=False))
        self.conv6 = norm(nn.Conv2d(num_feat * 2, num_feat, kernel_size=3, stride=1, padding=1, bias=False))

        # Camadas finais de classificação densa por pixel
        self.conv7 = norm(nn.Conv2d(num_feat, num_feat, kernel_size=3, stride=1, padding=1, bias=False))
        self.conv8 = norm(nn.Conv2d(num_feat, num_feat, kernel_size=3, stride=1, padding=1, bias=False))
        self.conv9 = nn.Conv2d(num_feat, 1, kernel_size=3, stride=1, padding=1)

        self.lrelu = nn.LeakyReLU(negative_slope=0.2, inplace=True)

    def forward(self, x):
        # Encoder (reduz tamanho espacial em 2x a cada passo)
        x0 = self.lrelu(self.conv0(x))  # (B, 64, H, W)
        x1 = self.lrelu(self.conv1(x0))  # (B, 128, H/2, W/2)
        x2 = self.lrelu(self.conv2(x1))  # (B, 256, H/4, W/4)
        x3 = self.lrelu(self.conv3(x2))  # (B, 512, H/8, W/8)

        # Decoder (aumenta tamanho espacial em 2x e soma as Skip Connections tracejadas da Figura 6)
        x3 = F.interpolate(x3, scale_factor=2, mode="bilinear", align_corners=False)
        x4 = self.lrelu(self.conv4(x3))
        if self.skip_connection:
            x4 = x4 + x2

        x4 = F.interpolate(x4, scale_factor=2, mode="bilinear", align_corners=False)
        x5 = self.lrelu(self.conv5(x4))
        if self.skip_connection:
            x5 = x5 + x1

        x5 = F.interpolate(x5, scale_factor=2, mode="bilinear", align_corners=False)
        x6 = self.lrelu(self.conv6(x5))
        if self.skip_connection:
            x6 = x6 + x0

        # Refinamento final por pixel -> Retorna mapa (B, 1, H, W)
        out = self.lrelu(self.conv7(x6))
        out = self.lrelu(self.conv8(out))
        out = self.conv9(out)
        return out


def initialize_weights(model, scale=0.1):
    """
    Inicialização Kaiming Normal multiplicada por um fator pequeno (0.1).
    Essencial no artigo da ESRGAN/Real-ESRGAN para evitar que os gradientes explodam
    nas primeiras iterações de treinamento sem Batch Normalization.
    """
    for m in model.modules():
        if isinstance(m, (nn.Conv2d, nn.Linear)):
            nn.init.kaiming_normal_(m.weight.data, a=0, mode="fan_in")
            m.weight.data *= scale
            if m.bias is not None:
                nn.init.constant_(m.bias.data, 0.0)


def test_generator():
    print("Testando o Gerador do Real-ESRGAN (Etapa 1)...")
    # Exemplo com imagens 32x32 em lote de 2
    x = torch.randn((2, 3, 32, 32))

    # Teste para escala x4 (padrão)
    gen_x4 = Generator(in_channels=3, num_channels=64, num_blocks=6, scale=4)
    initialize_weights(gen_x4)
    out_x4 = gen_x4(x)
    print(f"[Escala x4] Entrada: {x.shape} -> Saída: {out_x4.shape} (Esperado: 2, 3, 128, 128)")

    # Teste para escala x2 (usando PixelUnshuffle)
    gen_x2 = Generator(in_channels=3, num_channels=64, num_blocks=6, scale=2)
    initialize_weights(gen_x2)
    out_x2 = gen_x2(x)
    print(f"[Escala x2] Entrada: {x.shape} -> Saída: {out_x2.shape} (Esperado: 2, 3, 64, 64)")

    # Teste do Discriminador U-Net com Spectral Normalization (Etapa 3)
    disc = Discriminator(in_channels=3)
    disc_out = disc(out_x4)
    print(
        f"[Discriminador U-Net SN] Entrada: {out_x4.shape} -> Mapa de Saída por Pixel: {disc_out.shape} (Esperado: 2, 1, 128, 128)")


if __name__ == "__main__":
    test_generator()