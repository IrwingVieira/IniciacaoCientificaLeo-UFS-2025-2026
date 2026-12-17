import torch.nn as nn
from torchvision.models import vgg19, VGG19_Weights
import config


class VGGLoss(nn.Module):
    """
    Calcula a Perceptual Loss usando os mapas de características da VGG19 pré-treinada
    antes da ativação (conforme Seção 4.1 do artigo Real-ESRGAN).
    """
    def __init__(self):
        super().__init__()
        # Usa a API moderna de pesos do Torchvision sem warnings
        weights = VGG19_Weights.DEFAULT
        self.vgg = vgg19(weights=weights).features[:35].eval().to(config.DEVICE)

        for param in self.vgg.parameters():
            param.requires_grad = False

        # No Real-ESRGAN (BasicSR), L1Loss também é amplamente usada entre as features da VGG
        self.loss = nn.L1Loss()

    def forward(self, input_img, target_img):
        vgg_input_features = self.vgg(input_img)
        vgg_target_features = self.vgg(target_img)
        loss = self.loss(vgg_input_features, vgg_target_features)
        # Bug do código original corrigido: antes faltava este 'return loss'!
        return loss