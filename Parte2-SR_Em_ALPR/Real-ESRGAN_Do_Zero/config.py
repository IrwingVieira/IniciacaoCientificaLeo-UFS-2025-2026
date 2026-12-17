import torch
import cv2
import albumentations as A
from albumentations.pytorch import ToTensorV2

# True para carregar o seu backup do Estágio 1 (gen.pth)
LOAD_MODEL = True
SAVE_MODEL = True
CHECKPOINT_GEN = "gen.pth"
CHECKPOINT_DISC = "disc.pth"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

TRAINING_STAGE = "esrgan" # Estágio 1 - esrnet (gen train) # Estágio 2 - esrgan (gen + disc train).

# A taxa de aprendizado interfere na acurácia de reconstrução da imagem.
LEARNING_RATE = 2e-4 if TRAINING_STAGE == "esrnet" else 5e-5
NUM_EPOCHS = 50
BATCH_SIZE = 8    # Ideal para os 4GB de VRAM da RTX 3050
NUM_WORKERS = 2

SCALE = 2         # Mantendo a escala x2 (64x64 -> 128x128) do seu Estágio 1
HIGH_RES = 128
LOW_RES = HIGH_RES // SCALE
IMG_CHANNELS = 3

# Pesos calibrados para domínio de texto/placas (protegendo a fidelidade L1)
LAMBDA_L1 = 1.0
LAMBDA_VGG = 0.1
LAMBDA_ADV = 0.005

# 1. Molde 128x128 (High-Res): Mantém a proporção da placa no centro e preenche com preto 
both_transforms = A.Compose(
    [
        A.LongestMaxSize(max_size=HIGH_RES, interpolation=cv2.INTER_CUBIC),
        A.PadIfNeeded(
            min_height=HIGH_RES,
            min_width=HIGH_RES,
            border_mode=cv2.BORDER_CONSTANT,
        ),
    ]
)

# 2. Transformação final usada pelo dataset.py para converter arrays [0, 1] em tensores PyTorch
to_tensor_transform = A.Compose(
    [
        ToTensorV2(),
    ]
)

# 3. Molde 64x64 (Low-Res) para imagens de teste/inferência na pasta test_images/
test_transform = A.Compose(
    [
        A.LongestMaxSize(max_size=LOW_RES, interpolation=cv2.INTER_CUBIC),
        A.PadIfNeeded(
            min_height=LOW_RES,
            min_width=LOW_RES,
            border_mode=cv2.BORDER_CONSTANT,
        ),
        A.Normalize(mean=[0, 0, 0], std=[1, 1, 1], max_pixel_value=255.0),
        ToTensorV2(),
    ]
)