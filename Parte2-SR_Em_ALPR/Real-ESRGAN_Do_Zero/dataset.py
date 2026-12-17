import os
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
import config
from degradations import apply_second_order_degradation


class MyImageFolder(Dataset):
    """
    Carrega imagens de 'root_dir' (aceita tanto imagens soltas na pasta quanto em subpastas)
    e aplica a degradação de 2ª ordem do Real-ESRGAN em tempo de execução.
    """
    def __init__(self, root_dir):
        super().__init__()
        self.image_paths = []
        valid_exts = (".png", ".jpg", ".jpeg", ".bmp", ".webp")

        if os.path.exists(root_dir):
            for root, _, files in os.walk(root_dir):
                for file in files:
                    if file.lower().endswith(valid_exts):
                        self.image_paths.append(os.path.join(root, file))

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, index):
        img_path = self.image_paths[index]
        image = cv2.imread(img_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        # Aplica o molde 128x128 com bordas pretas (sem distorcer a proporção da placa)
        hr_mold = config.both_transforms(image=image)["image"]

        # Gera a imagem Low-Res usando o modelo de degradação de 2ª ordem do Real-ESRGAN
        lr_np, hr_np = apply_second_order_degradation(hr_mold, config.LOW_RES)

        # Converte para Tensor PyTorch (C, H, W)
        low_res = config.to_tensor_transform(image=lr_np)["image"]
        high_res = config.to_tensor_transform(image=hr_np)["image"]

        return low_res, high_res


def create_synthetic_test_card(size=256):
    """
    Cria um cartão de teste nítido (estilo a roda e os textos da Figura 5 do artigo)
    caso o usuário ainda não tenha colocado fotos reais nas pastas 'data/' ou 'test_images/'.
    Isso permite ver claramente o efeito de ringing/overshoot (Sinc), blur e ruído JPEG!
    """
    card = np.full((size, size, 3), 235, dtype=np.uint8)
    center = (size // 2, size // 2)
    radius = size // 3

    # Círculo e linhas radiais (como na Figura 5 do paper do Xintao Wang)
    cv2.circle(card, center, radius, (20, 20, 20), 3, lineType=cv2.LINE_AA)
    for angle in range(0, 360, 45):
        rad = np.deg2rad(angle)
        x2 = int(center[0] + radius * np.cos(rad))
        y2 = int(center[1] + radius * np.sin(rad))
        cv2.line(card, center, (x2, y2), (20, 20, 20), 2, lineType=cv2.LINE_AA)

    # Retângulos coloridos e texto para ver o ruído e os blocos de JPEG
    cv2.rectangle(card, (15, 15), (85, 55), (220, 50, 40), -1)
    cv2.rectangle(card, (size - 85, 15), (size - 15, 55), (40, 120, 220), -1)
    cv2.putText(
        card,
        "Real-ESRGAN",
        (25, size - 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (10, 10, 10),
        2,
        lineType=cv2.LINE_AA,
    )
    return card


def test_dataset():
    print("Testando o pipeline de Degradação de 2ª Ordem + Molde 128x128...")

    # 1. Tenta buscar uma imagem real nas pastas 'data/' ou 'test_images/'
    sample_img = None
    for folder in ["data", "test_images"]:
        ds = MyImageFolder(root_dir=folder)
        if len(ds) > 0:
            print(f"=> Imagem real encontrada em '{folder}/': {ds.image_paths[0]}")
            img_bgr = cv2.imread(ds.image_paths[0])
            img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
            # Aplica exatamente o molde 128x128 com borda preta do config.py
            sample_img = config.both_transforms(image=img_rgb)["image"]
            break

    # 2. Se não achar nenhuma imagem nas pastas, gera o cartão de teste da Figura 5 do paper
    if sample_img is None:
        print("=> Nenhuma imagem encontrada em 'data/' ou 'test_images/'.")
        print("=> Gerando cartão de teste sintético (estilo Figura 5 do artigo) para validação visual...")
        sample_img = create_synthetic_test_card(size=config.HIGH_RES)

    # Aplica a degradação de 2ª ordem (reduzindo de HIGH_RES para LOW_RES)
    lr_np, hr_np = apply_second_order_degradation(sample_img, low_res_size=config.LOW_RES)

    # Converte para Tensor para validar os formatos do PyTorch
    lr_tensor = config.to_tensor_transform(image=lr_np)["image"]
    hr_tensor = config.to_tensor_transform(image=hr_np)["image"]
    print(f"Sucesso nos Tensores! Low-Res: {lr_tensor.shape} | High-Res: {hr_tensor.shape}")

    # Salva uma imagem comparativa lado a lado (HR Original no Molde vs LR Degradada ampliada)
    hr_vis = (hr_np * 255.0).astype(np.uint8)
    lr_vis = (lr_np * 255.0).astype(np.uint8)
    # Amplia a LR sem suavizar (INTER_NEAREST) para você enxergar os pixels, o blur e o ringing
    lr_upscaled = cv2.resize(lr_vis, (config.HIGH_RES, config.HIGH_RES), interpolation=cv2.INTER_NEAREST)

    comparison = np.hstack([hr_vis, lr_upscaled])
    comparison_bgr = cv2.cvtColor(comparison, cv2.COLOR_RGB2BGR)
    output_filename = "comparacao_degradacao.png"
    cv2.imwrite(output_filename, comparison_bgr)
    print(f"=> Prova visual salva no arquivo '{output_filename}'! Abra essa imagem para ver a placa no molde.")

if __name__ == "__main__":
    test_dataset()