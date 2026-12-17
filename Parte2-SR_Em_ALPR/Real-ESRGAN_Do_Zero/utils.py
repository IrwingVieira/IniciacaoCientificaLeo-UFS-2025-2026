import os
import cv2
import torch
import numpy as np
from PIL import Image
from torchvision.utils import save_image
import config
from degradations import apply_second_order_degradation
def save_checkpoint(model, optimizer, filename="my_checkpoint.pth.tar"):
    print(f"=> Salvando checkpoint em '{filename}'")
    checkpoint = {
        "state_dict": model.state_dict(),
        "optimizer": optimizer.state_dict(),
    }
    torch.save(checkpoint, filename)


def load_checkpoint(checkpoint_file, model, optimizer=None, lr=config.LEARNING_RATE):
    if not os.path.exists(checkpoint_file):
        print(f"=> Aviso: Checkpoint '{checkpoint_file}' não encontrado. Iniciando com pesos do zero.")
        return
    print(f"=> Carregando checkpoint '{checkpoint_file}'")
    checkpoint = torch.load(checkpoint_file, map_location=config.DEVICE)

    if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        model.load_state_dict(checkpoint["state_dict"])
        if optimizer is not None and "optimizer" in checkpoint:
            optimizer.load_state_dict(checkpoint["optimizer"])
            for param_group in optimizer.param_groups:
                param_group["lr"] = lr
    else:
        model.load_state_dict(checkpoint)


def plot_examples(low_res_folder, gen, output_folder="saved"):
    """
    Testa o Gerador nas imagens de 'low_res_folder' e salva em 'output_folder' um comparativo:
    [Esquerda: Entrada Low-Res (32x32) | Direita: Saída Super-Resolvida pela Rede (128x128)]
    """
    os.makedirs(low_res_folder, exist_ok=True)
    os.makedirs(output_folder, exist_ok=True)

    valid_exts = (".png", ".jpg", ".jpeg", ".bmp", ".webp")
    files = [f for f in os.listdir(low_res_folder) if f.lower().endswith(valid_exts)]

    # Se só tiver o 'exemplo_teste.png' antigo ou estiver vazia, mas já houver placas em data/,
    # cria 3 placas reais degradadas em test_images/ para você acompanhar o progresso!
    if files == ["exemplo_teste.png"] or len(files) == 0:
        data_imgs = []
        if os.path.exists("data"):
            for root, _, fnames in os.walk("data"):
                for f in fnames:
                    if f.lower().endswith(valid_exts):
                        data_imgs.append(os.path.join(root, f))
        if len(data_imgs) > 0:
            old_test = os.path.join(low_res_folder, "exemplo_teste.png")
            if os.path.exists(old_test):
                os.remove(old_test)
            for idx, img_path in enumerate(data_imgs[:3]):
                img_bgr = cv2.imread(img_path)
                if img_bgr is not None:
                    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
                    hr_mold = config.both_transforms(image=img_rgb)["image"]
                    lr_np, _ = apply_second_order_degradation(hr_mold, config.LOW_RES)
                    lr_uint8 = (lr_np * 255.0).astype(np.uint8)
                    out_name = os.path.join(low_res_folder, f"placa_teste_{idx}.png")
                    cv2.imwrite(out_name, cv2.cvtColor(lr_uint8, cv2.COLOR_RGB2BGR))
            files = [f for f in os.listdir(low_res_folder) if f.lower().endswith(valid_exts)]

    if not files:
        return

    gen.eval()
    with torch.no_grad():
        for file in files:
            img_path = os.path.join(low_res_folder, file)
            image = Image.open(img_path).convert("RGB")
            img_np = np.asarray(image)

            # Aplica o molde 32x32 na imagem de teste
            lr_tensor = (
                config.test_transform(image=img_np)["image"]
                .unsqueeze(0)
                .to(config.DEVICE)
            )

            # Passa pelo Gerador (sai 128x128) e garante intervalo [0, 1]
            upscaled_img = torch.clamp(gen(lr_tensor), 0.0, 1.0)

            # Amplia a imagem LR de entrada para 128x128 (sem suavizar) só para comparar lado a lado
            lr_upsampled_vis = torch.nn.functional.interpolate(
                lr_tensor, size=(config.HIGH_RES, config.HIGH_RES), mode="nearest"
            )

            # Junta [Entrada Low-Res | Saída do Modelo] lado a lado e salva em saved/
            comparison = torch.cat([lr_upsampled_vis, upscaled_img], dim=3)
            save_image(comparison, os.path.join(output_folder, file))
    gen.train()