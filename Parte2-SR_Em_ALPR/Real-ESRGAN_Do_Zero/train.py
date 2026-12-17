import os
import cv2
import torch
from torch import nn, optim
from torch.utils.data import DataLoader
from tqdm import tqdm

import config
from dataset import MyImageFolder, create_synthetic_test_card
from loss import VGGLoss
from model import Generator, Discriminator, initialize_weights
from utils import load_checkpoint, save_checkpoint, plot_examples

torch.backends.cudnn.benchmark = True


def train_fn(
    loader,
    disc,
    gen,
    opt_gen,
    opt_disc,
    l1,
    bce,
    vgg_loss,
    g_scaler,
    d_scaler,
    tb_step,
    stage="esrgan",
):
    """
    Executa uma época de treinamento do Real-ESRGAN.
    Suporta os 2 estágios descritos na Seção 3.4 do artigo:
      - stage="esrnet": Treina apenas o Gerador com L1 loss.
      - stage="esrgan": Treina Gerador + Discriminador U-Net SN com L1 + Perceptual VGG + GAN loss.
    """
    loop = tqdm(loader, leave=True)
    use_amp = config.DEVICE == "cuda"

    for idx, (low_res, high_res) in enumerate(loop):
        high_res = high_res.to(config.DEVICE)
        low_res = low_res.to(config.DEVICE)

        # =====================================================================
        # ESTÁGIO 1: Real-ESRNet (Apenas L1 Loss para inicialização estável)
        # =====================================================================
        if stage == "esrnet":
            with torch.amp.autocast(device_type=config.DEVICE, enabled=use_amp):
                fake = gen(low_res)
                gen_loss = l1(fake, high_res)

            opt_gen.zero_grad()
            g_scaler.scale(gen_loss).backward()
            g_scaler.step(opt_gen)
            g_scaler.update()

            tb_step += 1
            loop.set_postfix(stage="Real-ESRNet", l1=f"{gen_loss.item():.4f}")
            continue

        # =====================================================================
        # ESTÁGIO 2: Real-ESRGAN (Discriminador U-Net SN + L1 + VGG + GAN Loss)
        # =====================================================================
        # 1. Treina o Discriminador U-Net (Classificação por pixel: Real=1, Fake=0)
        with torch.amp.autocast(device_type=config.DEVICE, enabled=use_amp):
            fake = gen(low_res)
            disc_real_out = disc(high_res)
            disc_fake_out = disc(fake.detach())

            loss_disc_real = bce(disc_real_out, torch.ones_like(disc_real_out))
            loss_disc_fake = bce(disc_fake_out, torch.zeros_like(disc_fake_out))
            loss_disc = (loss_disc_real + loss_disc_fake) / 2.0

        opt_disc.zero_grad()
        d_scaler.scale(loss_disc).backward()
        d_scaler.step(opt_disc)
        d_scaler.update()

        # 2. Treina o Gerador (Pesos da Seção 4.1 do artigo: L1=1.0, VGG=1.0, GAN=0.1)
        with torch.amp.autocast(device_type=config.DEVICE, enabled=use_amp):
            disc_fake_for_gen = disc(fake)
            l1_loss = config.LAMBDA_L1 * l1(fake, high_res)
            loss_for_vgg = config.LAMBDA_VGG * vgg_loss(fake, high_res)
            adversarial_loss = config.LAMBDA_ADV * bce(
                disc_fake_for_gen, torch.ones_like(disc_fake_for_gen)
            )

            gen_loss = l1_loss + loss_for_vgg + adversarial_loss

        opt_gen.zero_grad()
        g_scaler.scale(gen_loss).backward()
        g_scaler.step(opt_gen)
        g_scaler.update()

        tb_step += 1

        if idx % 100 == 0 and idx > 0:
            plot_examples("test_images", gen)

        loop.set_postfix(
            d_loss=f"{loss_disc.item():.4f}",
            l1=f"{l1_loss.item():.4f}",
            vgg=f"{loss_for_vgg.item():.4f}",
            adv=f"{adversarial_loss.item():.4f}",
        )

    return tb_step


def ensure_sample_images_exist():
    """
    Garante que as pastas 'data/' e 'test_images/' existam e tenham pelo menos
    uma imagem para que o script nunca falhe caso o usuário rode direto.
    """
    os.makedirs("data", exist_ok=True)
    os.makedirs("test_images", exist_ok=True)
    os.makedirs("saved", exist_ok=True)

    dataset_check = MyImageFolder(root_dir="data")
    if len(dataset_check) == 0:
        print("=> Pasta 'data/' estava vazia. Criando imagem de exemplo para permitir o treino...")
        card = create_synthetic_test_card(size=256)
        cv2.imwrite("data/exemplo_treino.png", cv2.cvtColor(card, cv2.COLOR_RGB2BGR))

    test_check = MyImageFolder(root_dir="test_images")
    if len(test_check) == 0:
        card_small = create_synthetic_test_card(size=64)
        cv2.imwrite("test_images/exemplo_teste.png", cv2.cvtColor(card_small, cv2.COLOR_RGB2BGR))


def main(stage="esrgan"):
    ensure_sample_images_exist()

    # Diagnóstico detalhado da GPU
    print("=== DIAGNÓSTICO CUDA ===")
    print(f"torch.cuda.is_available(): {torch.cuda.is_available()}")
    print(f"torch.version.cuda: {torch.version.cuda}")
    if torch.cuda.is_available():
        print(f"Device Name: {torch.cuda.get_device_name(0)}")
    else:
        print("DICA: No Dell G15 com RTX 3050, isso geralmente ocorre se o PyTorch foi instalado sem suporte CUDA (versão CPU-only).")
        print("Instale a versão correta rodando no seu terminal do .venv:")
        print("pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118")
    print("========================")

    # Aviso explícito sobre o hardware em uso
    print(f"=> Dispositivo ativo: {config.DEVICE.upper()}")
    if config.DEVICE == "cuda":
        print(f"=> Placa de Vídeo Detectada: {torch.cuda.get_device_name(0)}")
    else:
        print("=> AVISO: Nenhuma GPU CUDA compatível foi encontrada. O treinamento rodará na CPU (ficará lento).")

    dataset = MyImageFolder(root_dir="data")
    loader = DataLoader(
        dataset,
        batch_size=config.BATCH_SIZE,
        shuffle=True,
        pin_memory=(config.DEVICE == "cuda"),
        num_workers=config.NUM_WORKERS,
    )

    gen = Generator(in_channels=3, scale=config.SCALE).to(config.DEVICE)
    disc = Discriminator(in_channels=3).to(config.DEVICE)
    initialize_weights(gen)

    # Betas (0.9, 0.99) conforme implementação oficial do Real-ESRGAN no BasicSR
    opt_gen = optim.Adam(gen.parameters(), lr=config.LEARNING_RATE, betas=(0.9, 0.99))
    opt_disc = optim.Adam(disc.parameters(), lr=config.LEARNING_RATE, betas=(0.9, 0.99))

    tb_step = 0
    l1 = nn.L1Loss()
    bce = nn.BCEWithLogitsLoss()
    vgg_loss = VGGLoss()

    gen.train()
    disc.train()

    use_amp = config.DEVICE == "cuda"
    g_scaler = torch.amp.GradScaler(config.DEVICE, enabled=use_amp)
    d_scaler = torch.amp.GradScaler(config.DEVICE, enabled=use_amp)

    if config.LOAD_MODEL:
        load_checkpoint(config.CHECKPOINT_GEN, gen, opt_gen, config.LEARNING_RATE)
        load_checkpoint(config.CHECKPOINT_DISC, disc, opt_disc, config.LEARNING_RATE)

    print(f"=> Iniciando treinamento no dispositivo: {config.DEVICE.upper()} | Estágio: {stage.upper()}")
    for epoch in range(config.NUM_EPOCHS):
        print(f"\n--- Época [{epoch + 1}/{config.NUM_EPOCHS}] ---")
        tb_step = train_fn(
            loader=loader,
            disc=disc,
            gen=gen,
            opt_gen=opt_gen,
            opt_disc=opt_disc,
            l1=l1,
            bce=bce,
            vgg_loss=vgg_loss,
            g_scaler=g_scaler,
            d_scaler=d_scaler,
            tb_step=tb_step,
            stage=stage,
        )

        if config.SAVE_MODEL:
            save_checkpoint(gen, opt_gen, filename=config.CHECKPOINT_GEN)
            if stage == "esrgan":
                save_checkpoint(disc, opt_disc, filename=config.CHECKPOINT_DISC)
            plot_examples("test_images", gen, output_folder="saved")


if __name__ == "__main__":
    # Deixe try_model = False para TREINAR o modelo do zero!
    # Mude para try_model = True quando quiser apenas carregar o gen.pth e testar em 'test_images/'
    try_model = False

    # Puxa o estágio diretamente do config.py ("esrnet" ou "esrgan")
    TRAINING_STAGE = config.TRAINING_STAGE

    if try_model:
        ensure_sample_images_exist()
        gen = Generator(in_channels=3, scale=config.SCALE).to(config.DEVICE)
        opt_gen = optim.Adam(gen.parameters(), lr=config.LEARNING_RATE, betas=(0.9, 0.99))
        load_checkpoint(config.CHECKPOINT_GEN, gen, opt_gen, config.LEARNING_RATE)
        plot_examples("test_images", gen, output_folder="saved")
        print("=> Imagens de teste processadas e salvas na pasta 'saved/'!")
    else:
        main(stage=TRAINING_STAGE)