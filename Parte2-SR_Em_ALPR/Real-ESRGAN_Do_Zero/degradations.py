import cv2
import numpy as np
import random
from scipy.special import j1

def sinc_kernel2d(kernel_size=21, omega_c=21):
    """
    Equação 6 do artigo Real-ESRGAN: Filtro 2d Sinc para simular artefatos de ringing e overshoot.
    Usa a função de Bessel de primeira ordem (j1).
    """
    if omega_c is None:
        omega_c = np.random.uniform(np.pi / 3, np.pi)

    coords = np.arange(kernel_size) - (kernel_size-1) / 2.0
    xx, yy = np.meshgrid(coords, coords)
    r = np.sqrt(xx**2 + yy**2)

    #Evita divisão por zero no centro (0,0)
    with np.errstate(divide="ignore", invalid="ignore"):
        kernel = omega_c * j1(omega_c * r) / (2 * np.pi * r)

    # NO centro (r==0), o limite matemático é omega_c^2 / (4 * pi)
    kernel[kernel_size // 2, kernel_size // 2] = (omega_c**2) / (4 * np.pi)
    kernel = kernel / np.sum(kernel)
    return kernel.astype(np.float32)

def gaussian_kernel2d(kernel_size=21, sigma_x=1.0, sigma_y=1.0, theta=0.0):
    """
    Equações 2, 3 e 4 do artigo: Kernel Gaussiano Isométrico (sigma_x == sigma_y)
    ou Anisotrópico (sigma_x != sigma_y com rotação theta).
    """
    coords = np.arange(kernel_size) - (kernel_size-1) / 2.0
    xx, yy = np.meshgrid(coords, coords)

    #Matriz de rotação e covariância:
    cos_t, sin_t = np.cos(theta), np.sin(theta)
    R = np.array([[cos_t, -sin_t], [sin_t, cos_t]])
    D = np.array([[sigma_x**2, 0], [0, sigma_y**2]])
    cov = R @ D @ R.T
    inv_cov = np.linalg.inv(cov + 1e-6 * np.eye(2))

    #Calcula exp(-0.5 * C^T * Sigma^-1 * C)
    pos = np.stack([xx, yy], axis=-1)
    exponent = -0.5 * np.einsum("...i,ij,...j->...", pos, inv_cov, pos)
    kernel = np.exp(exponent)
    kernel = kernel / np.sum(kernel)
    return kernel.astype(np.float32)

def random_blur(img, sigma_range=(0.2, 3.0), sinc_prob=0.1):
    """Escolhe aleatoriamente entre Sinc filter, Gaussiano Isométrico ou Anisotrópico."""
    kernel_size = random.choice([7,9,11,13,15,17,19,21])
    if random.random() < sinc_prob:
        kernel = sinc_kernel2d(kernel_size)
    else:
        sigma_x = random.uniform(*sigma_range)
        #50% de chance de ser anisotrópico(esticado e rotacionado)
        if random.random() < 0.5:
            sigma_y = random.uniform(*sigma_range)
            theta = random.uniform(0, np.pi)
        else:
            sigma_y = sigma_x
            theta = 0.0

        kernel = gaussian_kernel2d(kernel_size, sigma_x, sigma_y, theta)

    return cv2.filter2D(img, -1, kernel)

def random_resize(img, target_h, target_w):
    """Escolhe entre interpolação Bicúbica, Bilinear ou Área conforme seção 3.1."""
    interp = random.choice([cv2.INTER_CUBIC, cv2.INTER_LINEAR, cv2.INTER_AREA])
    return cv2.resize(img, (target_w, target_h), interpolation=interp)

def random_noise(img, sigma_range=(1, 30), poisson_scale_range=(0.05, 3.0), gray_prob=0.4):
    """Adiciona ruído Gaussiano (50%) ou ruído de Poisson (50%), colorido ou cinza."""
    h, w, c = img.shape
    is_gray = random.random() < gray_prob

    if random.random() < 0.5:
        #Ruído Gaussiano Aditivo:
        sigma = random.uniform(*sigma_range) / 255.0
        if is_gray:
            noise = np.random.normal(0, sigma, (h,w,1)).repeat(3, axis=2)
        else:
            noise = np.random.normal(0,sigma, (h,w,c))
        img = img + noise
    else:
        #Ruído de Poisson (proporcional à intensidade da imagem):
        scale = random.uniform(*poisson_scale_range)
        vals = 2 ** np.ceil(np.log2(len(np.unique(img)) + 1))
        if is_gray:
            gray = cv2.cvtColor((img * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY) / 255.0
            noisy_gray = np.random.poisson(np.clip(gray * vals, 0, None)) / float(vals)
            noise = np.expand_dims((noisy_gray - gray) * scale, axis=2).repeat(3, axis=2)
        else:
            noisy = np.random.poisson(np.clip(img * vals, 0, None)) / float(vals)
            noise = (noisy - img) * scale
        img = img + noise

    return np.clip(img, 0.0, 1.0).astype(np.float32)

def random_jpeg_compression(img, quality_range=(30, 95)):
    """Simula compressão JPEG real usando codificação em memória do OpenCV."""
    quality = random.randint(*quality_range)
    img_uint8 = np.clip(img * 255.0, 0, 255).astype(np.uint8)
    # OpenCV espera BGR na codificação JPEG
    img_bgr = cv2.cvtColor(img_uint8, cv2.COLOR_RGB2BGR)
    encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), quality]
    _, encimg = cv2.imencode(".jpg", img_bgr, encode_param)
    decimg_bgr = cv2.imdecode(encimg, cv2.IMREAD_COLOR)
    decimg_rgb = cv2.cvtColor(decimg_bgr, cv2.COLOR_BGR2RGB)
    return (decimg_rgb / 255.0).astype(np.float32)

def apply_second_order_degradation(hr_img_uint8, low_res_size):
    """
    Pipeline completo da Figura 2 do artigo Real-ESRGAN:
    Recebe uma imagem HR (uint8 [0, 255]) e retorna o par (lr_img_float32, hr_img_float32) no intervalo [0, 1].
    """
    hr_img = (hr_img_uint8 / 255.0).astype(np.float32)
    h, w, _ = hr_img.shape
    out = hr_img.copy()

    # ================= 1ª ORDEM DE DEGRADAÇÃO =================
    # 1. Blur
    out = random_blur(out, sigma_range=(0.2, 3.0), sinc_prob=0.1)
    # 2. Resize aleatório (entre 0.15x e 1.5x do tamanho original)
    scale_1 = random.uniform(0.15, 1.5)
    out = random_resize(out, max(16, int(h * scale_1)), max(16, int(w * scale_1)))
    # 3. Noise
    out = random_noise(out, sigma_range=(1, 30), poisson_scale_range=(0.05, 3.0))
    # 4. JPEG
    out = random_jpeg_compression(out, quality_range=(30, 95))

    # ================= 2ª ORDEM DE DEGRADAÇÃO =================
    # 1. Blur (pula com 20% de probabilidade conforme Seção 4.1)
    if random.random() > 0.2:
        out = random_blur(out, sigma_range=(0.2, 1.5), sinc_prob=0.1)
    # 2. Resize para perto da resolução final
    scale_2 = random.uniform(0.3, 1.2)
    out = random_resize(out, max(16, int(low_res_size * scale_2)), max(16, int(low_res_size * scale_2)))
    # 3. Noise
    out = random_noise(out, sigma_range=(1, 25), poisson_scale_range=(0.05, 2.5))

    # 4. JPEG final + Filtro Sinc 2D (ordem trocada aleatoriamente como na Figura 2 / Seção 3.3)
    sinc_kernel = sinc_kernel2d(kernel_size=random.choice([7, 9, 11, 13, 15]), omega_c=np.random.uniform(np.pi / 3, np.pi))
    if random.random() < 0.5:
        out = random_resize(out, low_res_size, low_res_size)
        out = cv2.filter2D(out, -1, sinc_kernel)
        out = random_jpeg_compression(out, quality_range=(30, 95))
    else:
        out = random_jpeg_compression(out, quality_range=(30, 95))
        out = random_resize(out, low_res_size, low_res_size)
        out = cv2.filter2D(out, -1, sinc_kernel)

    out = np.clip(out, 0.0, 1.0).astype(np.float32)
    return out, hr_img