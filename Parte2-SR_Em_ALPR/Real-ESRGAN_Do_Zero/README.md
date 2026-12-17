# Real-ESRGAN do Zero — Super-Resolução Cega de Placas Veiculares

Implementação em PyTorch da arquitetura **Real-ESRGAN** adaptada para super-resolução cega (*Blind Super-Resolution*) de recortes de placas veiculares de baixa qualidade, no contexto de reconhecimento automático de placas (ALPR).

Projeto desenvolvido no âmbito de Iniciação Científica (PIBIC) na Universidade Federal de Sergipe (UFS).

- **Aluno:** Irwing Felipe Pereira Vieira
- **Orientador:** Prof. Dr. Leonardo Nogueira Matos

---

## Proposta

Métodos clássicos de super-resolução treinados apenas com redução bicúbica tendem a falhar em imagens reais de câmeras de vigilância e trânsito, que combinam desfoque óptico e de movimento, ruído de sensor, redimensionamentos sucessivos e artefatos de compressão JPEG.

Este projeto implementa do zero o pipeline do **Real-ESRGAN** para reconstruir recortes de placas de `64x64` para `128x128` (escala `x2`), combinando:

- **Degradação sintética de 2ª ordem** gerada em tempo de execução (*on-the-fly*), aplicando dois ciclos de desfoque Gaussiano isotrópico/anisotrópico, filtro Sinc 2D (função de Bessel $J_1$), redimensionamento aleatório, ruído Gaussiano/Poisson e compressão JPEG em memória.
- **Gerador RRDBNet** (23 blocos *Residual-in-Residual Dense Blocks*, sem *Batch Normalization*, com *residual scaling* $\beta = 0.2$ e `PixelUnshuffle` na entrada para operar em escala `x2`).
- **Discriminador U-Net com Spectral Normalization** (`UNetDiscriminatorSN`), fornecendo classificação real/falso pixel a pixel com maior estabilidade de treinamento.
- **Treinamento em dois estágios:** pré-treino estrutural orientado a fidelidade pixel a pixel (`Real-ESRNet`, perda $\mathcal{L}_1$) seguido de refinamento adversarial (`Real-ESRGAN`, combinando $\mathcal{L}_1$, perda perceptual via VGG19 pré-ativação e perda GAN).

---

## Adaptações para o Domínio de Placas

Em relação à configuração padrão do Real-ESRGAN para fotografias naturais, foram feitas adaptações específicas para preservar a legibilidade de caracteres alfanuméricos:

1. **Padronização por letterboxing (`128x128`):** placas são retangulares; em vez de cortes quadrados ou distorção de proporção, o pré-processamento aplica `LongestMaxSize` seguido de `PadIfNeeded` com borda constante preta (`0`).
2. **Remoção de espelhamento e rotação:** transformações como `HorizontalFlip` e `RandomRotate90` foram removidas para não inverter nem deformar a geometria dos caracteres.
3. **Escala `x2` (`64x64 -> 128x128`):** em `x4` (`32x32`), caracteres pequenos perdiam traços essenciais antes mesmo de entrar na rede. A escala `x2` preserva a estrutura mínima necessária aproveitando o `PixelUnshuffle` no Gerador.
4. **Calibração da função de perda:** os pesos da perda total do Gerador foram ajustados para `LAMBDA_L1 = 1.0`, `LAMBDA_VGG = 0.1` e `LAMBDA_ADV = 0.005` (com `LEARNING_RATE = 5e-5` no Estágio 2), priorizando a fidelidade estrutural dos caracteres e reduzindo alucinações típicas de GANs em texto.

---

## Estrutura do Projeto

| Arquivo | Descrição |
| :--- | :--- |
| `config.py` | Hiperparâmetros globais, estágio de treino (`esrnet` / `esrgan`), pesos da função de perda e pipelines de pré-processamento (`Albumentations`). |
| `degradations.py` | Modelo de degradação de 2ª ordem em NumPy, OpenCV e SciPy (blur Gaussiano, filtro Sinc 2D, resize aleatório, ruído Gaussiano/Poisson e compressão JPEG). |
| `dataset.py` | Classe `MyImageFolder(Dataset)` que carrega as placas de `data/` e gera os pares `(LR, HR)` em tempo de execução, além de utilitário de validação visual. |
| `model.py` | Arquiteturas `Generator` (RRDBNet com `PixelUnshuffle`), `Discriminator` (`UNetDiscriminatorSN`) e inicialização Kaiming escalada (`initialize_weights`). |
| `loss.py` | Classe `VGGLoss` usando a VGG19 pré-treinada congelada até `features[:35]` (pré-ativação) com distância $\mathcal{L}_1$. |
| `utils.py` | Salvamento/carregamento de checkpoints (`.pth`) e geração de comparativos lado a lado (`[LR | SR]`) em `saved/`. |
| `train.py` | Loop principal de treinamento em dois estágios com `DataLoader`, otimizador `Adam(betas=(0.9, 0.99))`, precisão mista (`autocast` / `GradScaler`) e modo de inferência. |
| `relatorio_esrgan.ipynb` | Notebook de documentação, acompanhamento experimental e inferência visual. |

---

## Privacidade e Dados

Por questões de privacidade, **nenhuma imagem real de placa veicular** está incluída neste repositório. As pastas `data/`, `test_images/`, `saved/`, `backup/`, bem como arquivos de imagem e checkpoints de pesos treinados (`*.pth`), estão explicitamente bloqueados no `.gitignore`.

Para reproduzir os experimentos localmente, adicione seus próprios recortes de placas em alta resolução na pasta `data/` (e opcionalmente amostras de teste em `test_images/`).

---

## Como Executar

### 1. Ambiente e dependências

```bash
python -m venv .venv
# Windows (PowerShell)
.\.venv\Scripts\Activate.ps1
```

Instale o PyTorch compatível com sua GPU/CUDA (ou CPU) e as demais dependências:

```bash
pip install torch torchvision torchaudio
pip install opencv-python numpy scipy albumentations matplotlib pillow tqdm
```

### 2. Treinamento

1. Coloque as imagens de treinamento em `data/`.
2. **Estágio 1 (`Real-ESRNet`):** em `config.py`, defina `TRAINING_STAGE = "esrnet"` e `LOAD_MODEL = False`, depois execute:
   ```bash
   python train.py
   ```
3. **Estágio 2 (`Real-ESRGAN`):** com o checkpoint `gen.pth` gerado no Estágio 1, defina `TRAINING_STAGE = "esrgan"` e `LOAD_MODEL = True` em `config.py` e execute novamente:
   ```bash
   python train.py
   ```

### 3. Inferência (teste em imagens novas)

Coloque imagens de baixa resolução em `test_images/`, altere `try_model = True` no final de `train.py` e execute `python train.py`. Os comparativos `[Entrada LR | Saída SR]` serão salvos em `saved/`.

Para testar apenas o pipeline de degradação de 2ª ordem:

```bash
python dataset.py
```

---

## Referências

- Ledig, C. et al. *Photo-Realistic Single Image Super-Resolution Using a Generative Adversarial Network* (SRGAN). CVPR, 2017.
- Wang, X. et al. *ESRGAN: Enhanced Super-Resolution Generative Adversarial Networks*. ECCV Workshops, 2018.
- Wang, X. et al. *Real-ESRGAN: Training Real-World Blind Super-Resolution with Pure Synthetic Data*. ICCV Workshops, 2021.
