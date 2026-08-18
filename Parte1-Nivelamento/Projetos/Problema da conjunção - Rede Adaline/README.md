# Resolução do Problema da Conjunção com a Rede Neural Adaline

**Relatório de Iniciação Científica**

## Sobre o Projeto

Este repositório contém o relatório e a implementação da rede neural **Adaline** para a resolução do problema da **conjunção lógica (porta AND)**. O projeto foi desenvolvido como parte de uma Iniciação Científica e explora os fundamentos teóricos do Adaline através de um relatório detalhado em formato Jupyter Notebook (`adaline_conjuncao.ipynb`).

O objetivo é demonstrar o processo de aprendizado do Adaline, que, embora semelhante ao Perceptron, se diferencia na forma como o erro é utilizado para ajustar os pesos da rede, permitindo um aprendizado mais gradual e refinado.

## Pré-requisitos

Para executar este projeto, a única ferramenta necessária é a **distribuição Anaconda**, que já inclui o Python, o Jupyter Notebook e todas as bibliotecas que utilizaremos.

* **Anaconda:** Se você ainda não o tem, faça o download em [anaconda.com/products/distribution](https://www.anaconda.com/products/distribution).

> **Inspiração:** A estrutura de ambiente foi inspirada no material do curso de Deep Learning do professor Arnaldo Gualberto na Udemy, que pode ser encontrado [neste repositório](https://github.com/arnaldog12/Manual-Pratico-Deep-Learning).

## Como Executar o Relatório

Siga estes 5 passos simples para abrir o projeto em sua máquina:

**1. Baixe o Projeto**

* Clique no botão verde **`< > Code`** no topo desta página.
* Selecione **`Download ZIP`**.
* Salve o arquivo em um local de sua preferência (como a pasta "Downloads") e **descompacte-o**.

**2. Abra o Anaconda Prompt**

* No menu Iniciar do seu computador (ou na busca de aplicativos), procure e abra o **"Anaconda Prompt"**. Uma janela de terminal preta será aberta.

**3. Navegue até a Pasta do Projeto**

* Use o comando `cd` (change directory) para entrar na pasta que você acabou de descompactar.

    *Exemplo se você salvou na pasta Downloads:*
    ```bash
    cd Downloads/iniciacao-cientifica-adaline-main
    ```
    > **Dica:** Você pode digitar `cd ` (com um espaço no final) e arrastar a pasta do projeto para dentro da janela do terminal. O caminho completo aparecerá automaticamente!

**4. Instale as Bibliotecas (Garantia)**

* O Anaconda já deve ter tudo o que precisamos, mas para garantir, execute o comando abaixo para instalar as versões corretas das bibliotecas:
    ```bash
    pip install numpy matplotlib jupyter
    ```

**5. Inicie o Jupyter Notebook**

* Com o terminal já na pasta correta, digite o seguinte comando e pressione Enter:
    ```bash
    jupyter notebook
    ```

Uma nova aba será aberta automaticamente em seu navegador de internet. Nela, você verá os arquivos do projeto. **Clique no arquivo `adaline_conjuncao.ipynb`** e o relatório será aberto, pronto para ser lido e executado!

## Autor

* **Irwing Felipe**