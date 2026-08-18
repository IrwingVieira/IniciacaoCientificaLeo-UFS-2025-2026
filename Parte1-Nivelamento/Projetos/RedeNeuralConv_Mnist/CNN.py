#Importando as dependências:
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import time
import matplotlib.pyplot as plt
from torchvision import datasets, transforms

# Transforma-se a imagem em Tensor (números de 0 a 1) e normalizamos (ajuda a rede a convergir)
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,)) # Média e Desvio padrão do MNIST (valores padrão globais)
])

# TREINO e TESTE
train_dataset = datasets.MNIST('./data', train=True, download=True, transform=transform)
test_dataset = datasets.MNIST('./data', train=False, download =False, transform=transform)

# DataLoaders
# Batch Size = 64 (A rede vai ver 64 imagens por vez antes de atualizar os pesos)
train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=64, shuffle=True)
test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=1000, shuffle=False)

# Definindo a classe que herda de nn.Module
class CNN(nn.Module):
    def __init__(self):
        # Ela inicia a classe pai (nn.Module) para configurar tudo internamente.
        super(CNN, self).__init__()
        self.conv1 = nn.Conv2d(in_channels=1, out_channels=32, kernel_size=3)
        self.conv2 = nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3)
        
        #Camada de agrupamento: 
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        
        #Camadas lineares(classificação):
        #Droupout permite maior comportamento aleatório dos neurônios
        self.dropout1 = nn.Dropout(0.25)
        self.dropout2 = nn.Dropout(0.50)
        
        #Primeira camada totalmente conectada:
        self.fc1 = nn.Linear(in_features=64*12*12, out_features = 128)
        self.fc2 = nn.Linear(in_features=128, out_features=10)

    #Processo de encaminhamento da imagem pra frente:
    def forward(self, x):
        #Manda pra primeira camada de convolução:
        x = self.conv1(x)
        x = F.relu(x)
        
        #Manda pra segunda camada de convolução:
        x = self.conv2(x)
        x = F.relu(x)
        
        #Agrupa os dados necessários por meio do pooling:
        x = self.pool(x)
        
        #Permite aleatoriedade no aprendizado, evitando decorar:
        x = self.dropout1(x)
        #Achatamento do resultado pra um vetor 1d pras redes totalmente ligadas:
        x = torch.flatten(x, 1)
        #Primeira camada fc:
        x = self.fc1(x)
        #Função de ativação RelU (diminuir a linearidade):
        x = F.relu(x)
        #Mesma ideia do 1:
        x = self.dropout2(x)
        x = self.fc2(x)
        output = F.log_softmax(x, 1) #O chute da rede. Probabilidades.
        #Retorno do número adivinhado
        return output


# Instância da rede:
model = CNN()

# Atualização de pesos a partir de um otimizador:
# 'model.parameters()' diz pro otimizador: "Esses são os pesos que você pode mexer"
# 'lr=0.01' é a Taxa de Aprendizado (o tamanho do passo que damos em direção ao erro menor)
optimizer = optim.SGD(model.parameters(), lr=0.01, momentum=0.5)

# Definição da função de erro (Critério)
# NLLLoss funciona par a par com LogSoftmax
criterion = F.nll_loss


#Listas para armazenar o histórico dos dados (plotagem de gráfico):
train_acc_history = []
test_acc_history = []
train_loss_history = []
test_loss_history = []

#  Função de Treino (Refatorada) 
def train(model, train_loader, optimizer, epoch):
    model.train()
    total_loss = 0
    correct = 0
    
    start_time = time.time()
    
    for batch_idx, (data, target) in enumerate(train_loader):
        optimizer.zero_grad()
        output = model(data)
        loss = criterion(output, target)
        loss.backward()
        optimizer.step()
        
        # Acumulando dados
        total_loss += loss.item()
        pred = output.argmax(dim=1, keepdim=True)
        correct += pred.eq(target.view_as(pred)).sum().item()

    end_time = time.time()
    duration = end_time - start_time
    
    # Cálculos da média da época
    epoch_acc = 100. * correct / len(train_loader.dataset)
    epoch_loss = total_loss / len(train_loader) 
    
    # Salvando no histórico
    train_acc_history.append(epoch_acc)
    train_loss_history.append(epoch_loss)
    
    print(f'Época {epoch} | Tempo: {duration:.2f}s | Treino Loss: {epoch_loss:.4f} | Treino Acc: {epoch_acc:.2f}%')

# Função de Teste 
def test(model, test_loader):
    model.eval()
    test_loss = 0
    correct = 0
    
    with torch.no_grad():
        for data, target in test_loader:
            output = model(data)
            # reduction='sum' soma tudo para dividir pelo total do dataset depois
            test_loss += F.nll_loss(output, target, reduction='sum').item() 
            pred = output.argmax(dim=1, keepdim=True)
            correct += pred.eq(target.view_as(pred)).sum().item()

    # Cálculos finais
    test_loss /= len(test_loader.dataset)
    test_acc = 100. * correct / len(test_loader.dataset)
    
    # Salvando no histórico
    test_loss_history.append(test_loss)
    test_acc_history.append(test_acc)
    
    print(f'| Teste  Loss: {test_loss:.4f} | Teste  Acc: {test_acc:.2f}%\n')



#BLOCO DE EXECUÇÃO PRINCIPAL 
model = CNN()
optimizer = optim.SGD(model.parameters(), lr=0.01, momentum=0.5)

print("Iniciando treinamento....")
num_epochs = 5

for epoch in range(1, num_epochs + 1):
    train(model, train_loader, optimizer, epoch)
    test(model, test_loader)

print("Treinamento concluído.")

# GERANDO GRÁFICOS 
print("Gerando gráficos...")
plt.figure(figsize=(12, 5))

# Gráfico 1: Acurácia
plt.subplot(2, 1, 1)
plt.plot(train_acc_history, label='Treino Acc')
plt.plot(test_acc_history, label='Teste Acc')
plt.title('Acurácia por Época')
plt.xlabel('Época')
plt.ylabel('Acurácia (%)')
plt.legend()
plt.grid(True)

# Gráfico 2: Erro (Loss)
plt.subplot(2, 1, 2)
plt.plot(train_loss_history, label='Treino Loss')
plt.plot(test_loss_history, label='Teste Loss', color='orange')
plt.title('Erro (Loss) por Época')
plt.xlabel('Época')
plt.ylabel('Loss')
plt.legend()
plt.grid(True)

plt.show()