import numpy as np

#Declarando o 'dataset':
x = np.array([[0,0],[0,1],[1,0],[1,1]])     #Representa o vetor com cada conjunto de entradas possíveis.
y_hot = np.array([[1,0],[1,0],[1,0],[0,1]]) #Representa as saídas esperadas pra cada neurônio ao receber as entradas.
opAND = [0,0,0,1]               #Gabarito da saída pro AND.

#Declarando as variáveis para o treinamento:
d = x.shape[1]
#Define o número de neurônios de saída que a rede possuirá.
n_neuronios = 2
#Cria uma matriz de pesos (No nosso caso, 2 vetores de 2 entradas).
peso = 2 * np.random.random((d, n_neuronios)) - 1 #[2x2]
#Cria um vetor de Vieses (2 elementos)
vies = 2 * np.random.random(n_neuronios) - 1      #[1x2]
taxa_aprendizado = 1e-2
n_epocas = 1001

#A função sigmóide: ela será usada como função de ativação.
def sigmoide(z):
    return 1 / (1 + np.exp(-z))

print("========== A REDE HÍBRIDA ESTÁ APRENDENDO: ==========")
#Implementação do treinamento da rede híbrida:
for i in range(n_epocas):
    custo = 0
    for x_n, y_n_hot in zip(x, y_hot):
        #y_linear se refere ao produto escalar de cada vetor de entrada com seu respectivo peso acrescido de um viés.
        y_linear = np.dot(x_n, peso) + vies
        #Função de ativação sigmóide entra em ação:
        y_previsto = sigmoide(y_linear)
        erro = y_n_hot - y_previsto
        
        #Transforma x_n em um vetor-coluna (2x1) para o reajuste dos pesos:
        x_n_col = x_n.reshape(-1,1)
        #Mesma ideia para o erro. Ele o transforma em um vetor-linha (1x2)
        erro_lin = erro.reshape(1,-1)
        
        #A ideia aqui é que eles tanham o formato correto para fazer a multiplicação de matrizes.
        
        #Atualização do peso:
        peso = peso + taxa_aprendizado * np.dot(x_n_col, erro_lin)
        
        #Atualização do viés:
        vies = vies + taxa_aprendizado * erro
        
        #Atualizando o custo:
        custo += np.sum(-y_n_hot*np.log(y_previsto) - (1 - y_n_hot) * np.log(1-y_previsto))
    
    if i % 100 == 0:
        custo_medio = custo/len(x)
        #Calcula o custo a partir da entropia cruzada:
        print("Época {0}. Custo {1}.".format(i, custo_medio))
        
print("\n\n========== O QUE A REDE HIBRIDA APRENDEU: ==========")
print("Peso final:\n", peso)
print("Vies final:", vies)

#Calculando os valores brutos das saidas para as respectivas entradas:
scores_finais = np.dot(x, peso) + vies
#"Normaliza" os valores com a função de ativação.
previsoes_finais = sigmoide(scores_finais)

print("Previsões (probabilidades): \n", previsoes_finais)

# Para ver a classe final (0 ou 1), pegue o índice do neurônio com maior probabilidade
#Isso é feito para determinar a saída prevista para o AND/
classes_finais = np.argmax(previsoes_finais, 1)
print("\nSaida calculada para o AND:", classes_finais)
print("Saida prevista para o AND:", opAND)