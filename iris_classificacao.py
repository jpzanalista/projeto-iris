# =========================================================
# Classificação com o Dataset Iris
# Atividade acadêmica - Análise preditiva e classificação
# =========================================================

# 1. Importação e Leitura dos Dados
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import os
import glob

# Criar pasta para salvar imagens - se não existir
os.makedirs("imagens", exist_ok=True)

# Limpar imagens antigas
for arquivo in glob.glob("imagens/*.png"):
    os.remove(arquivo)

# URL do dataset
url = 'https://raw.githubusercontent.com/mwaskom/seaborn-data/master/iris.csv'
df = pd.read_csv(url)

print("Primeiras linhas do dataset:")
print(df.head())

# 2. Análise Exploratória (EDA)

# Estatísticas descritivas
print("\nEstatísticas descritivas:")
print(df.describe())

# Informações do DataFrame
print("\nInformações do DataFrame:")
print(df.info())

# Gráfico de pares (pairplot)
sns.pairplot(df, hue="species")
plt.savefig("imagens/pairplot.png")
plt.close()

# Heatmap de correlação
plt.figure(figsize=(8, 6))
sns.heatmap(df.drop(columns="species").corr(), annot=True, cmap="coolwarm")
plt.title("Correlação entre variáveis numéricas")
plt.savefig("imagens/heatmap_correlacao.png")
plt.close()

# 3. Limpeza de Dados
print("\nValores ausentes por coluna:")
print(df.isnull().sum())

print("\nDuplicados:", df.duplicated().sum())
df.drop_duplicates(inplace=True)

# 4. Pré-processamento
from sklearn.preprocessing import LabelEncoder, StandardScaler

# Transformar species para números
le = LabelEncoder()
df['species'] = le.fit_transform(df['species'])

# Separar features e target
X = df.drop(columns="species")
y = df['species']

# Padronização
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 5. Separação de Dados
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.3, random_state=42
)

# 6. Criação dos Modelos
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import GaussianNB

model1 = RandomForestClassifier(random_state=42)
model2 = GaussianNB()

model1.fit(X_train, y_train)
model2.fit(X_train, y_train)

# 7. Avaliação dos Modelos
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay

# Random Forest
print("\nRandom Forest")
y_pred1 = model1.predict(X_test)
print("Classification Report:\n", classification_report(y_test, y_pred1))

cm1 = confusion_matrix(y_test, y_pred1)
disp1 = ConfusionMatrixDisplay(cm1, display_labels=le.classes_)
disp1.plot(cmap="Blues")
plt.title("Matriz de Confusão - Random Forest")
plt.savefig("imagens/confusao_random_forest.png")
plt.close()

# Naive Bayes
print("\nNaive Bayes")
y_pred2 = model2.predict(X_test)
print("Classification Report:\n", classification_report(y_test, y_pred2))

cm2 = confusion_matrix(y_test, y_pred2)
disp2 = ConfusionMatrixDisplay(cm2, display_labels=le.classes_)
disp2.plot(cmap="Oranges")
plt.title("Matriz de Confusão - Naive Bayes")
plt.savefig("imagens/confusao_naive_bayes.png")
plt.close()

# 8. Conclusão
print("\nConclusão: Ambos os modelos tiveram bom desempenho na classificação das flores Iris.")
print("O Random Forest apresentou ligeiramente melhor desempenho em termos de precisão e recall.")

# Gráfico de pares
sns.pairplot(df, hue="species")