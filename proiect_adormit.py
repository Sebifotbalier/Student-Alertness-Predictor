import pandas as pd
import numpy as np  
import random 
from sklearn.model_selection import train_test_split 
from sklearn.preprocessing import LabelEncoder  
from sklearn.linear_model import LogisticRegression 
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, ConfusionMatrixDisplay  
import seaborn as sns 
import matplotlib.pyplot as plt 
import os 

# pentru a avea aceleași rezultate la fiecare rulare
random.seed(42)
np.random.seed(42)

# opțiuni pentru valorile categorice
optiuni_nivel_voce = ["monoton", "normal", "tare"]  # tonalitatea profesorului
optiuni_zi = ["luni", "marti", "miercuri", "joi", "vineri"]  # ziua cursului
optiuni_da_nu = ["Da", "Nu"]  # opțiuni binare

# funcție care generează un rând de date pentru un student
# folosește reguli simple pentru a decide dacă a adormit sau nu

def genereaza_rand():
    durata = random.choice([50, 60, 90, 120])  # durata cursului
    ora_inceput = random.choice([8, 10, 12, 14, 16, 18])  # ora de începere
    numar_slideuri = random.randint(10, 100)  # câte slide-uri sunt
    nivel_voce = random.choice(optiuni_nivel_voce)  # tonalitatea profesorului
    zi = random.choice(optiuni_zi)  # ziua cursului
    baut_cafea = random.choice(optiuni_da_nu)  # dacă a băut cafea
    curs_online = random.choice(optiuni_da_nu)  # dacă e curs online
    nivel_stres = random.randint(1, 10)  # stresul studentului

    # regulă simplă de scoring: dacă se acumulează 3+ factori de risc => adoarme
    scor = 0
    if nivel_voce == "monoton": scor += 1
    if ora_inceput == 8: scor += 1
    if baut_cafea == "Nu": scor += 1
    if curs_online == "Da": scor += 1
    if nivel_stres <= 3: scor += 1
    if durata >= 90: scor += 1

    a_adormit = "Da" if scor >= 3 else "Nu"  # eticheta finală
    return [durata, ora_inceput, numar_slideuri, nivel_voce, zi, baut_cafea, curs_online, nivel_stres, a_adormit]

# generăm setul de date cu 700 de rânduri
date = [genereaza_rand() for _ in range(700)]  # apelăm funcția de mai sus
coloane = ["durata", "ora_inceput", "numar_slideuri", "nivel_voce", "zi", "baut_cafea", "curs_online", "nivel_stres", "a_adormit"]  # headerele

# creăm DataFrame-ul cu datele generate
tabel = pd.DataFrame(date, columns=coloane)

# împărțim datele în set de antrenare și set de test
antrenare_df, testare_df = train_test_split(tabel, test_size=200, random_state=42)

# creăm folderul în care vom salva graficele (dacă nu există deja)
os.makedirs("ParteaI/plots", exist_ok=True)

# salvăm în fișiere CSV
antrenare_df.to_csv("ParteaI/train.csv", index=False)
testare_df.to_csv("ParteaI/test.csv", index=False)

print(" Seturile train/test au fost salvate!")  # confirmăm salvarea

# ANALIZĂ EXPLORATORIE
valori_lipsa = antrenare_df.isnull().sum()
procent_lipsa = (valori_lipsa / len(antrenare_df)) * 100
print("Analiza valorilor lipsă în setul de antrenare:")
print(pd.concat([valori_lipsa, procent_lipsa], axis=1, keys=["Lipsuri", "%"]))

sns.set(style="whitegrid")  # setăm stilul de fundal al graficelor
coloane_numerice = ["durata", "ora_inceput", "numar_slideuri", "nivel_stres"]  # variabilele numerice
coloane_categorice = ["nivel_voce", "zi", "baut_cafea", "curs_online", "a_adormit"]  # variabilele categorice

print("\n Statistici numerice:")
print(antrenare_df.describe())  # media, min, max, std pentru coloane numerice

print("\n Statistici categorice:")
print(antrenare_df.describe(include=['object']))  # count/frecvență categorii

# histograme pentru variabilele numerice
for col in coloane_numerice:
    sns.histplot(antrenare_df[col], kde=True)  # histogramă + curbă densitate
    plt.title(f"Distribuție: {col}")
    plt.savefig(f"ParteaI/plots/hist_{col}.png")
    plt.close()

# countplot pentru categorice
for col in coloane_categorice:
    sns.countplot(data=antrenare_df, x=col)
    plt.title(f"Distribuție: {col}")
    plt.xticks(rotation=45)
    plt.savefig(f"ParteaI/plots/count_{col}.png")
    plt.close()

# boxplot pentru outlieri
for col in coloane_numerice:
    sns.boxplot(x=antrenare_df[col])
    plt.title(f"Boxplot: {col}")
    plt.savefig(f"ParteaI/plots/box_{col}.png")
    plt.close()

# heatmap pentru corelații
corelatii = antrenare_df[coloane_numerice].corr()
sns.heatmap(corelatii, annot=True, cmap="coolwarm", fmt=".2f")
plt.title("Matrice de corelații")
plt.savefig("ParteaI/plots/heatmap_correlatii.png")
plt.close()

# violin plot: comparații în funcție de a_adormit
for col in coloane_numerice:
    sns.violinplot(data=antrenare_df, x="a_adormit", y=col)
    plt.title(f"{col} în funcție de a_adormit")
    plt.savefig(f"ParteaI/plots/violin_{col}.png")
    plt.close()

print(" Graficele au fost salvate în ParteaI/plots/")

# MODEL LOGISTIC REGRESSION
# codificăm variabilele categorice cu cifre
for col in ["nivel_voce", "zi", "baut_cafea", "curs_online"]:
    enc = LabelEncoder()
    antrenare_df[col] = enc.fit_transform(antrenare_df[col])
    testare_df[col] = enc.transform(testare_df[col])

# codificăm eticheta target "a_adormit"
eticheta_enc = LabelEncoder()
antrenare_df["a_adormit"] = eticheta_enc.fit_transform(antrenare_df["a_adormit"])
testare_df["a_adormit"] = eticheta_enc.transform(testare_df["a_adormit"])

# pregătim datele de intrare pentru model
caracteristici = ["durata", "ora_inceput", "numar_slideuri", "nivel_voce", "zi", "baut_cafea", "curs_online", "nivel_stres"]
X_train = antrenare_df[caracteristici]
y_train = antrenare_df["a_adormit"]
X_test = testare_df[caracteristici]
y_test = testare_df["a_adormit"]

# antrenăm modelul
model = LogisticRegression(max_iter=1000)  # max_iter=1000 pentru a preveni probleme de convergență la antrenare
model.fit(X_train, y_train)  # învățare

# prezicem pe test
y_pred = model.predict(X_test)

# afișăm metricile de performanță
print("\n Performanța modelului:")
print(f"Acuratețe : {accuracy_score(y_test, y_pred):.2f}")
print(f"Precizie  : {precision_score(y_test, y_pred):.2f}")
print(f"Recall    : {recall_score(y_test, y_pred):.2f}")
print(f"F1 Score  : {f1_score(y_test, y_pred):.2f}")

# generăm matricea de confuzie
matrice = confusion_matrix(y_test, y_pred)
afisare = ConfusionMatrixDisplay(confusion_matrix=matrice, display_labels=eticheta_enc.classes_)
afisare.plot(cmap="Blues")
plt.title("Matrice de confuzie")
plt.savefig("ParteaI/plots/matrice_confuzie.png")
plt.close()
