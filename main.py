import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

# 1. LES DONNÉES : On définit notre petit historique de ventes
# L'idée c'est d'avoir une liste de surfaces et les prix correspondants
data = {
    'taille_m2': [30, 45, 50, 60, 75, 80, 100, 120, 150, 200],
    'prix': [150, 180, 210, 250, 280, 320, 400, 450, 580, 750]
}
df = pd.DataFrame(data)

# 2. VISUALISATION : on regarde nos données si ils sont cohérents
# Si plus la surface augmente, plus le prix augmente
plt.scatter(df.taille_m2, df.prix, color='blue', label='Prix observés')
plt.xlabel('Surface (m²)')
plt.ylabel('Prix (k€)')
plt.title('Lien entre Surface et Prix')

# 3. L'ENTRAÎNEMENT : C'est ici que l'IA "réfléchit
# X = les indices (la surface), y = ce qu'on veut deviner (le prix)
X = df[['taille_m2']] 
y = df['prix']        

# On initialise l'algorithme et on lui dit "Apprends de ces données" (fit)
model = LinearRegression()
model.fit(X, y) 

# 4. LA PRÉDICTION : On teste notre IA sur un cas qu'elle n'a jamais vu
# "Si j'ai 110m2, tu paries sur quel prix ?"
surface_test = [[110]]
prediction = model.predict(surface_test)

# 5. RÉSULTAT ET DESSIN
# On trace la ligne rouge qui représente la "logique" trouvée par l'IA
plt.plot(df.taille_m2, model.predict(X), color='red', label='Logique de l\'IA')
plt.legend()

print(f"--- VERDICT ---")
print(f"Pour 110 m², l'estimation est de : {prediction[0]:.2f} k€")

plt.show()
