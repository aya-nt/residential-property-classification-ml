import pandas as pd
from sklearn.preprocessing import OrdinalEncoder
from sklearn.tree import DecisionTreeClassifier, plot_tree
import matplotlib.pyplot as plt

# 1. Définition des données de l'image (14 lignes, 4 attributs et 1 cible)
data = {
    'age': ['<=30', '<=30', '31...40', '>40', '>40', '>40', '31...40', '<=30', '<=30', '>40', '<=30', '31...40', '31...40', '>40'],
    'income': ['high', 'high', 'high', 'medium', 'low', 'low', 'low', 'medium', 'low', 'medium', 'medium', 'medium', 'high', 'medium'],
    'student': ['no', 'no', 'no', 'no', 'yes', 'yes', 'yes', 'no', 'yes', 'yes', 'yes', 'no', 'yes', 'no'],
    'credit_rating': ['fair', 'excellent', 'fair', 'fair', 'fair', 'excellent', 'excellent', 'fair', 'fair', 'fair', 'excellent', 'excellent', 'fair', 'excellent'],
    'buys_computer': ['no', 'no', 'yes', 'yes', 'yes', 'no', 'yes', 'no', 'yes', 'yes', 'yes', 'yes', 'yes', 'no']
}

df = pd.DataFrame(data)

# 2. Séparation des caractéristiques (X) et de la classe cible (y)
X = df[['age', 'income', 'student', 'credit_rating']]
y = df['buys_computer']

# 3. Encodage des variables textuelles (catégorielles) en variables numériques
encoder = OrdinalEncoder()
X_encoded = encoder.fit_transform(X)

# 4. Création et entraînement de l'arbre de décision
# Note : CART (utilisé par defaut dans scikit-learn) utilise l'indice de Gini, 
# mais la structure logique de l'arbre reste très proche.
clf = DecisionTreeClassifier(criterion='entropy', random_state=42)
clf.fit(X_encoded, y)

# 5. Affichage graphique de l'arbre
plt.figure(figsize=(10, 6))
plot_tree(clf, 
          feature_names=['age', 'income', 'student', 'credit_rating'], 
          class_names=['no', 'yes'], 
          filled=True)
plt.show()