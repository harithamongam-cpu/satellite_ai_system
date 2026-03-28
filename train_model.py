import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import joblib
import os

def train():
    df = pd.read_csv("data/sample_data.csv")
    
    X = df[['distance', 'relative_velocity', 'angle']]
    y = df['collision']
    
    # Split for metric evaluation
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    model = RandomForestClassifier(n_estimators=100, random_state=42, max_depth=10)
    model.fit(X_train, y_train)
    
    preds = model.predict(X_test)
    acc = accuracy_score(y_test, preds)
    print(f"Model trained with Test Accuracy: {acc:.2f}")
    
    os.makedirs('models', exist_ok=True)
    joblib.dump(model, "models/collision_model.pkl")
    print("Model saved to models/collision_model.pkl")

if __name__ == "__main__":
    train()
