# AI-Based Personalized Diet Recommendation & Weight Prediction System

import math
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os

from tensorflow.keras.applications.mobilenet_v2 import MobileNetV2, preprocess_input, decode_predictions
from tensorflow.keras.preprocessing import image
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# ---------------- MODULE 1: BMI ----------------
def calculate_bmi():
    age = int(input("Enter age: "))
    height = float(input("Enter height (m): "))
    weight = float(input("Enter weight (kg): "))

    bmi = weight / (height ** 2)

    if bmi < 18.5:
        category = "Underweight"
    elif bmi < 24.9:
        category = "Normal"
    elif bmi < 29.9:
        category = "Overweight"
    else:
        category = "Obese"

    print("\n--- BMI Result ---")
    print("Age:", age)
    print("Height:", height)
    print("Weight:", weight)
    print("BMI:", round(bmi, 2))
    print("Category:", category)


# ---------------- MODULE 2: MEAL RECOMMENDATION ----------------
def recommend_meals():
    df = pd.read_csv("healthy_meal_plans.csv")

    df['meal_name'] = df['meal_name'].str.lower()

    # Denormalize
    df['calories'] *= 800
    df['protein'] *= 60
    df['fat'] *= 50
    df['carbs'] *= 100

    df['calculated_calories'] = (
        df['protein'] * 4 +
        df['fat'] * 9 +
        df['carbs'] * 4
    )

    goal = input("Goal (loss/gain/maintain): ").lower()
    preference = input("Preference (veg/vegan/keto/none): ").lower()
    gluten = input("Gluten free (yes/no): ").lower()

    filtered_df = df.copy()

    if preference != "none" and preference in filtered_df.columns:
        filtered_df = filtered_df[filtered_df[preference] == 1]

    if gluten == "yes" and "gluten_free" in filtered_df.columns:
        filtered_df = filtered_df[filtered_df["gluten_free"] == 1]

    if filtered_df.empty:
        print("No meals found.")
        return

    if goal == "loss":
        target = [400, 35, 12, 45]
    elif goal == "gain":
        target = [750, 50, 25, 100]
    else:
        target = [550, 40, 18, 70]

    features = ['calculated_calories', 'protein', 'fat', 'carbs']
    X = filtered_df[features].values

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    target_scaled = scaler.transform([target])

    knn = NearestNeighbors(n_neighbors=5)
    knn.fit(X_scaled)

    distances, indices = knn.kneighbors(target_scaled)

    print("\n--- Recommended Meals ---")
    for i, idx in enumerate(indices[0]):
        meal = filtered_df.iloc[idx]
        print(f"\n{i+1}. {meal['meal_name'].title()}")
        print(f"Calories: {round(meal['calculated_calories'],1)}")
        print(f"Protein: {round(meal['protein'],1)}")
        print(f"Fat: {round(meal['fat'],1)}")
        print(f"Carbs: {round(meal['carbs'],1)}")


# ---------------- MODULE 3: MEAL HEALTH ----------------
def train_health_model(df):
    def label(row):
        score = 0
        if row['calories'] <= 450: score += 1
        if row['fat'] <= 15: score += 1
        if row['protein'] >= 25: score += 1
        if row['carbs'] <= 55: score += 1
        return 1 if score >= 3 else 0

    df['is_healthy'] = df.apply(label, axis=1)

    X = df[['calories', 'protein', 'fat', 'carbs']]
    y = df['is_healthy']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    lr = LogisticRegression(max_iter=1000)
    lr.fit(X_train, y_train)

    return lr, scaler


def check_meal_health(model, scaler):
    cal = float(input("Calories: "))
    protein = float(input("Protein: "))
    fat = float(input("Fat: "))
    carbs = float(input("Carbs: "))

    sample = scaler.transform([[cal, protein, fat, carbs]])
    pred = model.predict(sample)[0]

    if pred == 1:
        print("Healthy")
    else:
        print("Not Healthy")


# ---------------- MODULE 4: WEIGHT PREDICTION ----------------
def predict_weight():
    current_weight = float(input("Current weight: "))
    calories = float(input("Daily calories: "))
    activity = float(input("Activity hours: "))
    days = int(input("Days: "))

    weights = []
    w = current_weight

    for d in range(days):
        change = (calories - activity * 200) / 7700
        w += change
        weights.append(w)

    plt.plot(weights)
    plt.title("Weight Prediction")
    plt.xlabel("Days")
    plt.ylabel("Weight")
    plt.show()


# ---------------- MODULE 5: MESS ADVISORY ----------------
def mess_advisory():
    meals = ["rice", "dal", "paneer", "chapati", "salad"]

    goal = input("Goal (loss/gain/maintain): ").lower()

    print("\nRecommended Plate:")
    for item in meals:
        if goal == "loss":
            portion = "small"
        elif goal == "gain":
            portion = "large"
        else:
            portion = "medium"

        print(item, "->", portion)


# ---------------- MODULE 6: FOOD IDENTIFICATION USING CNN ----------------


# Load model once (global for efficiency)
print("Loading CNN model (MobileNetV2)...")
cnn_model = MobileNetV2(weights='imagenet')
print("Model loaded successfully!\n")

# Nutrition database (from your PDF)
food_nutrition = {
    "pizza": {"calories": 570, "protein": 22, "fat": 25, "carbs": 68},
    "burger": {"calories": 354, "protein": 17, "fat": 18, "carbs": 29},
    "banana": {"calories": 105, "protein": 1.3, "fat": 0.3, "carbs": 27},
    "apple": {"calories": 95, "protein": 0.5, "fat": 0.3, "carbs": 25},
    "rice": {"calories": 206, "protein": 4.3, "fat": 0.4, "carbs": 45},
    "salad": {"calories": 150, "protein": 5, "fat": 8, "carbs": 15},
    "cake": {"calories": 350, "protein": 5, "fat": 15, "carbs": 50},
    "fries": {"calories": 365, "protein": 4, "fat": 17, "carbs": 63}
}


def identify_and_classify():
    try:
        # ---------------- INPUT ----------------
        img_path = input("Enter image path: ").strip().replace("\\", "/")

        if not os.path.isfile(img_path):
            print("❌ File not found. Check path.")
            return

        # ---------------- DISPLAY IMAGE ----------------
        img_display = plt.imread(img_path)
        plt.imshow(img_display)
        plt.title("Input Image")
        plt.axis('off')
        plt.show()

        # ---------------- PREPROCESS ----------------
        img = image.load_img(img_path, target_size=(224, 224))
        img_array = image.img_to_array(img)

        img_array = np.expand_dims(img_array, axis=0)
        img_array = preprocess_input(img_array)

        # ---------------- PREDICTION ----------------
        print("\n🔍 CNN analyzing image...")
        preds = cnn_model.predict(img_array, verbose=0)

        decoded = decode_predictions(preds, top=3)[0]

        print("\n--- Top Predictions ---")
        for i, (_, label, prob) in enumerate(decoded):
            print(f"{i+1}. {label} → {round(prob*100,2)}%")

        # ---------------- FINAL LABEL ----------------
        top_label = decoded[0][1].lower().replace("_", " ")
        print("\nCNN thinks this is:", top_label)

        # ---------------- NUTRITION LOOKUP ----------------
        nutrition = food_nutrition.get(top_label)

        if not nutrition:
            print("\n⚠️ Food not in database. Enter manually:")
            nutrition = {
                "calories": float(input("Calories: ")),
                "protein": float(input("Protein: ")),
                "fat": float(input("Fat: ")),
                "carbs": float(input("Carbs: "))
            }

        print("\n--- Nutrition ---")
        print("Calories:", nutrition["calories"])
        print("Protein:", nutrition["protein"])
        print("Fat:", nutrition["fat"])
        print("Carbs:", nutrition["carbs"])

        # ---------------- HEALTH CHECK ----------------
        print("\n--- Health Classification ---")

        score = 0
        if nutrition["calories"] <= 450: score += 1
        if nutrition["fat"] <= 15: score += 1
        if nutrition["protein"] >= 25: score += 1
        if nutrition["carbs"] <= 55: score += 1

        if score >= 3:
            print("✅ This meal is HEALTHY")
        else:
            print("❌ This meal is NOT HEALTHY")

        # ---------------- GOAL CHECK ----------------
        goal = input("\nEnter your goal (loss/gain/maintain): ").lower()

        cal = nutrition["calories"]

        print("\n--- Goal Suitability ---")

        if goal == "loss":
            if cal < 350:
                print("Good for weight loss")
            else:
                print("Not ideal for weight loss")

        elif goal == "gain":
            if cal > 500:
                print("Good for weight gain")
            else:
                print("Not ideal for weight gain")

        elif goal == "maintain":
            if 350 <= cal <= 500:
                print("Good for maintenance")
            else:
                print("Not ideal for maintenance")

        else:
            print("Invalid goal")

    except Exception as e:
        print(" Error:", e)


# ---------------- MAIN MENU ----------------
def main():
    model = None
    scaler = None

    while True:
        print("\n==== MAIN MENU ====")
        print("1. Calculate BMI")
        print("2. Meal Recommendation")
        print("3. Check Meal Health")
        print("4. Weight Prediction")
        print("5. Mess Advisory")
        print("6. Identify Food (CNN)")
        print("7. Exit")

        choice = input("Enter choice: ")

        if choice == "1":
            calculate_bmi()

        elif choice == "2":
            recommend_meals()

        elif choice == "3":
            if model is None:
                df = pd.read_csv("healthy_meal_plans.csv")
                model, scaler = train_health_model(df)
            check_meal_health(model, scaler)

        elif choice == "4":
            predict
            _weight()

        elif choice == "5":
            mess_advisory()

        elif choice == "6":
            identify_food()

        elif choice == "7":
            break

        else:
            print("Invalid choice")


if __name__ == "__main__":
    main()






    
