"""
Module 2: House Price Prediction using Linear Regression
A beginner-friendly machine learning project to predict house prices
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import os
import urllib.request
import warnings

warnings.filterwarnings('ignore')

# Set style for plots
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 7)

# Get directory paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, 'data')
OUTPUT_DIR = os.path.join(BASE_DIR, 'output')
MODEL_DIR = os.path.join(BASE_DIR, 'model')

# Create directories if they don't exist
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)


def create_sample_dataset(csv_path):
    """
    Create a beginner-friendly house price dataset if needed
    Features are simple and easy to understand
    """
    np.random.seed(42)
    
    n_samples = 200
    
    data = {
        'Living_Area': np.random.randint(1000, 5000, n_samples),  # Square feet
        'Bedrooms': np.random.randint(1, 7, n_samples),           # Number of bedrooms
        'Bathrooms': np.random.randint(1, 5, n_samples),          # Number of bathrooms
        'Total_Rooms': np.random.randint(5, 20, n_samples),       # Total rooms
        'Year_Built': np.random.randint(1950, 2023, n_samples),   # Year built
        'House_Quality': np.random.randint(1, 11, n_samples),     # Quality rating (1-10)
        'Price': None  # Will be calculated
    }
    
    # Create price based on features (realistic relationship)
    living_area = data['Living_Area']
    bedrooms = data['Bedrooms']
    bathrooms = data['Bathrooms']
    year_built = data['Year_Built']
    quality = data['House_Quality']
    
    # Price formula: more area, bedrooms, bathrooms, newer = higher price
    price = (
        50 * living_area +           # $50 per square foot
        20000 * bedrooms +            # $20k per bedroom
        15000 * bathrooms +           # $15k per bathroom
        500 * (year_built - 1950) +   # $500 per year of age
        10000 * quality +             # $10k per quality point
        np.random.normal(0, 30000, n_samples)  # Random variation
    )
    
    data['Price'] = np.maximum(price, 100000).astype(int)  # Ensure positive prices
    
    df = pd.DataFrame(data)
    df.to_csv(csv_path, index=False)
    print(f"✓ Sample house price dataset created at {csv_path}")
    return df


def download_dataset():
    """
    Load or create the dataset
    For this beginner project, we create a realistic synthetic dataset
    """
    csv_path = os.path.join(DATA_DIR, 'house_prices.csv')
    
    # Check if dataset already exists
    if os.path.exists(csv_path):
        print("✓ Dataset already exists locally.")
        return csv_path
    
    print("Creating house price dataset...")
    create_sample_dataset(csv_path)
    return csv_path


def load_dataset(csv_path):
    """
    Load the dataset using Pandas
    """
    try:
        df = pd.read_csv(csv_path)
        print("\n" + "=" * 60)
        print("✓ Dataset loaded successfully")
        print("=" * 60)
        return df
    except FileNotFoundError:
        print(f"Error: File not found at {csv_path}")
        return None
    except Exception as e:
        print(f"Error loading dataset: {e}")
        return None


def explore_dataset(df):
    """
    Explore and display dataset information
    """
    print("\n" + "=" * 60)
    print("DATASET EXPLORATION")
    print("=" * 60)
    
    print(f"\nDataset Shape: {df.shape[0]} rows × {df.shape[1]} columns")
    
    print(f"\nColumn Names and Data Types:")
    for col in df.columns:
        print(f"  • {col}: {df[col].dtype}")
    
    print(f"\nFirst 5 Rows:")
    print(df.head())
    
    print(f"\nDataset Information:")
    print(df.info())
    
    print(f"\nMissing Values:")
    missing = df.isnull().sum()
    if missing.sum() == 0:
        print("  ✓ No missing values found!")
    else:
        print(missing)
    
    print(f"\nStatistical Summary:")
    print(df.describe())


def preprocess_data(df):
    """
    Preprocess the data
    Handle missing values, outliers, and prepare for model training
    """
    print("\n" + "=" * 60)
    print("DATA PREPROCESSING")
    print("=" * 60)
    
    df_processed = df.copy()
    
    # Step 1: Check and handle missing values
    print("\n1. Handling Missing Values:")
    missing = df_processed.isnull().sum()
    if missing.sum() > 0:
        print(f"   Found missing values: {missing.sum()}")
        df_processed = df_processed.dropna()
        print(f"   ✓ Removed rows with missing values")
    else:
        print("   ✓ No missing values to handle")
    
    # Step 2: Check for duplicates
    print("\n2. Handling Duplicate Rows:")
    duplicates = df_processed.duplicated().sum()
    if duplicates > 0:
        print(f"   Found {duplicates} duplicate rows")
        df_processed = df_processed.drop_duplicates()
        print(f"   ✓ Removed duplicate rows")
    else:
        print("   ✓ No duplicate rows found")
    
    # Step 3: Handle outliers using IQR method
    print("\n3. Handling Outliers:")
    numeric_cols = df_processed.select_dtypes(include=[np.number]).columns
    
    initial_rows = len(df_processed)
    for col in numeric_cols:
        Q1 = df_processed[col].quantile(0.25)
        Q3 = df_processed[col].quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR
        
        # Keep values within bounds
        df_processed = df_processed[
            (df_processed[col] >= lower_bound) & 
            (df_processed[col] <= upper_bound)
        ]
    
    outliers_removed = initial_rows - len(df_processed)
    if outliers_removed > 0:
        print(f"   ✓ Removed {outliers_removed} outlier rows")
    else:
        print("   ✓ No significant outliers found")
    
    # Step 4: Check data integrity
    print("\n4. Data Integrity Check:")
    print(f"   ✓ Final dataset shape: {df_processed.shape}")
    print(f"   ✓ Rows remaining: {len(df_processed)}")
    print(f"   ✓ Columns: {len(df_processed.columns)}")
    
    return df_processed


def select_features(df):
    """
    Select meaningful features for the model
    Explain why each feature is useful
    """
    print("\n" + "=" * 60)
    print("FEATURE SELECTION")
    print("=" * 60)
    
    # Define features and target
    features = ['Living_Area', 'Bedrooms', 'Bathrooms', 'Total_Rooms', 'Year_Built', 'House_Quality']
    target = 'Price'
    
    print("\nSelected Features:")
    print("\n1. Living_Area (Square Feet)")
    print("   Why: Larger area generally means higher price")
    print(f"   Range: {df['Living_Area'].min()} - {df['Living_Area'].max()}")
    
    print("\n2. Bedrooms")
    print("   Why: More bedrooms adds value to the house")
    print(f"   Range: {df['Bedrooms'].min()} - {df['Bedrooms'].max()}")
    
    print("\n3. Bathrooms")
    print("   Why: More bathrooms increases comfort and value")
    print(f"   Range: {df['Bathrooms'].min()} - {df['Bathrooms'].max()}")
    
    print("\n4. Total_Rooms")
    print("   Why: More total rooms means more space and functionality")
    print(f"   Range: {df['Total_Rooms'].min()} - {df['Total_Rooms'].max()}")
    
    print("\n5. Year_Built")
    print("   Why: Newer houses often have better condition and features")
    print(f"   Range: {df['Year_Built'].min()} - {df['Year_Built'].max()}")
    
    print("\n6. House_Quality (1-10 rating)")
    print("   Why: Quality directly affects price")
    print(f"   Range: {df['House_Quality'].min()} - {df['House_Quality'].max()}")
    
    print(f"\nTarget Variable:")
    print(f"• Price (in dollars)")
    print(f"  Range: ${df[target].min():,.0f} - ${df[target].max():,.0f}")
    
    return features, target


def prepare_train_test_data(df, features, target):
    """
    Split data into training and testing sets
    80% for training, 20% for testing
    """
    print("\n" + "=" * 60)
    print("TRAIN-TEST SPLIT")
    print("=" * 60)
    
    # Separate features and target
    X = df[features]
    y = df[target]
    
    # Split: 80% training, 20% testing
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,      # 20% for testing
        random_state=42      # For reproducibility
    )
    
    print(f"\nDataset Split:")
    print(f"  Total samples: {len(df)}")
    print(f"  Training samples: {len(X_train)} (80%)")
    print(f"  Testing samples: {len(X_test)} (20%)")
    print(f"  Features used: {len(features)}")
    
    print(f"\nFeature Statistics (Training Set):")
    print(X_train.describe())
    
    return X_train, X_test, y_train, y_test


def train_model(X_train, y_train):
    """
    Train the Linear Regression model
    """
    print("\n" + "=" * 60)
    print("MODEL TRAINING")
    print("=" * 60)
    
    print("\nTraining Linear Regression Model...")
    
    # Create and train the model
    model = LinearRegression()
    model.fit(X_train, y_train)
    
    print("✓ Model training completed!")
    
    # Display model coefficients (weights for each feature)
    print("\nModel Coefficients (How much each feature affects price):")
    for feature, coef in zip(X_train.columns, model.coef_):
        print(f"  • {feature}: ${coef:,.2f} (per unit increase)")
    
    print(f"\nIntercept (Base price): ${model.intercept_:,.2f}")
    
    return model


def make_predictions(model, X_test, y_test):
    """
    Make predictions on the test set
    """
    print("\n" + "=" * 60)
    print("PREDICTIONS")
    print("=" * 60)
    
    print("\nMaking predictions on test set...")
    y_pred = model.predict(X_test)
    print("✓ Predictions completed!")
    
    print("\nSample Predictions (First 10 test cases):")
    print("\nActual Price vs Predicted Price:")
    for i in range(min(10, len(y_test))):
        actual = y_test.iloc[i]
        predicted = y_pred[i]
        error = actual - predicted
        error_percent = (abs(error) / actual) * 100
        print(f"  {i+1}. Actual: ${actual:>10,.0f} | Predicted: ${predicted:>10,.0f} | Error: {error_percent:>6.2f}%")
    
    return y_pred


def evaluate_model(y_test, y_pred):
    """
    Evaluate model performance using multiple metrics
    """
    print("\n" + "=" * 60)
    print("MODEL EVALUATION")
    print("=" * 60)
    
    # Calculate metrics
    mae = mean_absolute_error(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, y_pred)
    
    print(f"\nEvaluation Metrics:")
    print(f"\n1. MAE (Mean Absolute Error): ${mae:,.2f}")
    print("   Explanation: Average difference between actual and predicted price")
    print("   - Lower is better")
    
    print(f"\n2. MSE (Mean Squared Error): {mse:,.2f}")
    print("   Explanation: Average of squared differences (penalizes large errors more)")
    print("   - Lower is better")
    
    print(f"\n3. RMSE (Root Mean Squared Error): ${rmse:,.2f}")
    print("   Explanation: Square root of MSE, in same units as price")
    print("   - Lower is better")
    
    print(f"\n4. R² Score: {r2:.4f} (Range: 0 to 1)")
    print("   Explanation: How well the model explains the variation in prices")
    if r2 > 0.7:
        print("   ✓ GOOD: Model explains more than 70% of price variation")
    elif r2 > 0.5:
        print("   ⚠ MODERATE: Model explains more than 50% of price variation")
    else:
        print("   ⚠ POOR: Model explains less than 50% of price variation")
    
    return mae, mse, rmse, r2


def visualize_results(y_test, y_pred, output_dir):
    """
    Create visualizations of model results
    """
    print("\n" + "=" * 60)
    print("CREATING VISUALIZATIONS")
    print("=" * 60)
    
    # Plot 1: Actual vs Predicted
    plt.figure(figsize=(12, 7))
    
    plt.scatter(y_test, y_pred, alpha=0.6, s=100, color='steelblue', edgecolors='navy')
    
    # Add diagonal line (perfect prediction)
    min_val = min(y_test.min(), y_pred.min())
    max_val = max(y_test.max(), y_pred.max())
    plt.plot([min_val, max_val], [min_val, max_val], 'r--', lw=2, label='Perfect Prediction')
    
    plt.xlabel('Actual Price ($)', fontsize=12, fontweight='bold')
    plt.ylabel('Predicted Price ($)', fontsize=12, fontweight='bold')
    plt.title('Actual vs Predicted House Prices', fontsize=14, fontweight='bold')
    plt.legend(fontsize=10)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    
    chart_path = os.path.join(output_dir, 'actual_vs_predicted.png')
    plt.savefig(chart_path, dpi=300, bbox_inches='tight')
    print(f"\n✓ Visualization saved: {chart_path}")
    
    print("\nChart Explanation:")
    print("- Each point shows one house from the test set")
    print("- X-axis: The ACTUAL price of the house")
    print("- Y-axis: What our model PREDICTED the price to be")
    print("- Points close to the RED diagonal line = Good predictions")
    print("- Points far from the line = Errors in prediction")
    
    plt.close()


def user_prediction(model, features):
    """
    Allow user to input house details and get a price prediction
    """
    print("\n" + "=" * 60)
    print("PREDICT PRICE FOR YOUR HOUSE")
    print("=" * 60)
    
    print("\nEnter the house details:")
    
    try:
        # Get user inputs
        living_area = float(input("Living Area (square feet, e.g., 2000): "))
        bedrooms = int(input("Number of Bedrooms (e.g., 3): "))
        bathrooms = int(input("Number of Bathrooms (e.g., 2): "))
        total_rooms = int(input("Total Rooms (e.g., 10): "))
        year_built = int(input("Year Built (e.g., 2010): "))
        quality = int(input("House Quality Rating (1-10, e.g., 7): "))
        
        # Validate inputs
        if living_area <= 0 or bedrooms <= 0 or bathrooms <= 0 or total_rooms <= 0:
            print("Error: All values must be positive!")
            return
        
        if year_built < 1800 or year_built > 2024:
            print("Error: Year built should be between 1800 and 2024!")
            return
        
        if quality < 1 or quality > 10:
            print("Error: Quality rating should be between 1 and 10!")
            return
        
        # Create input dataframe
        user_input = pd.DataFrame({
            'Living_Area': [living_area],
            'Bedrooms': [bedrooms],
            'Bathrooms': [bathrooms],
            'Total_Rooms': [total_rooms],
            'Year_Built': [year_built],
            'House_Quality': [quality]
        })
        
        # Make prediction
        predicted_price = model.predict(user_input)[0]
        
        print("\n" + "=" * 60)
        print("PREDICTION RESULT")
        print("=" * 60)
        print(f"\nHouse Details:")
        print(f"  • Living Area: {living_area:,.0f} sq ft")
        print(f"  • Bedrooms: {bedrooms}")
        print(f"  • Bathrooms: {bathrooms}")
        print(f"  • Total Rooms: {total_rooms}")
        print(f"  • Year Built: {year_built}")
        print(f"  • Quality Rating: {quality}/10")
        
        print(f"\n✓ ESTIMATED HOUSE PRICE: ${predicted_price:,.2f}")
        print("\nNote: This is an estimate based on the trained model.")
        print("Actual price may vary due to market conditions and other factors.")
        
    except ValueError:
        print("Error: Please enter valid numbers!")
    except Exception as e:
        print(f"Error during prediction: {e}")


def main():
    """
    Main function to run the complete house price prediction project
    """
    print("\n" + "=" * 70)
    print(" " * 10 + "MODULE 2: HOUSE PRICE PREDICTION")
    print(" " * 15 + "Using Linear Regression")
    print("=" * 70)
    
    # Step 1: Load dataset
    print("\nStep 1: Loading Dataset")
    csv_path = download_dataset()
    df = load_dataset(csv_path)
    
    if df is None:
        print("Failed to load dataset. Exiting.")
        return
    
    # Step 2: Explore dataset
    print("\nStep 2: Exploring Dataset")
    explore_dataset(df)
    
    # Step 3: Preprocess data
    print("\nStep 3: Preprocessing Data")
    df_processed = preprocess_data(df)
    
    # Step 4: Select features
    print("\nStep 4: Selecting Features")
    features, target = select_features(df_processed)
    
    # Step 5: Prepare train-test data
    print("\nStep 5: Preparing Training and Testing Data")
    X_train, X_test, y_train, y_test = prepare_train_test_data(df_processed, features, target)
    
    # Step 6: Train model
    print("\nStep 6: Training Linear Regression Model")
    model = train_model(X_train, y_train)
    
    # Step 7: Make predictions
    print("\nStep 7: Making Predictions")
    y_pred = make_predictions(model, X_test, y_test)
    
    # Step 8: Evaluate model
    print("\nStep 8: Evaluating Model Performance")
    mae, mse, rmse, r2 = evaluate_model(y_test, y_pred)
    
    # Step 9: Visualize results
    print("\nStep 9: Visualizing Results")
    visualize_results(y_test, y_pred, OUTPUT_DIR)
    
    # Step 10: User prediction
    print("\nStep 10: User House Price Prediction")
    while True:
        user_prediction(model, features)
        again = input("\nDo you want to predict another house? (yes/no): ").lower()
        if again != 'yes' and again != 'y':
            break
    
    # Summary
    print("\n" + "=" * 70)
    print("PROJECT COMPLETE!")
    print("=" * 70)
    print(f"\nOutput files saved to: {OUTPUT_DIR}")
    print(f"  • actual_vs_predicted.png - Model performance visualization")
    print("\n" + "=" * 70 + "\n")


if __name__ == "__main__":
    main()
