"""
Module 1: CSV Data Analysis and Visualization
A beginner-friendly data analysis tool using Pandas and Matplotlib
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os
import urllib.request

# Set the style for better-looking plots
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (10, 6)

# Get the directory paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, 'data')
OUTPUT_DIR = os.path.join(BASE_DIR, 'output')
CHARTS_DIR = os.path.join(OUTPUT_DIR, 'charts')

# Create directories if they don't exist
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(CHARTS_DIR, exist_ok=True)


def download_dataset():
    """
    Download the Iris dataset from a reliable source
    This dataset is perfect for beginners - it has 150 rows and 4 numerical columns
    """
    csv_path = os.path.join(DATA_DIR, 'iris_dataset.csv')
    
    # Check if dataset already exists
    if os.path.exists(csv_path):
        print("Dataset already exists locally.")
        return csv_path
    
    print("Downloading Iris dataset...")
    try:
        # Download from reliable source
        url = "https://raw.githubusercontent.com/mwaskom/seaborn-data/master/iris.csv"
        urllib.request.urlretrieve(url, csv_path)
        print(f"Dataset downloaded successfully to {csv_path}\n")
        return csv_path
    except Exception as e:
        print(f"Error downloading dataset: {e}")
        print("Creating sample dataset instead...\n")
        create_sample_dataset(csv_path)
        return csv_path


def create_sample_dataset(csv_path):
    """
    Create a sample dataset if download fails
    This is a simple student performance dataset
    """
    import random
    random.seed(42)
    
    data = {
        'StudentID': range(1, 51),
        'Hours_Studied': [random.randint(1, 10) for _ in range(50)],
        'Previous_Score': [random.randint(40, 90) for _ in range(50)],
        'Attendance': [random.randint(60, 100) for _ in range(50)],
        'Final_Score': [random.randint(50, 100) for _ in range(50)]
    }
    
    df = pd.DataFrame(data)
    df.to_csv(csv_path, index=False)
    print(f"Sample dataset created at {csv_path}")


def load_dataset(csv_path):
    """
    Load the CSV dataset using Pandas
    """
    try:
        df = pd.read_csv(csv_path)
        print("=" * 50)
        print("✓ Dataset loaded successfully")
        print("=" * 50)
        return df
    except FileNotFoundError:
        print(f"Error: File not found at {csv_path}")
        return None
    except Exception as e:
        print(f"Error loading dataset: {e}")
        return None


def display_basic_info(df):
    """
    Display basic information about the dataset
    """
    print("\n" + "=" * 50)
    print("DATASET BASIC INFORMATION")
    print("=" * 50)
    
    # Dataset shape (rows and columns)
    print(f"\nDataset Shape: {df.shape[0]} rows × {df.shape[1]} columns")
    
    # Column names
    print(f"\nColumn Names:")
    for i, col in enumerate(df.columns, 1):
        print(f"  {i}. {col}")
    
    # Data types
    print(f"\nData Types:")
    print(df.dtypes)
    
    # First 5 rows
    print(f"\nFirst 5 Rows:")
    print(df.head())
    
    # Missing values
    print(f"\nMissing Values:")
    missing = df.isnull().sum()
    print(missing)
    
    # Dataset info
    print(f"\nDataset Info:")
    df.info()


def calculate_statistics(df):
    """
    Calculate and display statistical summary
    """
    print("\n" + "=" * 50)
    print("STATISTICAL ANALYSIS")
    print("=" * 50)
    
    # Get numerical columns only
    numerical_cols = df.select_dtypes(include=['number']).columns
    
    print(f"\nNumerical Columns: {list(numerical_cols)}")
    print(f"\nStatistical Summary:")
    print(df[numerical_cols].describe())
    
    # Calculate individual statistics
    print("\n" + "-" * 50)
    print("Detailed Statistics for Each Column:")
    print("-" * 50)
    
    for col in numerical_cols:
        print(f"\n{col}:")
        print(f"  Mean (Average):        {df[col].mean():.2f}")
        print(f"  Median (Middle value): {df[col].median():.2f}")
        print(f"  Minimum:               {df[col].min():.2f}")
        print(f"  Maximum:               {df[col].max():.2f}")
        print(f"  Standard Deviation:    {df[col].std():.2f}")
        print(f"  Count:                 {df[col].count()}")
    
    return numerical_cols


def create_bar_chart(df, numerical_cols):
    """
    Create a bar chart showing mean values of numerical columns
    """
    print("\n" + "=" * 50)
    print("Creating Bar Chart...")
    print("=" * 50)
    
    plt.figure(figsize=(12, 6))
    
    # Calculate mean values for each numerical column
    means = df[numerical_cols].mean()
    
    # Create bar chart
    bars = plt.bar(means.index, means.values, color='steelblue', edgecolor='navy', alpha=0.7)
    
    # Add value labels on top of bars
    for bar in bars:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.2f}',
                ha='center', va='bottom')
    
    # Customize the plot
    plt.title('Mean Values of Numerical Features', fontsize=16, fontweight='bold')
    plt.xlabel('Features', fontsize=12, fontweight='bold')
    plt.ylabel('Mean Value', fontsize=12, fontweight='bold')
    plt.xticks(rotation=45, ha='right')
    plt.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    
    # Save the chart
    chart_path = os.path.join(CHARTS_DIR, 'bar_chart.png')
    plt.savefig(chart_path, dpi=300, bbox_inches='tight')
    print(f"✓ Bar chart saved to {chart_path}")
    
    # Display explanation
    print("\nChart Explanation:")
    print("This bar chart shows the AVERAGE VALUE of each numerical feature in the dataset.")
    print("The height of each bar represents the mean value.")
    print("This helps us quickly compare which features have higher or lower values on average.")
    
    plt.close()


def create_scatter_plot(df, numerical_cols):
    """
    Create a scatter plot showing relationships between two key numerical columns
    """
    print("\n" + "=" * 50)
    print("Creating Scatter Plot...")
    print("=" * 50)
    
    if len(numerical_cols) < 2:
        print("Not enough numerical columns for scatter plot")
        return
    
    # Select first two numerical columns for scatter plot
    x_col = numerical_cols[0]
    y_col = numerical_cols[1]
    
    plt.figure(figsize=(12, 6))
    
    # Create scatter plot with color gradient
    scatter = plt.scatter(df[x_col], df[y_col], 
                         alpha=0.6, s=100, 
                         c=range(len(df)), cmap='viridis', 
                         edgecolors='black', linewidth=0.5)
    
    # Customize the plot
    plt.title(f'Relationship between {x_col} and {y_col}', fontsize=16, fontweight='bold')
    plt.xlabel(x_col, fontsize=12, fontweight='bold')
    plt.ylabel(y_col, fontsize=12, fontweight='bold')
    plt.colorbar(scatter, label='Data Point Index')
    plt.grid(alpha=0.3)
    plt.tight_layout()
    
    # Save the chart
    chart_path = os.path.join(CHARTS_DIR, 'scatter_plot.png')
    plt.savefig(chart_path, dpi=300, bbox_inches='tight')
    print(f"✓ Scatter plot saved to {chart_path}")
    
    # Display explanation
    print("\nChart Explanation:")
    print(f"This scatter plot shows the relationship between {x_col} and {y_col}.")
    print("Each point represents one row in the dataset.")
    print("If points form a pattern (line), it means the two features are related.")
    print("If points are scattered randomly, the features are not strongly related.")
    
    plt.close()


def create_heatmap(df, numerical_cols):
    """
    Create a correlation heatmap
    """
    print("\n" + "=" * 50)
    print("Creating Correlation Heatmap...")
    print("=" * 50)
    
    plt.figure(figsize=(10, 8))
    
    # Calculate correlation matrix
    correlation_matrix = df[numerical_cols].corr()
    
    # Create heatmap
    sns.heatmap(correlation_matrix, annot=True, fmt='.2f', 
                cmap='coolwarm', center=0,
                square=True, linewidths=1, 
                cbar_kws={"shrink": 0.8})
    
    # Customize the plot
    plt.title('Correlation Heatmap of Numerical Features', fontsize=16, fontweight='bold')
    plt.tight_layout()
    
    # Save the chart
    chart_path = os.path.join(CHARTS_DIR, 'correlation_heatmap.png')
    plt.savefig(chart_path, dpi=300, bbox_inches='tight')
    print(f"✓ Correlation heatmap saved to {chart_path}")
    
    # Display explanation
    print("\nChart Explanation:")
    print("This heatmap shows how different features are CORRELATED with each other.")
    print("- Values close to +1 (RED): Strong positive correlation (when one increases, other increases)")
    print("- Values close to -1 (BLUE): Strong negative correlation (when one increases, other decreases)")
    print("- Values close to 0 (WHITE): No correlation (features are independent)")
    print("\nCorrelation Matrix:")
    print(correlation_matrix)
    
    plt.close()


def generate_insights(df, numerical_cols):
    """
    Generate meaningful insights from the data
    """
    print("\n" + "=" * 50)
    print("DATA INSIGHTS & OBSERVATIONS")
    print("=" * 50)
    
    print("\n1. SUMMARY STATISTICS:")
    print(f"   - Total number of records: {len(df)}")
    print(f"   - Total number of features: {len(df.columns)}")
    print(f"   - Numerical features: {len(numerical_cols)}")
    print(f"   - Categorical features: {len(df.columns) - len(numerical_cols)}")
    
    print("\n2. DATA QUALITY:")
    missing_values = df.isnull().sum()
    if missing_values.sum() > 0:
        print(f"   - Missing values found: {missing_values.sum()} total")
        print("   - Missing values by column:")
        for col, count in missing_values[missing_values > 0].items():
            print(f"     * {col}: {count} missing values")
    else:
        print("   ✓ No missing values found - dataset is complete!")
    
    print("\n3. FEATURE RANGES:")
    for col in numerical_cols:
        min_val = df[col].min()
        max_val = df[col].max()
        range_val = max_val - min_val
        print(f"   - {col}: Range from {min_val:.2f} to {max_val:.2f} (range: {range_val:.2f})")
    
    print("\n4. CORRELATION INSIGHTS:")
    correlation_matrix = df[numerical_cols].corr()
    # Find strong correlations
    print("   - Strong correlations between features:")
    for i in range(len(correlation_matrix.columns)):
        for j in range(i+1, len(correlation_matrix.columns)):
            corr_value = correlation_matrix.iloc[i, j]
            if abs(corr_value) > 0.7:
                print(f"     * {correlation_matrix.columns[i]} ↔ {correlation_matrix.columns[j]}: {corr_value:.3f}")
    
    print("\n5. VARIABILITY:")
    print("   - Features with highest variation (Std Dev):")
    std_devs = df[numerical_cols].std().sort_values(ascending=False)
    for col in std_devs.head(3).index:
        print(f"     * {col}: Std Dev = {std_devs[col]:.2f}")
    
    print("\n6. RECOMMENDATIONS:")
    print("   - Data appears suitable for analysis and modeling")
    print("   - Consider the correlations when selecting features for prediction models")
    print("   - The visualizations above show the distribution and relationships in the data")


def main():
    """
    Main function to run the complete analysis
    """
    print("\n" + "=" * 70)
    print(" " * 15 + "MODULE 1: DATA ANALYSIS & VISUALIZATION")
    print("=" * 70)
    
    # Step 1: Download/load dataset
    print("\nStep 1: Loading Dataset")
    csv_path = download_dataset()
    df = load_dataset(csv_path)
    
    if df is None:
        print("Failed to load dataset. Exiting.")
        return
    
    # Step 2: Display basic information
    print("\nStep 2: Displaying Basic Information")
    display_basic_info(df)
    
    # Step 3: Calculate statistics
    print("\nStep 3: Calculating Statistics")
    numerical_cols = calculate_statistics(df)
    
    # Step 4: Create visualizations
    print("\nStep 4: Creating Visualizations")
    create_bar_chart(df, numerical_cols)
    create_scatter_plot(df, numerical_cols)
    create_heatmap(df, numerical_cols)
    
    # Step 5: Generate insights
    print("\nStep 5: Generating Insights")
    generate_insights(df, numerical_cols)
    
    # Summary
    print("\n" + "=" * 70)
    print("ANALYSIS COMPLETE!")
    print("=" * 70)
    print(f"\nAll charts have been saved to: {CHARTS_DIR}")
    print("\nGenerated files:")
    print(f"  1. bar_chart.png - Mean values of all numerical features")
    print(f"  2. scatter_plot.png - Relationship between two features")
    print(f"  3. correlation_heatmap.png - Correlations between all features")
    print("\n" + "=" * 70 + "\n")


if __name__ == "__main__":
    main()
