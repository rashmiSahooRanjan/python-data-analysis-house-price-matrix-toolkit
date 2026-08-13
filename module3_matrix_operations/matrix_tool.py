"""
Module 3: Matrix Operations Tool
A beginner-friendly tool for performing matrix operations using NumPy
"""

import numpy as np
import sys


def print_header():
    """
    Display the main menu header
    """
    print("\n" + "=" * 50)
    print(" " * 10 + "MATRIX OPERATIONS TOOL")
    print("=" * 50)
    print("\nAvailable Operations:")
    print("  1. Matrix Addition (A + B)")
    print("  2. Matrix Subtraction (A - B)")
    print("  3. Matrix Multiplication (A × B)")
    print("  4. Matrix Transpose (A^T)")
    print("  5. Matrix Determinant (det(A))")
    print("  6. Exit")
    print("=" * 50)


def get_matrix_input(matrix_name):
    """
    Get matrix dimensions and values from user
    Returns a NumPy array
    """
    print(f"\n--- Enter {matrix_name} ---")
    
    try:
        # Get dimensions
        rows = int(input(f"Enter number of rows for {matrix_name}: "))
        cols = int(input(f"Enter number of columns for {matrix_name}: "))
        
        # Validate dimensions
        if rows <= 0 or cols <= 0:
            print("Error: Rows and columns must be positive integers!")
            return None
        
        print(f"\nEnter values for {matrix_name} ({rows}×{cols}):")
        print(f"(Enter {cols} values per row, separated by spaces)")
        
        matrix_values = []
        
        for i in range(rows):
            while True:
                try:
                    row_input = input(f"Row {i+1}: ")
                    row_values = [float(x) for x in row_input.split()]
                    
                    # Check if correct number of values
                    if len(row_values) != cols:
                        print(f"Error: Please enter exactly {cols} values!")
                        continue
                    
                    matrix_values.append(row_values)
                    break
                
                except ValueError:
                    print("Error: Please enter valid numbers!")
        
        # Convert to NumPy array
        matrix = np.array(matrix_values)
        
        print(f"\n✓ {matrix_name} created successfully:")
        print(matrix)
        
        return matrix
    
    except ValueError:
        print("Error: Please enter valid integers for dimensions!")
        return None
    except Exception as e:
        print(f"Error: {e}")
        return None


def matrix_addition(A, B):
    """
    Perform matrix addition: A + B
    Both matrices must have the same dimensions
    """
    print("\n" + "-" * 50)
    print("MATRIX ADDITION (A + B)")
    print("-" * 50)
    
    # Check dimensions
    if A.shape != B.shape:
        print(f"Error: Dimensions don't match!")
        print(f"  Matrix A: {A.shape}")
        print(f"  Matrix B: {B.shape}")
        print("Matrices must have the same dimensions for addition.")
        return
    
    print(f"\nMatrix A ({A.shape[0]}×{A.shape[1]}):")
    print(A)
    print(f"\nMatrix B ({B.shape[0]}×{B.shape[1]}):")
    print(B)
    
    # Perform addition
    result = A + B
    
    print(f"\nA + B = ")
    print(result)
    
    print("\nExplanation:")
    print("Addition is performed element-wise:")
    print("- Each element in A is added to the corresponding element in B")
    print("- Result has the same dimensions as A and B")


def matrix_subtraction(A, B):
    """
    Perform matrix subtraction: A - B
    Both matrices must have the same dimensions
    """
    print("\n" + "-" * 50)
    print("MATRIX SUBTRACTION (A - B)")
    print("-" * 50)
    
    # Check dimensions
    if A.shape != B.shape:
        print(f"Error: Dimensions don't match!")
        print(f"  Matrix A: {A.shape}")
        print(f"  Matrix B: {B.shape}")
        print("Matrices must have the same dimensions for subtraction.")
        return
    
    print(f"\nMatrix A ({A.shape[0]}×{A.shape[1]}):")
    print(A)
    print(f"\nMatrix B ({B.shape[0]}×{B.shape[1]}):")
    print(B)
    
    # Perform subtraction
    result = A - B
    
    print(f"\nA - B = ")
    print(result)
    
    print("\nExplanation:")
    print("Subtraction is performed element-wise:")
    print("- Each element in B is subtracted from the corresponding element in A")
    print("- Result has the same dimensions as A and B")


def matrix_multiplication(A, B):
    """
    Perform matrix multiplication: A × B
    Number of columns in A must equal number of rows in B
    """
    print("\n" + "-" * 50)
    print("MATRIX MULTIPLICATION (A × B)")
    print("-" * 50)
    
    # Check dimensions
    if A.shape[1] != B.shape[0]:
        print(f"Error: Incompatible dimensions for multiplication!")
        print(f"  Matrix A: {A.shape} (rows={A.shape[0]}, cols={A.shape[1]})")
        print(f"  Matrix B: {B.shape} (rows={B.shape[0]}, cols={B.shape[1]})")
        print(f"\nFor multiplication A×B:")
        print(f"  Number of columns in A ({A.shape[1]}) must equal")
        print(f"  Number of rows in B ({B.shape[0]})")
        return
    
    print(f"\nMatrix A ({A.shape[0]}×{A.shape[1]}):")
    print(A)
    print(f"\nMatrix B ({B.shape[0]}×{B.shape[1]}):")
    print(B)
    
    # Perform multiplication
    result = np.matmul(A, B)
    
    print(f"\nA × B = ({result.shape[0]}×{result.shape[1]}):")
    print(result)
    
    print("\nExplanation:")
    print("Matrix multiplication combines rows and columns:")
    print("- Each row in A is multiplied with each column in B")
    print(f"- Result dimensions: {A.shape[0]} rows × {B.shape[1]} columns")
    print("- Not commutative: A×B ≠ B×A")


def matrix_transpose(A):
    """
    Perform matrix transpose: A^T
    Swaps rows and columns
    """
    print("\n" + "-" * 50)
    print("MATRIX TRANSPOSE (A^T)")
    print("-" * 50)
    
    print(f"\nOriginal Matrix A ({A.shape[0]}×{A.shape[1]}):")
    print(A)
    
    # Perform transpose
    result = A.T
    
    print(f"\nTransposed Matrix A^T ({result.shape[0]}×{result.shape[1]}):")
    print(result)
    
    print("\nExplanation:")
    print("Transpose converts rows to columns and columns to rows:")
    print(f"- Original: {A.shape[0]} rows × {A.shape[1]} columns")
    print(f"- Transposed: {result.shape[0]} rows × {result.shape[1]} columns")
    print("- A^T means the transpose (T superscript) of matrix A")


def matrix_determinant(A):
    """
    Calculate matrix determinant
    Only works for square matrices (rows = columns)
    """
    print("\n" + "-" * 50)
    print("MATRIX DETERMINANT (det(A))")
    print("-" * 50)
    
    # Check if square matrix
    if A.shape[0] != A.shape[1]:
        print(f"Error: Matrix must be square!")
        print(f"  Current dimensions: {A.shape[0]}×{A.shape[1]}")
        print(f"  Determinant only works for square matrices")
        print(f"  (Number of rows must equal number of columns)")
        return
    
    print(f"\nMatrix A ({A.shape[0]}×{A.shape[1]}):")
    print(A)
    
    # Calculate determinant
    try:
        det = np.linalg.det(A)
        
        print(f"\nDeterminant of A = {det:.6f}")
        
        print("\nExplanation:")
        print("Determinant is a special value calculated from a square matrix:")
        print("- Used to determine if a matrix has an inverse")
        print("- If det(A) = 0: Matrix is singular (no inverse exists)")
        print("- If det(A) ≠ 0: Matrix is invertible")
        
        if abs(det) < 1e-10:
            print("\n⚠ This matrix is SINGULAR (determinant ≈ 0)")
            print("  It cannot be inverted.")
        else:
            print(f"\n✓ This matrix is NON-SINGULAR (determinant ≠ 0)")
            print("  It can be inverted.")
    
    except Exception as e:
        print(f"Error calculating determinant: {e}")


def main():
    """
    Main function to run the matrix operations tool
    """
    print("\n" + "=" * 70)
    print(" " * 15 + "MODULE 3: MATRIX OPERATIONS TOOL")
    print("=" * 70)
    
    while True:
        print_header()
        
        try:
            # Get user choice
            choice = input("\nEnter your choice (1-6): ").strip()
            
            # Exit option
            if choice == '6':
                print("\n" + "=" * 50)
                print("Thank you for using Matrix Operations Tool!")
                print("=" * 50 + "\n")
                sys.exit(0)
            
            # Operations that need 2 matrices
            if choice in ['1', '2', '3']:
                print("\n" + "=" * 50)
                print("MATRIX INPUT")
                print("=" * 50)
                
                A = get_matrix_input("Matrix A")
                if A is None:
                    continue
                
                B = get_matrix_input("Matrix B")
                if B is None:
                    continue
                
                if choice == '1':
                    matrix_addition(A, B)
                elif choice == '2':
                    matrix_subtraction(A, B)
                elif choice == '3':
                    matrix_multiplication(A, B)
            
            # Operations that need 1 matrix
            elif choice in ['4', '5']:
                print("\n" + "=" * 50)
                print("MATRIX INPUT")
                print("=" * 50)
                
                A = get_matrix_input("Matrix A")
                if A is None:
                    continue
                
                if choice == '4':
                    matrix_transpose(A)
                elif choice == '5':
                    matrix_determinant(A)
            
            else:
                print("\n✗ Invalid choice! Please enter a number between 1 and 6.")
            
            # Ask if user wants to continue
            print("\n" + "-" * 50)
            cont = input("Do you want to perform another operation? (yes/no): ").strip().lower()
            if cont not in ['yes', 'y']:
                print("\n" + "=" * 50)
                print("Thank you for using Matrix Operations Tool!")
                print("=" * 50 + "\n")
                break
        
        except KeyboardInterrupt:
            print("\n\nProgram interrupted by user.")
            print("Thank you for using Matrix Operations Tool!\n")
            sys.exit(0)
        
        except Exception as e:
            print(f"\n✗ An error occurred: {e}")
            print("Please try again.")


if __name__ == "__main__":
    main()
