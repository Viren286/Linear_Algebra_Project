# Linear_Algebra_Project
RREF Linear Equation Solver

A powerful and flexible Python program that solves systems of linear equations using the Reduced Row Echelon Form (RREF) method. It works for any number of variables and equations, supports floating-point inputs, and automatically detects whether a system has no solution, a unique solution, or infinitely many solutions.

Features

Implements RREF from scratch using elementary row operations

Handles any size system:

More equations than variables

Fewer equations than variables

Equal number of equations and variables

Supports floating-point coefficients

Detects and classifies:

No solution (inconsistent system)

Unique solution

Infinite solutions, printed as a general solution in terms of free parameters

Interactive command-line interface

Numerically stable using tolerance-based pivoting

Requirements

Python 3.8 or higher

NumPy

Install NumPy if not already installed:

pip install numpy

How to Run
python Linear_equation_solver.py

Input Format

Enter number of variables

Enter number of equations

For each equation, enter all coefficients followed by the constant term

Example

If your equation is:

a1x + a2y + ... + anz = c


Then your input should be:

a1 a2 ... an c

Sample Input
Number of variables: 5
Number of equations: 5

Equation 1: 1 1 1 1 1 5
Equation 2: 2 1 1 1 1 6
Equation 3: 1 2 1 1 1 7
Equation 4: 1 1 2 1 1 8
Equation 5: 1 1 1 2 1 9

Sample Output
RREF Form:

1 0 0 0 0 | 1
0 1 0 0 0 | 2
0 0 1 0 0 | 3
0 0 0 1 0 | 4
0 0 0 0 1 | -5

Unique solution:

x1 = 1
x2 = 2
x3 = 3
x4 = 4
x5 = -5

Sample Output (infinitely many solutions)

For x1 + 2x2 - x4 = 3 and x3 + 2x4 = 4 (4 variables, 2 equations):

Infinitely many solutions. General solution:

x1 = 3 - 2*t1 + t2
x2 = t1   (free)
x3 = 4 - 2*t2
x4 = t2   (free)

Pick any values for t1 and t2 to get a specific solution.

How It Works

Converts the system into an augmented matrix

Applies forward elimination to form row echelon form

Applies backward elimination to form reduced row echelon form

Checks for inconsistency

Identifies pivot columns

Classifies and prints the solution

Possible Outcomes
Condition	Result
Contradictory equations	No solution
Full rank (pivots = variables)	Unique solution
Rank < variables	Infinite solutions (general solution printed)
Project Highlights

No black-box solvers used

Fully manual RREF logic

Works for real engineering, physics, and data problems

Great for learning linear algebra and numerical methods

Author

Built by Viren and Jai
Second-year engineering student
Focused on strong fundamentals in mathematics and programming
