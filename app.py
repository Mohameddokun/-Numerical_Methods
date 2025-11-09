import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import sympy as sp
from io import StringIO
import warnings
warnings.filterwarnings('ignore')


st.set_page_config(
    page_title="Numerical Root Finding Methods",
    page_icon="🔍",
    layout="wide"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .method-section {
        background-color: #f0f2f6;
        padding: 1.5rem;
        border-radius: 10px;
        margin: 1rem 0;
        border-left: 5px solid #1f77b4;
    }
    .result-table {
        margin: 1rem 0;
    }
    .plot-container {
        margin: 2rem 0;
    }
</style>
""", unsafe_allow_html=True)

class RootFinder:
    def __init__(self, equation_str, tolerance=1e-6, max_iterations=100):
        self.equation_str = equation_str
        self.tolerance = tolerance
        self.max_iterations = max_iterations
        self.x = sp.Symbol('x')
        
        try:
            # Parse the equation (assuming form f(x) = 0)
            if '=' in equation_str:
                # Remove spaces and split by '='
                parts = equation_str.replace(' ', '').split('=')
                if len(parts) == 2:
                    self.f_expr = sp.sympify(parts[0]) - sp.sympify(parts[1])
                else:
                    self.f_expr = sp.sympify(equation_str)
            else:
                self.f_expr = sp.sympify(equation_str)
            
            # Convert to lambda function for numerical evaluation
            self.f = sp.lambdify(self.x, self.f_expr, 'numpy')
            self.f_prime = sp.lambdify(self.x, sp.diff(self.f_expr, self.x), 'numpy')
            
        except Exception as e:
            st.error(f"Error parsing equation: {e}")
            self.f = None
            self.f_prime = None
    
    def bisection_method(self, a, b):
        if self.f is None:
            return pd.DataFrame(), "Error in function definition"
        
        if self.f(a) * self.f(b) >= 0:
            return pd.DataFrame(), "Error: f(a) and f(b) must have opposite signs"
        
        iterations = []
        root = None
        
        for i in range(self.max_iterations):
            c = (a + b) / 2
            fc = self.f(c)
            
            # Calculate approximate error (for iterations after the first)
            if i > 0:
                error = abs((c - iterations[-1]['Root']) / c) * 100
            else:
                error = float('inf')
            
            iterations.append({
                'Iteration': i + 1,
                'a': a,
                'b': b,
                'Root': c,
                'f(c)': fc,
                'Approx Error %': error
            })
            
            if abs(fc) < self.tolerance or abs(b - a) < self.tolerance:
                root = c
                break
            
            if self.f(a) * fc < 0:
                b = c
            else:
                a = c
        
        df = pd.DataFrame(iterations)
        return df, root
    
    def false_position_method(self, a, b):
        if self.f is None:
            return pd.DataFrame(), "Error in function definition"
        
        if self.f(a) * self.f(b) >= 0:
            return pd.DataFrame(), "Error: f(a) and f(b) must have opposite signs"
        
        iterations = []
        root = None
        prev_c = None
        
        for i in range(self.max_iterations):
            fa = self.f(a)
            fb = self.f(b)
            c = (a * fb - b * fa) / (fb - fa)
            fc = self.f(c)
            
            # Calculate approximate error
            if prev_c is not None:
                error = abs((c - prev_c) / c) * 100
            else:
                error = float('inf')
            prev_c = c
            
            iterations.append({
                'Iteration': i + 1,
                'a': a,
                'b': b,
                'Root': c,
                'f(c)': fc,
                'Approx Error %': error
            })
            
            if abs(fc) < self.tolerance:
                root = c
                break
            
            if fa * fc < 0:
                b = c
            else:
                a = c
        
        df = pd.DataFrame(iterations)
        return df, root
    
    def fixed_point_iteration(self, x0, g_str):
        try:
            g_expr = sp.sympify(g_str)
            g = sp.lambdify(self.x, g_expr, 'numpy')
        except Exception as e:
            return pd.DataFrame(), f"Error parsing g(x): {e}"
        
        iterations = []
        root = None
        prev_x = x0
        
        for i in range(self.max_iterations):
            try:
                x_new = g(prev_x)
            except:
                return pd.DataFrame(), "Error evaluating g(x)"
            
            # Calculate approximate error
            if i > 0:
                error = abs((x_new - prev_x) / x_new) * 100
            else:
                error = float('inf')
            
            iterations.append({
                'Iteration': i + 1,
                'x_i': prev_x,
                'x_i+1': x_new,
                'g(x_i)': x_new,
                'Approx Error %': error
            })
            
            if abs(x_new - prev_x) < self.tolerance:
                root = x_new
                break
            
            prev_x = x_new
        
        df = pd.DataFrame(iterations)
        return df, root
    
    def newton_raphson_method(self, x0):
        if self.f is None or self.f_prime is None:
            return pd.DataFrame(), "Error in function definition"
        
        iterations = []
        root = None
        x_prev = x0
        
        for i in range(self.max_iterations):
            try:
                f_val = self.f(x_prev)
                f_prime_val = self.f_prime(x_prev)
                
                if abs(f_prime_val) < 1e-15:
                    return pd.DataFrame(), "Error: Derivative too close to zero"
                
                x_new = x_prev - f_val / f_prime_val
                
                # Calculate approximate error
                if i > 0:
                    error = abs((x_new - x_prev) / x_new) * 100
                else:
                    error = float('inf')
                
                iterations.append({
                    'Iteration': i + 1,
                    'x_i': x_prev,
                    'x_i+1': x_new,
                    'f(x_i)': f_val,
                    "f'(x_i)": f_prime_val,
                    'Approx Error %': error
                })
                
                if abs(x_new - x_prev) < self.tolerance:
                    root = x_new
                    break
                
                x_prev = x_new
                
            except Exception as e:
                return pd.DataFrame(), f"Error in iteration: {e}"
        
        df = pd.DataFrame(iterations)
        return df, root
    
    def secant_method(self, x0, x1):
        if self.f is None:
            return pd.DataFrame(), "Error in function definition"
        
        iterations = []
        root = None
        x_prev2 = x0
        x_prev1 = x1
        
        iterations.append({
            'Iteration': 1,
            'x_i-1': x_prev2,
            'x_i': x_prev1,
            'x_i+1': '-',
            'f(x_i-1)': self.f(x_prev2),
            'f(x_i)': self.f(x_prev1),
            'Approx Error %': '-'
        })
        
        for i in range(1, self.max_iterations):
            try:
                f_prev2 = self.f(x_prev2)
                f_prev1 = self.f(x_prev1)
                
                if abs(f_prev1 - f_prev2) < 1e-15:
                    return pd.DataFrame(), "Error: Division by zero in secant method"
                
                x_new = x_prev1 - f_prev1 * (x_prev1 - x_prev2) / (f_prev1 - f_prev2)
                
                # Calculate approximate error
                error = abs((x_new - x_prev1) / x_new) * 100
                
                iterations.append({
                    'Iteration': i + 1,
                    'x_i-1': x_prev1,
                    'x_i': x_new,
                    'x_i+1': '-',
                    'f(x_i-1)': f_prev1,
                    'f(x_i)': self.f(x_new),
                    'Approx Error %': error
                })
                
                if abs(x_new - x_prev1) < self.tolerance:
                    root = x_new
                    break
                
                x_prev2 = x_prev1
                x_prev1 = x_new
                
            except Exception as e:
                return pd.DataFrame(), f"Error in iteration: {e}"
        
        df = pd.DataFrame(iterations)
        return df, root

def plot_function(f, root=None, interval=None):
    if interval is None:
        interval = [-10, 10]
    
    x_vals = np.linspace(interval[0], interval[1], 1000)
    try:
        y_vals = f(x_vals)
    except:
        return None
    
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(x_vals, y_vals, 'b-', linewidth=2, label='f(x)')
    ax.axhline(y=0, color='k', linestyle='-', alpha=0.3)
    ax.axvline(x=0, color='k', linestyle='-', alpha=0.3)
    ax.grid(True, alpha=0.3)
    
    if root is not None:
        ax.plot(root, f(root), 'ro', markersize=8, label=f'Root: {root:.6f}')
    
    ax.set_xlabel('x')
    ax.set_ylabel('f(x)')
    ax.set_title('Function Plot')
    ax.legend()
    
    return fig

def main():
    st.markdown('<h1 class="main-header">🔍 Numerical Root Finding Methods</h1>', unsafe_allow_html=True)
    
    # Sidebar for input parameters
    st.sidebar.header("Input Parameters")
    
    equation = st.sidebar.text_input(
        "Enter equation f(x) = 0:",
        value="x**3 - 2*x - 5",
        help="Examples: x**2 - 4, exp(x) - 2, sin(x) - 0.5"
    )
    
    tolerance = st.sidebar.number_input(
        "Tolerance:",
        value=1e-6,
        format="%.0e",
        help="Desired accuracy for the root"
    )
    
    max_iter = st.sidebar.number_input(
        "Maximum iterations:",
        min_value=1,
        max_value=1000,
        value=100
    )
    
    # Initialize root finder
    rf = RootFinder(equation, tolerance, max_iter)
    
    if rf.f is None:
        st.error("Please enter a valid equation.")
        return
    
    # Method selection
    method = st.sidebar.selectbox(
        "Select Method:",
        ["All Methods", "Bisection", "False Position", "Fixed Point", "Newton-Raphson", "Secant"]
    )
    
    # Display function information
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Function Information")
        st.latex(f"f(x) = {sp.latex(rf.f_expr)}")
        
        if rf.f_prime is not None:
            st.latex(f"f'(x) = {sp.latex(sp.diff(rf.f_expr, rf.x))}")
    
    with col2:
        # Plot the function
        fig = plot_function(rf.f)
        if fig:
            st.pyplot(fig)
    
    # Method-specific inputs and results
    if method in ["All Methods", "Bisection"]:
        st.markdown('<div class="method-section">', unsafe_allow_html=True)
        st.subheader("Bisection Method")
        
        col1, col2 = st.columns(2)
        with col1:
            a_bisect = st.number_input("Lower bound (a):", value=-2.0, key="a_bisect")
        with col2:
            b_bisect = st.number_input("Upper bound (b):", value=3.0, key="b_bisect")
        
        if st.button("Run Bisection Method", key="bisect_btn"):
            df, root = rf.bisection_method(a_bisect, b_bisect)
            
            if isinstance(df, pd.DataFrame) and not df.empty:
                st.success(f"Root found: {root:.8f}")
                st.dataframe(df.style.format({
                    'a': '{:.6f}',
                    'b': '{:.6f}',
                    'Root': '{:.8f}',
                    'f(c)': '{:.2e}',
                    'Approx Error %': '{:.6f}'
                }))
            else:
                st.error(str(root))
        st.markdown('</div>', unsafe_allow_html=True)
    
    if method in ["All Methods", "False Position"]:
        st.markdown('<div class="method-section">', unsafe_allow_html=True)
        st.subheader("False Position Method")
        
        col1, col2 = st.columns(2)
        with col1:
            a_false = st.number_input("Lower bound (a):", value=-2.0, key="a_false")
        with col2:
            b_false = st.number_input("Upper bound (b):", value=3.0, key="b_false")
        
        if st.button("Run False Position Method", key="false_btn"):
            df, root = rf.false_position_method(a_false, b_false)
            
            if isinstance(df, pd.DataFrame) and not df.empty:
                st.success(f"Root found: {root:.8f}")
                st.dataframe(df.style.format({
                    'a': '{:.6f}',
                    'b': '{:.6f}',
                    'Root': '{:.8f}',
                    'f(c)': '{:.2e}',
                    'Approx Error %': '{:.6f}'
                }))
            else:
                st.error(str(root))
        st.markdown('</div>', unsafe_allow_html=True)
    
    if method in ["All Methods", "Fixed Point"]:
        st.markdown('<div class="method-section">', unsafe_allow_html=True)
        st.subheader("Fixed Point Iteration")
        
        col1, col2 = st.columns(2)
        with col1:
            x0_fixed = st.number_input("Initial guess (x₀):", value=2.0, key="x0_fixed")
        with col2:
            g_function = st.text_input("g(x) for x = g(x):", value="(2*x + 5)**(1/3)", key="g_func")
        
        if st.button("Run Fixed Point Iteration", key="fixed_btn"):
            df, root = rf.fixed_point_iteration(x0_fixed, g_function)
            
            if isinstance(df, pd.DataFrame) and not df.empty:
                st.success(f"Root found: {root:.8f}")
                st.dataframe(df.style.format({
                    'x_i': '{:.8f}',
                    'x_i+1': '{:.8f}',
                    'g(x_i)': '{:.8f}',
                    'Approx Error %': '{:.6f}'
                }))
            else:
                st.error(str(root))
        st.markdown('</div>', unsafe_allow_html=True)
    
    if method in ["All Methods", "Newton-Raphson"]:
        st.markdown('<div class="method-section">', unsafe_allow_html=True)
        st.subheader("Newton-Raphson Method")
        
        x0_newton = st.number_input("Initial guess (x₀):", value=2.0, key="x0_newton")
        
        if st.button("Run Newton-Raphson Method", key="newton_btn"):
            df, root = rf.newton_raphson_method(x0_newton)
            
            if isinstance(df, pd.DataFrame) and not df.empty:
                st.success(f"Root found: {root:.8f}")
                st.dataframe(df.style.format({
                    'x_i': '{:.8f}',
                    'x_i+1': '{:.8f}',
                    'f(x_i)': '{:.2e}',
                    "f'(x_i)": '{:.2e}',
                    'Approx Error %': '{:.6f}'
                }))
            else:
                st.error(str(root))
        st.markdown('</div>', unsafe_allow_html=True)
    
    if method in ["All Methods", "Secant"]:
        st.markdown('<div class="method-section">', unsafe_allow_html=True)
        st.subheader("Secant Method")
        
        col1, col2 = st.columns(2)
        with col1:
            x0_secant = st.number_input("First initial guess (x₀):", value=2.0, key="x0_secant")
        with col2:
            x1_secant = st.number_input("Second initial guess (x₁):", value=3.0, key="x1_secant")
        
        if st.button("Run Secant Method", key="secant_btn"):
            df, root = rf.secant_method(x0_secant, x1_secant)
            
            if isinstance(df, pd.DataFrame) and not df.empty:
                st.success(f"Root found: {root:.8f}")
                st.dataframe(df.style.format({
                    'x_i-1': '{:.8f}',
                    'x_i': '{:.8f}',
                    'f(x_i-1)': '{:.2e}',
                    'f(x_i)': '{:.2e}',
                    'Approx Error %': '{:.6f}'
                }))
            else:
                st.error(str(root))
        st.markdown('</div>', unsafe_allow_html=True)
    
    # Method comparison
    if method == "All Methods":
        st.markdown("---")
        st.subheader("Method Comparison")
        
        # Common initial values for comparison
        comparison_params = {
            'bisection': {'a': -2.0, 'b': 3.0},
            'false_position': {'a': -2.0, 'b': 3.0},
            'fixed_point': {'x0': 2.0, 'g': '(2*x + 5)**(1/3)'},
            'newton': {'x0': 2.0},
            'secant': {'x0': 2.0, 'x1': 3.0}
        }
        
        if st.button("Compare All Methods"):
            results = []
            
            # Bisection
            df_bisect, root_bisect = rf.bisection_method(**comparison_params['bisection'])
            if isinstance(df_bisect, pd.DataFrame) and not df_bisect.empty:
                results.append({
                    'Method': 'Bisection',
                    'Root': root_bisect,
                    'Iterations': len(df_bisect),
                    'Final Error %': df_bisect.iloc[-1]['Approx Error %']
                })
            
            # False Position
            df_false, root_false = rf.false_position_method(**comparison_params['false_position'])
            if isinstance(df_false, pd.DataFrame) and not df_false.empty:
                results.append({
                    'Method': 'False Position',
                    'Root': root_false,
                    'Iterations': len(df_false),
                    'Final Error %': df_false.iloc[-1]['Approx Error %']
                })
            
            # Fixed Point
            df_fixed, root_fixed = rf.fixed_point_iteration(**comparison_params['fixed_point'])
            if isinstance(df_fixed, pd.DataFrame) and not df_fixed.empty:
                results.append({
                    'Method': 'Fixed Point',
                    'Root': root_fixed,
                    'Iterations': len(df_fixed),
                    'Final Error %': df_fixed.iloc[-1]['Approx Error %']
                })
            
            # Newton-Raphson
            df_newton, root_newton = rf.newton_raphson_method(**comparison_params['newton'])
            if isinstance(df_newton, pd.DataFrame) and not df_newton.empty:
                results.append({
                    'Method': 'Newton-Raphson',
                    'Root': root_newton,
                    'Iterations': len(df_newton),
                    'Final Error %': df_newton.iloc[-1]['Approx Error %']
                })
            
            # Secant
            df_secant, root_secant = rf.secant_method(**comparison_params['secant'])
            if isinstance(df_secant, pd.DataFrame) and not df_secant.empty:
                results.append({
                    'Method': 'Secant',
                    'Root': root_secant,
                    'Iterations': len(df_secant),
                    'Final Error %': df_secant.iloc[-1]['Approx Error %']
                })
            
            if results:
                comparison_df = pd.DataFrame(results)
                st.dataframe(comparison_df.style.format({
                    'Root': '{:.8f}',
                    'Final Error %': '{:.6f}'
                }))
            else:
                st.error("No methods converged with the given parameters.")

if __name__ == "__main__":
    main()