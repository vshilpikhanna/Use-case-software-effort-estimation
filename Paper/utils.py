import matplotlib.pyplot as plt
import numpy as np

def performance_plot(real_predict,model_predict,file_name):
    # 1. Create a figure
    plt.figure(figsize=(10, 6))

    # 2. Plot Real Data (Blue line)
    # We use .values to ensure we just plot the numbers without index issues
    plt.plot(real_predict, label='Dataset Effort', color='blue', marker='o', alpha=0.7)

    # 3. Plot Predicted Data (Red dashed line)
    plt.plot(model_predict, label='Predicted Effort', color='red', linestyle='--', marker='x')

    # 4. Add formatting
    plt.title("Model Performance: Dataset vs Predicted Effort", fontweight='bold')
    plt.xlabel("Index", fontweight='bold')
    plt.ylabel("Effort", fontweight='bold')
    plt.xticks(range(0, len(real_predict) + 1, 2))
    plt.legend()
    # plt.grid(True, alpha=0.3)

    plt.savefig(file_name+".svg", dpi=600, bbox_inches='tight')
    
def scatter_plot(real_predict,model_predict,file_name):
    real_flat = np.array(real_predict).flatten()
    pred_flat = np.array(model_predict).flatten()

    # 2. Fit Line: Dataset Effort (Y) vs Predicted Effort (X)
    # matching your labels: X=Predicted, Y=Real
    slope, intercept = np.polyfit(pred_flat, real_flat, 1)

    print(f"Line Equation: y = {slope:.2f}x + {intercept:.2f}")

    plt.figure(figsize=(10, 6))
    # 2. Generate points for the line
    line_values = slope * pred_flat + intercept
    plt.scatter(pred_flat, real_flat, label='Data')
    sorted_idx = np.argsort(pred_flat)
    plt.plot(pred_flat[sorted_idx], line_values[sorted_idx], label='Best Fit')
    plt.legend()
    plt.xlabel("Predicted Effort", fontweight='bold')
    plt.ylabel("Dataset Effort", fontweight='bold')
    plt.savefig(file_name+".svg", dpi=600, bbox_inches='tight')
    
def cluster_plot(y,file_name):
    x = ["A" ,"B" ,"C" ,"D" ,"E"]

    plt.bar(x, y, linewidth=3, width=0.5)

    plt.xlabel("PF Cluster", fontweight='bold')
    plt.ylabel("Number of Projects", fontweight='bold')

    plt.yticks(range(1, max(y) + 1, 1))
    plt.savefig(file_name+".svg", dpi=600, bbox_inches='tight')