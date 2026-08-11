import numpy as np
# Part 1 — Understand the Array
# 1
Array=np.array([
     [0.82, 0.78, 0.80],
    [0.91, 0.88, 0.90],
    [0.76, 0.81, 0.79],
    [0.88, 0.84, 0.86],
    [0.69, 0.72, 0.70]
])
print(Array.shape)#(5,3) 5 Rows(Eperiments) and 3 Columns
print(Array.ndim)#2D
print(Array.size)#3x5=15
print(Array.dtype)#Float
# 2
ArrayInPercentage=Array*100
print(ArrayInPercentage)
# Part 2 — Select & Reshape
3
print("E2 Recall:",Array[1, 2])
print("Accuracy:",Array[:, 0])
print("First 3 experiments - Accuracy & Precision:",Array[:3, :2])
# 4
ArrayAfter = np.arange(24)
print("Original:")
print(ArrayAfter)
print("Shape:", ArrayAfter.shape)#(24,)
Reshaped = ArrayAfter.reshape(4, 6)
print("Reshaped:")
print(Reshaped)
print("Shape:", Reshaped.shape)#(4, 6)
Array2=Reshaped.ravel()
print(Array2)
print("Shape:", Array2.shape)# (24,)
# Part 3 — Analyze the Results
# 5
print("Overall mean:", np.mean(Array))
MetricMeans = np.mean(Array, axis=0)
print("Mean of each metric:")
print(MetricMeans)
ExprMeans = np.mean(Array, axis=1)
print("Mean score of each experiment:")
print(ExprMeans)
# 6
print("Standard deviation:", np.std(Array))
print("Variance:", np.var(Array))
# Part 4 — Filter & Extend the Dataset
# 7
filtered = Array[
    (Array[:, 0] >= 0.80) &
    (Array[:, 2] >= 0.80)
]
print("Filtered array:",filtered)
print("Shape:", filtered.shape)
print("Number of columns:", filtered.shape[1])
# 8
new_experiment = np.array([[0.85, 0.83, 0.87]])
results = np.vstack((Array, new_experiment))
print("Shape:", results.shape)
# 9
f1 = np.zeros((results.shape[0], 1))
results = np.hstack((results, f1))
print("Final results:")
print(results)

