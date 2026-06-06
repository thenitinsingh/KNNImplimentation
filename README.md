# K-Nearest Neighbors (KNN) Classification on Iris Dataset

## Project Overview

This project demonstrates the implementation of the **K-Nearest Neighbors (KNN)** algorithm using the famous **Iris Dataset**.

KNN is one of the simplest and most intuitive machine learning algorithms used for both classification and regression tasks. It makes predictions based on the similarity between data points.

In this project, we:

* Understand the theory behind KNN.
* Solve a simple example manually.
* Implement KNN using Python and Scikit-Learn.
* Train and evaluate the model on the Iris Dataset.

---

# About the Iris Dataset

The Iris Dataset is a classic dataset in Machine Learning introduced by Ronald Fisher.

It contains measurements of iris flowers belonging to three species:

1. Iris Setosa
2. Iris Versicolor
3. Iris Virginica

### Features

| Feature      | Description          |
| ------------ | -------------------- |
| Sepal Length | Length of sepal (cm) |
| Sepal Width  | Width of sepal (cm)  |
| Petal Length | Length of petal (cm) |
| Petal Width  | Width of petal (cm)  |

### Target Classes

| Class      | Label |
| ---------- | ----- |
| Setosa     | 0     |
| Versicolor | 1     |
| Virginica  | 2     |

Total Samples: **150**

---

#  Theory of K-Nearest Neighbors (KNN)

## What is KNN?

K-Nearest Neighbors (KNN) is a **supervised machine learning algorithm** that classifies a new data point based on the majority class among its nearest neighbors.

Unlike many machine learning algorithms, KNN does not learn a mathematical model during training.

Instead, it:

1. Stores the training data.
2. Calculates the distance between a new point and all training points.
3. Finds the K closest neighbors.
4. Assigns the majority class among those neighbors.

Hence, KNN is called a **Lazy Learning Algorithm**.

---

## How KNN Works

### Step 1: Choose K

Select the number of nearest neighbors (K).

Example:

K = 3

---

### Step 2: Calculate Distance

Measure the distance between the new data point and every training sample.

Most commonly used:

### 1. Euclidean Distance

The most commonly used distance metric. It calculates the straight-line distance between two points.

\[
d(x,y)=\sqrt{\sum_{i=1}^{n}(x_i-y_i)^2}
\]

#### Example

For points:

A = (2, 3)

B = (5, 7)

\[
d(A,B)=\sqrt{(5-2)^2+(7-3)^2}
\]

\[
=\sqrt{9+16}
\]

\[
=5
\]

#### When to Use

- Continuous numerical data
- Features have similar scales
- Most common choice for classification problems
- Works well for datasets like Iris

---

### 2. Manhattan Distance

Also known as the **City Block Distance**. Instead of measuring the straight-line distance, it measures the distance traveled along horizontal and vertical paths.

\[
d(x,y)=\sum_{i=1}^{n}|x_i-y_i|
\]

#### Example

For points:

A = (2, 3)

B = (5, 7)

\[
d(A,B)=|5-2|+|7-3|
\]

\[
=3+4
\]

\[
=7
\]

#### When to Use

- Grid-like movement (such as city roads)
- Presence of outliers
- High-dimensional datasets
- When feature differences should contribute linearly

---

### 3. Minkowski Distance

Minkowski Distance is a generalized form of both Euclidean and Manhattan distances.

\[
d(x,y)=\left(\sum_{i=1}^{n}|x_i-y_i|^p\right)^{\frac{1}{p}}
\]

where:

- \(p\) is the order of the distance metric.
- \(p = 1\) gives Manhattan Distance.
- \(p = 2\) gives Euclidean Distance.

---

### Step 3: Find K Nearest Neighbors

Sort distances in ascending order and select the nearest K points.

---

### Step 4: Majority Voting

Assign the class that appears most frequently among the K neighbors.

---

#  Simple Example

Suppose we want to classify whether a fruit is an Apple or Orange based on weight.

### Training Data

| Weight (g) | Diameter (cm) | Fruit  |
|------------|---------------|--------|
| 120        | 6.0           | Apple  |
| 130        | 6.2           | Apple  |
| 140        | 6.5           | Apple  |
| 170        | 8.0           | Orange |
| 180        | 8.2           | Orange |
| 190        | 8.5           | Orange |

Now a new fruit weighs:

**150 grams**

Choose:

K = 3

---

### Distance Calculation

| Weight (g) | Diameter (cm) | Fruit  | Distance |
|------------|---------------|--------|----------|
| 140        | 6.5           | Apple  | 10.01    |
| 130        | 6.2           | Apple  | 20.02    |
| 170        | 8.0           | Orange | 20.02    |
| 120        | 6.0           | Apple  | 30.02    |
| 180        | 8.2           | Orange | 30.02    |
| 190        | 8.5           | Orange | 40.03    |


Nearest 3 neighbors:

| Weight (g) | Diameter (cm) | Fruit  |
|------------|---------------|--------|
| 140        | 6.5           | Apple  |
| 130        | 6.2           | Apple  |
| 170        | 8.0           | Orange |

Votes:

* Apple → 2
* Orange → 1

### Prediction

 Apple

Thus KNN classifies the fruit as an **Apple**.

---

# ⚙ Advantages of KNN

* Easy to understand
* Simple implementation
* No training phase
* Works well for small datasets
* Can model complex decision boundaries

---

#  Disadvantages of KNN

* Slow for large datasets
* Requires feature scaling
* Sensitive to noisy data
* Memory intensive
* Choosing the right K can be difficult

---

#  Choosing the Best Value of K - Elbow Curve

Different values of K can lead to different performance.

Example:

```python
scores = []
for k in range(1,40):
  knn = KNeighborsClassifier(n_neighbors=k,metric='euclidean')
  knn.fit(X,y)
  scores.append(knn.score(X,y))
print(scores, end=" ")
```

This helps identify the value of K that gives the highest accuracy.

---

# Project Structure

```text
KNN-Iris-Classification/
│
├── README.md
├── knn_iris.py
├── requirements.txt
└── iris_results.png
```

---

# Conclusion

K-Nearest Neighbors (KNN) is one of the simplest supervised learning algorithms. It classifies new observations based on the labels of nearby data points.

In this project:

* We learned the theory behind KNN.
* Understood distance-based classification through a simple example.
* Implemented KNN on the Iris Dataset.
* Evaluated the model using Accuracy, Confusion Matrix, and Classification Report.

The Iris Dataset demonstrates how KNN can effectively classify flowers based on their physical characteristics with very high accuracy.

## Requirements

Install the required dependencies using:

```bash
pip install -r requirements.txt
```

### requirements.txt

```txt
numpy>=1.24.0
pandas>=2.0.0
scikit-learn>=1.3.0
matplotlib>=3.7.0
seaborn>=0.12.0
```

---

## References

* Scikit-Learn Documentation
* Iris Dataset by Ronald Fisher
* Machine Learning by Tom M. Mitchell
