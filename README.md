# K-Nearest Neighbors (KNN) Classification on Iris Dataset

## Project Overview

This project demonstrates the implementation of the **K-Nearest Neighbors (KNN)** algorithm using the famous **Iris Dataset**.

KNN is one of the simplest and most intuitive machine learning algorithms used for classification and regression tasks. It makes predictions based on the similarity between data points.

In this project, we:

* Understand the theory behind KNN.
* Explore the distance metrics used by KNN.
* Solve a simple example manually.
* Implement KNN using Python and Scikit-Learn.
* Train and evaluate the model on the Iris Dataset.

---

# About the Iris Dataset

The Iris Dataset is one of the most popular datasets in Machine Learning, introduced by Ronald Fisher.

It contains measurements of iris flowers belonging to three species:

1. Iris Setosa
2. Iris Versicolor
3. Iris Virginica

## Features

| Feature      | Description          |
| ------------ | -------------------- |
| Sepal Length | Length of sepal (cm) |
| Sepal Width  | Width of sepal (cm)  |
| Petal Length | Length of petal (cm) |
| Petal Width  | Width of petal (cm)  |

## Target Classes

| Class      | Label |
| ---------- | ----- |
| Setosa     | 0     |
| Versicolor | 1     |
| Virginica  | 2     |

**Total Samples:** 150

---

# Theory of K-Nearest Neighbors (KNN)

## What is KNN?

K-Nearest Neighbors (KNN) is a supervised machine learning algorithm that classifies a new data point based on the majority class among its nearest neighbors.

Unlike many machine learning algorithms, KNN does not build a mathematical model during training. Instead, it stores the training data and performs computations only when a prediction is required. Because of this behavior, KNN is known as a **Lazy Learning Algorithm**.

## How KNN Works

### Step 1: Choose K

Select the number of nearest neighbors to consider.

Example:

```text
K = 3
```

### Step 2: Calculate Distance

Measure the distance between the new data point and every training sample.

The three most commonly used distance metrics are:

## 1. Euclidean Distance

Euclidean Distance calculates the straight-line distance between two points.

<p align="center">
  <img src="https://latex.codecogs.com/svg.image?d(x,y)=\sqrt{\sum_{i=1}^{n}(x_i-y_i)^2}" />
</p>

### Example

For points:

A = (2,3)

B = (5,7)

<p align="center">
  <img src="https://latex.codecogs.com/svg.image?d(A,B)=\sqrt{(5-2)^2+(7-3)^2}=\sqrt{9+16}=5" />
</p>

### When to Use

* Continuous numerical data
* Features have similar scales
* General-purpose classification problems
* Datasets like Iris

## 2. Manhattan Distance

Manhattan Distance (also known as City Block Distance) measures the distance travelled along horizontal and vertical paths.

<p align="center">
  <img src="https://latex.codecogs.com/svg.image?d(x,y)=\sum_{i=1}^{n}|x_i-y_i|" />
</p>

### Example

For points:

A = (2,3)

B = (5,7)

<p align="center">
  <img src="https://latex.codecogs.com/svg.image?d(A,B)=|5-2|+|7-3|=3+4=7" />
</p>

### When to Use

* Grid-like movement (such as city roads)
* Presence of outliers
* High-dimensional datasets
* When feature differences should contribute linearly

## 3. Minkowski Distance

Minkowski Distance is a generalized form of both Euclidean and Manhattan distances.

<p align="center">
  <img src="https://latex.codecogs.com/svg.image?d(x,y)=\left(\sum_{i=1}^{n}|x_i-y_i|^p\right)^{\frac{1}{p}}" />
</p>

### When to Use

* When experimenting with different distance metrics
* Advanced KNN tuning
* Research and optimization tasks

### Relationship Between Distance Metrics

| Metric             | Value of p |
| ------------------ | ---------- |
| Manhattan Distance | 1          |
| Euclidean Distance | 2          |
| Minkowski Distance | p ≥ 1      |

### Step 3: Find K Nearest Neighbors

Sort all distances in ascending order and select the K nearest points.

### Step 4: Majority Voting

Assign the class that appears most frequently among the K nearest neighbors.

# Simple Example

Suppose we want to classify whether a fruit is an **Apple** or an **Orange** based on two features:

* Weight (grams)
* Diameter (cm)

## Training Data

| Weight (g) | Diameter (cm) | Fruit  |
| ---------- | ------------- | ------ |
| 120        | 6.0           | Apple  |
| 130        | 6.2           | Apple  |
| 140        | 6.5           | Apple  |
| 170        | 8.0           | Orange |
| 180        | 8.2           | Orange |
| 190        | 8.5           | Orange |

A new fruit has:

* Weight = 150 g
* Diameter = 7.0 cm

Let:

```text
K = 3
```

## Distance Calculation

| Weight (g) | Diameter (cm) | Fruit  | Distance |
| ---------- | ------------- | ------ | -------- |
| 140        | 6.5           | Apple  | 10.01    |
| 130        | 6.2           | Apple  | 20.02    |
| 170        | 8.0           | Orange | 20.02    |
| 120        | 6.0           | Apple  | 30.02    |
| 180        | 8.2           | Orange | 30.02    |
| 190        | 8.5           | Orange | 40.03    |

## Nearest 3 Neighbors

| Weight (g) | Diameter (cm) | Fruit  |
| ---------- | ------------- | ------ |
| 140        | 6.5           | Apple  |
| 130        | 6.2           | Apple  |
| 170        | 8.0           | Orange |

## Voting

* Apple → 2 votes
* Orange → 1 vote

## Prediction

**Apple**

Since the majority of the nearest neighbors belong to the Apple class, KNN predicts that the new fruit is an Apple.

---

# Advantages of KNN

* Easy to understand
* Simple to implement
* No training phase
* Works well on small datasets
* Can model complex decision boundaries

# Disadvantages of KNN

* Slow for large datasets
* Requires feature scaling
* Sensitive to noisy data
* Memory intensive
* Choosing the optimal value of K can be difficult

# Choosing the Optimal Value of K

Different values of K can produce different results.

```python
scores = []

for k in range(1, 40):
    knn = KNeighborsClassifier(
        n_neighbors=k,
        metric='euclidean'
    )

    knn.fit(X, y)
    scores.append(knn.score(X, y))

print(scores)
```

This helps identify the value of K that provides the best performance.

# Project Structure

```text
KNN-Iris-Classification/
│
├── README.md
├── knn_iris.py
├── requirements.txt
└── iris_results.png
```

# Conclusion

K-Nearest Neighbors (KNN) is one of the simplest supervised learning algorithms. It classifies new observations based on the labels of nearby data points.

In this project:

* We learned the theory behind KNN.
* Explored common distance metrics.
* Understood distance-based classification through a simple example.
* Implemented KNN on the Iris Dataset.
* Evaluated the model using standard classification metrics.

The Iris Dataset demonstrates how KNN can effectively classify flowers based on their physical characteristics with very high accuracy.

# Requirements

Install the required dependencies using:

```bash
pip install -r requirements.txt
```

#### References:

* Scikit-Learn Documentation
* Iris Dataset by Ronald Fisher
* Machine Learning by Tom M. Mitchell
