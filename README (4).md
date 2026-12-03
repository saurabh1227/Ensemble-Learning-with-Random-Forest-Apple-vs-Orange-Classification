# 🌲 Ensemble Learning with Random Forest: Apple vs Orange Classification

A beginner-friendly Jupyter Notebook that explains **Ensemble Learning** from scratch and shows, with code, how a **Random Forest** improves over a single **Decision Tree**. The notebook uses a small fruits dataset (Apple vs Orange) so every tree can be plotted and understood visually.

---

## 📑 Table of Contents
1. [What is Ensemble Learning?](#1-what-is-ensemble-learning)
2. [Decision Tree vs Random Forest](#2-decision-tree-vs-random-forest-classifier)
3. [Advantages of Ensemble Learning](#3-advantages-of-ensemble-learning)
4. [Role of `n_estimators` in Random Forest](#4-role-of-n_estimators-in-random-forest-classifier)
5. [Results](#5-results)
6. [Plots](#6-plots)
7. [Project Structure](#7-project-structure)
8. [How to Run](#8-how-to-run)
9. [Key Learnings](#9-key-learnings)

---

## 1. What is Ensemble Learning?

**Ensemble learning** combines multiple machine learning models (called *base learners* or *weak learners*) to produce a prediction that is **more accurate and more reliable** than any single model alone. Each model makes its own prediction, and the final answer is decided by **voting** (classification) or **averaging** (regression).

### Real-life example: Loan approval

Rahul applies for a ₹10,00,000 home renovation loan. Instead of trusting one rigid rulebook, the bank uses a committee of 3 models:

| Model | Focus | Observation | Vote |
|---|---|---|---|
| Model 1 | Credit history | Score 780, no missed payments | Approve (90%) |
| Model 2 | Income & debt | Only 3 months in the new job | Reject (60%) |
| Model 3 | Spending behaviour | Saves 35% of income, pays bills on time | Approve (85%) |

Model 2 alone would unfairly reject Rahul. The ensemble takes the **majority vote (2 vs 1)**, so the loan is **approved**.

### Types of ensemble techniques

| Technique | Idea |
|---|---|
| **Bagging** | Train many models in parallel on random samples of data, then vote (Random Forest is the most popular example). |
| **Boosting** | Train models one after another; each new model focuses on the mistakes of the previous one. |
| **Stacking** | Combine predictions of different models using another "meta" model. |
| **Random Forest** | Bagging applied specifically to Decision Trees, with extra randomness in features. |

> Bagging, Boosting and Stacking can be used with **any algorithm**, while Random Forest works **only with decision trees**.

---

## 2. Decision Tree vs Random Forest Classifier

| Feature | Decision Tree | Random Forest |
|---|---|---|
| Number of models | **1 tree** | **Many trees** (`n_estimators`) |
| Training data | Whole training set | Each tree gets a random **bootstrap sample** (sampling with replacement) |
| Final prediction | Output of one tree | **Majority vote** of all trees |
| Overfitting | High risk, especially with deep trees (e.g. depth 20) | Much lower risk, because errors of individual trees cancel out |
| Variance | High (a small data change can change the whole tree) | Low (averaged across trees) |
| Interpretability | Very easy, you can read one tree | Harder, you have to inspect many trees |
| Training speed | Fast | Slower (builds many trees) |
| Accuracy on unseen data | Good for simple data | Usually better and more stable |

### Intuition from this notebook

Three different single-split trees (stumps) gave different answers on the same fruit:

| Stump | Split | Accuracy | Prediction |
|---|---|---|---|
| Case 1 | `weight <= 138` | 80% | Apple |
| Case 2 | `weight <= 150.5` | 76% | Orange |
| Case 3 | `sphericity <= 0.796` | 83.3% | Apple |

Two trees say **Apple**, one says **Orange**, and the **majority wins**. That is exactly how a Random Forest works: instead of relying on one tree, we build many different trees and let them vote.

---

## 3. Advantages of Ensemble Learning

- ✅ **Reduces overfitting**: averaging many models smooths out the noise that a single deep tree memorises.
- ✅ **Higher accuracy**: combining several weak learners can become stronger than one strong learner.
- ✅ **More stable and robust**: a small change in the data does not flip the prediction.
- ✅ **Balances bias and variance**: bagging reduces variance, boosting reduces bias.
- ✅ **Handles complex patterns**: different models capture different parts of the data.
- ✅ **Works for classification and regression.**

---

## 4. Role of `n_estimators` in Random Forest Classifier

`n_estimators` is the **number of decision trees** in the forest.

```python
from sklearn.ensemble import RandomForestClassifier

model = RandomForestClassifier(
    n_estimators=5,        # number of trees in the forest
    criterion='entropy',   # split quality: 'gini' or 'entropy'
    max_depth=1,           # depth of each tree
    bootstrap=True,        # sample with replacement
    max_samples=36         # rows given to each tree
)
```

| Aspect | Effect of increasing `n_estimators` |
|---|---|
| Accuracy / stability | Improves at first, then flattens out after a point |
| Overfitting | Does **not** increase overfitting (more trees = more averaging) |
| Training time and memory | Grows roughly linearly with the number of trees |
| Randomness in result | Reduces, predictions become more consistent |

**In this notebook:** `n_estimators=5` builds 5 trees. Each tree sees a different random sample of the 45 training rows, so each one learns slightly different rules. All 5 trees are available through `model.estimators_` and are plotted individually using `plot_tree`.

> 💡 **Tip:** Try `n_estimators = 5, 10, 50, 100` and compare the test accuracy to see the effect yourself.

### Other important parameters

| Parameter | Meaning |
|---|---|
| `criterion` | `'gini'` or `'entropy'`, the measure used to choose the best split |
| `max_depth` | Maximum depth of each tree (controls overfitting) |
| `bootstrap` | `True` = sampling with replacement for every tree |
| `max_samples` | Number of samples drawn for each tree when `bootstrap=True` |

---

## 5. Results

**Dataset:** 60 fruits (Apple / Orange) with features `sphericity` and `weight`. Split: **45 train / 15 test** (`random_state=10`). Training class balance: Apple 24, Orange 21.

| Model | Test Accuracy |
|---|---|
| Decision Tree (`criterion='entropy'`, full depth) | **93.3%** |
| Decision Tree (`max_depth=1`, a single stump) | **80.0%** |
| Random Forest (`n_estimators=5`, `max_depth=1`, `max_samples=36`) | **86.7%** |

Accuracy of each individual tree inside the forest:

| Tree | Accuracy |
|---|---|
| Tree 1 | 80.0% |
| Tree 2 | 73.3% |
| Tree 3 | 80.0% |
| Tree 4 | 100.0% |
| Tree 5 | 73.3% |

**Observation:** every tree in the forest is only a depth-1 stump (individual accuracy between 73% and 100%), yet the **forest as a whole (86.7%) beats a single depth-1 tree (80%)**. This shows how combining weak learners gives a stronger model. The test set is small (15 samples), so these numbers should be treated as a demonstration and not as a benchmark.

---

## 6. Plots

> Replace the image paths below with your own files after uploading them to the `images/` folder.

**Confusion matrix (Decision Tree, depth 1)**

![Confusion Matrix](images/confusion_matrix.png)

**Individual trees inside the Random Forest**

| Tree 1 | Tree 2 | Tree 3 |
|---|---|---|
| ![Tree 1](images/tree_1.png) | ![Tree 2](images/tree_2.png) | ![Tree 3](images/tree_3.png) |

| Tree 4 | Tree 5 |
|---|---|
| ![Tree 4](images/tree_4.png) | ![Tree 5](images/tree_5.png) |

Each tree looks different because it was trained on a different random sample.

---

## 7. Project Structure

```
ensemble-learning-repo/
│
├── ENSEMBLE_LEARNING_.ipynb   # Main notebook (code + explanations)
├── fruits.csv                 # Dataset (sphericity, weight, label)
├── images/                    # Saved plots used in this README
│   ├── confusion_matrix.png
│   └── tree_1.png ... tree_5.png
├── requirements.txt           # Python dependencies
└── README.md
```

---

## 8. How to Run

```bash
# 1. Clone the repository
git clone https://github.com/<your-username>/<your-repo-name>.git
cd <your-repo-name>

# 2. Install dependencies
pip install -r requirements.txt

# 3. Launch the notebook
jupyter notebook ENSEMBLE_LEARNING_.ipynb
```

⚠️ **Important:** the notebook reads the dataset using a local Windows path. Before running, change this line to point to the CSV in the repo:

```python
# Old
df = pd.read_csv('C:\\Users\\home\\Downloads\\fruits.csv')

# New
df = pd.read_csv('fruits.csv')
```

---

## 9. Key Learnings

- A single decision tree is easy to understand but can **overfit**.
- A Random Forest builds **many different trees** on random samples and takes a **majority vote**.
- `n_estimators` controls how many trees vote; more trees give a more stable result.
- Even very weak trees (depth 1) can form a strong model when combined.

---

## 🛠️ Tech Stack

Python · NumPy · Pandas · Matplotlib · Seaborn · Scikit-learn · Jupyter Notebook

## 👤 Author

**Saurabh Singh**, Founder & Lead Trainer at Dataloves

⭐ If you found this helpful, please star the repository!
