import pandas as pd

df = pd.read_csv("train.csv")

print(df.head())
import pandas as pd

# Load the dataset
df = pd.read_csv("train.csv")

# Display the first 5 rows
print(df.head())

# Display dataset information
print(df.info())

# Check missing values
print(df.isnull().sum())
# Fill missing values
df['Age'].fillna(df['Age'].median(), inplace=True)
df['Embarked'].fillna(df['Embarked'].mode()[0], inplace=True)

# Drop Cabin column
df.drop('Cabin', axis=1, inplace=True)

# Check missing values again
print(df.isnull().sum())
# Remove columns that are not needed
df.drop(['PassengerId', 'Name', 'Ticket'], axis=1, inplace=True)

# Display the first 5 rows
print(df.head())
from sklearn.preprocessing import LabelEncoder

# Create LabelEncoder object
le = LabelEncoder()

# Convert text columns to numbers
df['Sex'] = le.fit_transform(df['Sex'])
df['Embarked'] = le.fit_transform(df['Embarked'])

# Display the first 5 rows
print(df.head())
# Select features (X) and target (y)
X = df.drop('Survived', axis=1)
y = df['Survived']

print(X.head())
print(y.head())
from sklearn.model_selection import train_test_split

# Split the dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("Training data:", X_train.shape)
print("Testing data:", X_test.shape)
from sklearn.linear_model import LogisticRegression

# Create the model
model = LogisticRegression(max_iter=1000)

# Train the model
model.fit(X_train, y_train)

print("Model trained successfully!")
# Predict the test data
y_pred = model.predict(X_test)

print(y_pred)
from sklearn.metrics import accuracy_score

accuracy = accuracy_score(y_test, y_pred)

print("Accuracy:", accuracy)
from sklearn.metrics import confusion_matrix

cm = confusion_matrix(y_test, y_pred)

print("Confusion Matrix:")
print(cm)
from sklearn.metrics import classification_report

print("Classification Report:")
print(classification_report(y_test, y_pred))
import matplotlib.pyplot as plt
# Survival Count Chart
df['Survived'].value_counts().plot(kind='bar')

plt.title("Survival Count")
plt.xlabel("Survived")
plt.ylabel("Passengers")

plt.show()
# Gender vs Survival Chart
import pandas as pd

pd.crosstab(df['Sex'], df['Survived']).plot(kind='bar')

plt.title("Gender vs Survival")
plt.xlabel("Sex (0 = Female, 1 = Male)")
plt.ylabel("Passengers")

plt.show()