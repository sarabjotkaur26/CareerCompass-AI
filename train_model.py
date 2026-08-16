import os
import warnings

warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score


# ==========================================================
# CAREERCOMPASS AI
# COMPLETE MODEL TRAINING
# ==========================================================

BASE_DIR = os.path.dirname(
    os.path.abspath(__file__)
)

DATASET_NAME = "career_dataset.csv"

DATASET_PATH = os.path.join(
    BASE_DIR,
    DATASET_NAME
)

MODEL_PATH = os.path.join(
    BASE_DIR,
    "career_prediction_model.joblib"
)

INFO_PATH = os.path.join(
    BASE_DIR,
    "model_info.joblib"
)


print()
print("=" * 60)
print("              CAREERCOMPASS AI")
print("              MODEL TRAINING")
print("=" * 60)
print()


# ==========================================================
# 1. CHECK DATASET
# ==========================================================

if not os.path.exists(DATASET_PATH):

    print("ERROR: career_dataset.csv was not found.")
    print()
    print("Put your CSV file here:")
    print(DATASET_PATH)
    print()

    print("Files currently in project folder:")

    for item in os.listdir(BASE_DIR):
        print(" -", item)

    input("\nPress Enter to close...")
    raise SystemExit


print("Dataset found:")
print(DATASET_PATH)
print()


# ==========================================================
# 2. LOAD DATASET
# ==========================================================

try:

    df = pd.read_csv(
        DATASET_PATH
    )

except Exception as error:

    print("ERROR while reading dataset:")
    print(error)

    input("\nPress Enter to close...")
    raise SystemExit


print("Dataset loaded successfully.")
print(
    "Rows:",
    df.shape[0]
)

print(
    "Columns:",
    df.shape[1]
)

print()


# ==========================================================
# 3. CLEAN COLUMN NAMES
# ==========================================================

df.columns = (
    df.columns
    .astype(str)
    .str.strip()
)


print("Columns detected:")

for column in df.columns:

    print(
        " -",
        column
    )

print()


# ==========================================================
# 4. FIND TARGET COLUMN
# ==========================================================

target_column = None

for column in df.columns:

    normalized = (
        str(column)
        .strip()
        .lower()
        .replace(" ", "_")
    )

    if normalized in [
        "career",
        "career_path",
        "recommended_career"
    ]:

        target_column = column
        break


if target_column is None:

    print("=" * 60)
    print("ERROR: CAREER COLUMN NOT FOUND")
    print("=" * 60)

    print()
    print("Your dataset must contain a column named:")
    print("Career")
    print()

    print("Current columns:")

    for column in df.columns:

        print(
            " -",
            column
        )

    input("\nPress Enter to close...")
    raise SystemExit


print(
    "Target column:",
    target_column
)

print()


# ==========================================================
# 5. REMOVE COMPLETELY EMPTY COLUMNS
# ==========================================================

empty_columns = []

for column in df.columns:

    if df[column].isna().all():

        empty_columns.append(
            column
        )


if empty_columns:

    print("Removing empty columns:")

    for column in empty_columns:

        print(
            " -",
            column
        )

    df = df.drop(
        columns=empty_columns
    )

    print()


# ==========================================================
# 6. REMOVE DUPLICATES
# ==========================================================

before = len(df)

df = df.drop_duplicates()

removed = before - len(df)

print(
    "Duplicate rows removed:",
    removed
)

print()


# ==========================================================
# 7. CLEAN TARGET
# ==========================================================

df[target_column] = (
    df[target_column]
    .astype(str)
    .str.strip()
)


# Remove invalid target rows
df = df[
    (df[target_column] != "") &
    (df[target_column].str.lower() != "nan") &
    (df[target_column].str.lower() != "none")
]


# ==========================================================
# 8. CHECK TARGET
# ==========================================================

if len(df) == 0:

    print("ERROR: No valid Career values found.")

    input("\nPress Enter to close...")
    raise SystemExit


career_counts = (
    df[target_column]
    .value_counts()
)


print("Career categories:")

for career, count in career_counts.items():

    print(
        f" - {career}: {count}"
    )

print()


# ==========================================================
# 9. FEATURES AND TARGET
# ==========================================================

X = df.drop(
    columns=[target_column]
)

y = df[target_column]


# ==========================================================
# 10. REMOVE CONSTANT FEATURES
# ==========================================================

constant_columns = []

for column in X.columns:

    if X[column].nunique(
        dropna=False
    ) <= 1:

        constant_columns.append(
            column
        )


if constant_columns:

    print("Removing constant columns:")

    for column in constant_columns:

        print(
            " -",
            column
        )

    X = X.drop(
        columns=constant_columns
    )

    print()


# ==========================================================
# 11. DETECT DATA TYPES
# ==========================================================

numeric_features = []

categorical_features = []


for column in X.columns:

    if pd.api.types.is_numeric_dtype(
        X[column]
    ):

        numeric_features.append(
            column
        )

    else:

        categorical_features.append(
            column
        )


print("=" * 60)
print("NUMERIC FEATURES")
print("=" * 60)

for column in numeric_features:

    print(
        " -",
        column
    )

print()


print("=" * 60)
print("CATEGORICAL FEATURES")
print("=" * 60)

for column in categorical_features:

    print(
        " -",
        column
    )

print()


# ==========================================================
# 12. NUMERIC PIPELINE
# ==========================================================

numeric_pipeline = Pipeline(
    steps=[

        (
            "imputer",
            SimpleImputer(
                strategy="median"
            )
        ),

        (
            "scaler",
            StandardScaler()
        )
    ]
)


# ==========================================================
# 13. CATEGORICAL PIPELINE
# ==========================================================

categorical_pipeline = Pipeline(
    steps=[

        (
            "imputer",
            SimpleImputer(
                strategy="most_frequent"
            )
        ),

        (
            "encoder",
            OneHotEncoder(
                handle_unknown="ignore",
                sparse_output=False
            )
        )
    ]
)


# ==========================================================
# 14. COLUMN TRANSFORMER
# ==========================================================

transformers = []


if numeric_features:

    transformers.append(
        (
            "numeric",
            numeric_pipeline,
            numeric_features
        )
    )


if categorical_features:

    transformers.append(
        (
            "categorical",
            categorical_pipeline,
            categorical_features
        )
    )


if not transformers:

    print("ERROR: No usable features found.")

    input("\nPress Enter to close...")
    raise SystemExit


preprocessor = ColumnTransformer(
    transformers=transformers,
    remainder="drop"
)


# ==========================================================
# 15. RANDOM FOREST
# ==========================================================

classifier = RandomForestClassifier(

    n_estimators=300,

    random_state=42,

    class_weight="balanced",

    n_jobs=-1
)


# ==========================================================
# 16. COMPLETE PIPELINE
# ==========================================================

model = Pipeline(
    steps=[

        (
            "preprocessor",
            preprocessor
        ),

        (
            "classifier",
            classifier
        )
    ]
)


# ==========================================================
# 17. TRAIN TEST SPLIT
# ==========================================================

print("=" * 60)
print("TRAIN / TEST SPLIT")
print("=" * 60)
print()


try:

    X_train, X_test, y_train, y_test = train_test_split(

        X,
        y,

        test_size=0.20,

        random_state=42,

        stratify=y
    )

except ValueError:

    print(
        "Warning: stratified split was not possible."
    )

    print(
        "Using normal split instead."
    )

    print()

    X_train, X_test, y_train, y_test = train_test_split(

        X,
        y,

        test_size=0.20,

        random_state=42
    )


print(
    "Training records:",
    len(X_train)
)

print(
    "Testing records:",
    len(X_test)
)

print()


# ==========================================================
# 18. TRAIN
# ==========================================================

print("=" * 60)
print("TRAINING RANDOM FOREST")
print("=" * 60)
print()


try:

    model.fit(
        X_train,
        y_train
    )

except Exception as error:

    print("MODEL TRAINING ERROR:")
    print(error)

    input("\nPress Enter to close...")
    raise SystemExit


print(
    "Model trained successfully!"
)

print()


# ==========================================================
# 19. TEST
# ==========================================================

try:

    predictions = model.predict(
        X_test
    )

    accuracy = accuracy_score(
        y_test,
        predictions
    )

except Exception as error:

    print("MODEL TESTING ERROR:")
    print(error)

    input("\nPress Enter to close...")
    raise SystemExit


print("=" * 60)
print("MODEL PERFORMANCE")
print("=" * 60)
print()

print(
    "Accuracy:",
    round(
        accuracy * 100,
        2
    ),
    "%"
)

print()


# ==========================================================
# 20. SAVE MODEL
# ==========================================================

try:

    joblib.dump(
        model,
        MODEL_PATH
    )

except Exception as error:

    print("ERROR SAVING MODEL:")
    print(error)

    input("\nPress Enter to close...")
    raise SystemExit


# ==========================================================
# 21. SAVE MODEL INFORMATION
# ==========================================================

model_info = {

    "target_column":
        target_column,

    "features":
        X.columns.tolist(),

    "numeric_features":
        numeric_features,

    "categorical_features":
        categorical_features,

    "career_classes":
        sorted(
            y.unique().tolist()
        ),

    "accuracy":
        float(accuracy)
}


try:

    joblib.dump(
        model_info,
        INFO_PATH
    )

except Exception as error:

    print("ERROR SAVING MODEL INFO:")
    print(error)

    input("\nPress Enter to close...")
    raise SystemExit


# ==========================================================
# 22. FINAL
# ==========================================================

print("=" * 60)
print("       TRAINING COMPLETED SUCCESSFULLY")
print("=" * 60)

print()

print("Model:")
print(MODEL_PATH)

print()

print("Model information:")
print(INFO_PATH)

print()

print(
    "Accuracy:",
    round(
        accuracy * 100,
        2
    ),
    "%"
)

print()

print("Career classes:")

for career in sorted(
    y.unique()
):

    print(
        " -",
        career
    )

print()

print("=" * 60)
print("       CAREERCOMPASS AI READY")
print("=" * 60)

print()

input(
    "Press Enter to close..."
)