import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, MinMaxScaler


class DataProcessor:
    def __init__(self, df_path, delimiter=";", verbose=False, random_seed=42):
        self.df = pd.read_csv(df_path, delimiter=delimiter)
        self.original_df = self.df.copy()
        self.random_seed = random_seed
        self.verbose = verbose

        print(
            f"Successfully loaded data with {self.df.shape[0]} rows and {self.df.shape[1]} columns."
        )
        if self.verbose:
            print("Column names:")
            print(self.df.columns.tolist())
            print(self.df.info())

        self.numeric_columns = self.df.select_dtypes(
            include=[np.number]
        ).columns.tolist()

        self.categorical_columns = self.df.select_dtypes(
            include=["object"]
        ).columns.tolist()

        self.binary_columns = ["default", "housing", "loan", "subscribed"]

        self.one_hot_columns = [
            col for col in self.categorical_columns if col not in self.binary_columns
        ]

        self.rules = {
            "age": {"lower_bound": 18, "upper_bound": 100},
            "pdays": {"lower_bound": 0, "upper_bound": 999},
            "previous": {"lower_bound": 0, "upper_bound": 100},
            # We leave duration as is, because we will remove the whole column
            # 'duration': {'lower_bound': 0, 'upper_bound': None}
        }

        self.std_scaler = None
        self.mm_scaler = None

    def head(self, n=5):
        return self.df.head(n)

    def describe(self):
        return self.df.describe()

    def __len__(self):
        return len(self.df)

    def len_numeric(self):
        return len(self.numeric_columns)

    def len_categorical(self):
        return len(self.categorical_columns)

    def get_IQR_bounds(self, column):
        Q1 = self.df[column].quantile(0.25)
        Q3 = self.df[column].quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR
        return lower_bound, upper_bound

    def analyze_outliers(self):
        numeric_cols = self.numeric_columns
        outlier_summary = {}

        for col in numeric_cols:
            lower_bound, upper_bound = self.get_IQR_bounds(col)
            outliers = self.df[
                (self.df[col] < lower_bound) | (self.df[col] > upper_bound)
            ]

            outlier_summary[col] = {
                "outliers": outliers,
                "num_outliers": len(outliers),
                "percentage_outliers": len(outliers) / len(self.df) * 100,
                "lower_bound": lower_bound,
                "upper_bound": upper_bound,
                "min_value": self.df[col].min(),
                "max_value": self.df[col].max(),
                "mean_value": self.df[col].mean(),
                "median_value": self.df[col].median(),
            }

        return pd.DataFrame(outlier_summary).T

    def box_plot(self, column, outlier_analysis_col=None):
        if column not in self.numeric_columns:
            raise ValueError(f"Column '{column}' is not numeric.")

        plt.figure(figsize=(10, 3))
        self.df.boxplot(column=column, vert=False)
        if outlier_analysis_col is not None:
            plt.title(
                f"{column} (Outliers: {outlier_analysis_col['num_outliers']}, {outlier_analysis_col['percentage_outliers']:.2f}%)"
            )
        else:
            plt.title(f"{column}")
        plt.show()

    def remove_unrealistic_values(self, rules=None):
        if rules is None:
            rules = self.rules

        df_realistic = self.df.copy()
        removed_count = 0

        for column, bounds in rules.items():
            if column in df_realistic.columns:
                initial_len = len(df_realistic)
                if bounds.get("lower_bound") is not None:
                    df_realistic = df_realistic[
                        df_realistic[column] >= bounds["lower_bound"]
                    ]
                if bounds.get("upper_bound") is not None:
                    df_realistic = df_realistic[
                        df_realistic[column] <= bounds["upper_bound"]
                    ]
                removed_count += initial_len - len(df_realistic)

        if self.verbose:
            print(f"Removed {removed_count} rows with unrealistic values.")
        self.df = df_realistic
        return self

    def remove_outliers(self, columns=["age", "duration", "campaign", "previous"], method="remove"):
        columns = [col for col in columns if col in self.df.columns]

        if method == "remove":
            clean_df = self.df.copy()
            for column in columns:
                lower_bound, upper_bound = self.get_IQR_bounds(column)
                clean_df = clean_df[
                    (clean_df[column] >= lower_bound)
                    & (clean_df[column] <= upper_bound)
                ]
            removed_count = len(self.df) - len(clean_df)
            if self.verbose:
                print(f"Removed {removed_count} rows with outliers in {len(columns)} columns.")
            self.df = clean_df

        elif method == "clip":
            clipped_df = self.df.copy()
            for column in columns:
                lower_bound, upper_bound = self.get_IQR_bounds(column)
                clipped_df[column] = clipped_df[column].clip(
                    lower=lower_bound, upper=upper_bound
                )
            if self.verbose:
                print(f"Clipped outliers in {len(columns)} columns.")
            self.df = clipped_df

        return self

    def count_missing_values(self):
        missing_value_rows = self.df.isnull().any(axis=1).sum()
        percentage_missing = (missing_value_rows / len(self.df)) * 100
        missing_percentage_per_column = self.df.isnull().mean() * 100

        if self.verbose:
            print(
                f"Rows with missing values: {missing_value_rows} ({percentage_missing:.2f}%)"
            )
            print("Percentage of missing values per column:")
            print(missing_percentage_per_column[missing_percentage_per_column > 0].round(2))

        return missing_value_rows, percentage_missing

    def handle_missing_values(
        self, strategy="drop_rows", threshold=10.0, columns_to_drop=["euribor3m"]
    ):
        for col in columns_to_drop:
            if col in self.df.columns:
                missing_pct = (self.df[col].isnull().sum() / len(self.df)) * 100
                if missing_pct > threshold:
                    if self.verbose:
                        print(
                            f"Dropping column '{col}' ({missing_pct:.2f}% missing values)"
                        )
                    self.df = self.df.drop(columns=[col])
                    if col in self.numeric_columns:
                        self.numeric_columns.remove(col)
                    if col in self.categorical_columns:
                        self.categorical_columns.remove(col)

        if strategy == "drop_rows":
            initial_len = len(self.df)
            self.df = self.df.dropna()
            removed_count = initial_len - len(self.df)
            if self.verbose:
                print(f"Dropped {removed_count} rows with missing values.")

        return self

    def encode_categorical_binary(
        self,
        columns=None,
        positive_label="yes",
        negative_label="no",
        unknown_label="unknown",
    ):
        if columns is None:
            columns = self.binary_columns

        mapping = {positive_label: 1, negative_label: 0, unknown_label: -1}

        for col in columns:
            if col in self.df.columns:
                unknown_count = (self.df[col] == unknown_label).sum()
                if self.verbose:
                    print(
                        f"Column '{col}' has {unknown_count} '{unknown_label}' values ({(unknown_count / len(self.df)) * 100:.2f}%)"
                    )

                self.df[col] = self.df[col].map(mapping)

        return self

    def encode_categorical_one_hot(self, columns=None):
        if columns is None:
            columns = self.one_hot_columns

        columns = [col for col in columns if col in self.df.columns]

        if columns:
            if self.verbose:
                print(f"One-hot encoding columns: {columns}")
            self.df = pd.get_dummies(self.df, columns=columns)

        return self

    def remove_column(self, column):
        if column in self.df.columns:
            self.df = self.df.drop(columns=[column])
            if self.verbose:
                print(f"Removed column '{column}'")
            if column in self.numeric_columns:
                self.numeric_columns.remove(column)
            if column in self.categorical_columns:
                self.categorical_columns.remove(column)
        return self

    def remove_unknown_values(self, unknown_label="unknown", columns=None):
        if columns is None:
            columns = self.categorical_columns

        initial_len = len(self.df)

        for col in columns:
            if col in self.df.columns:
                unknown_count = (self.df[col] == unknown_label).sum()
                if unknown_count > 0:
                    if self.verbose:
                        print(f"Column '{col}' has {unknown_count} '{unknown_label}' values ({(unknown_count / len(self.df)) * 100:.2f}%)")
                    self.df = self.df[self.df[col] != unknown_label]

        removed_count = initial_len - len(self.df)
        if self.verbose:
            print(f"Removed {removed_count} rows with '{unknown_label}' values.")

        return self

    def handle_pdays_999(self, replacement_value="median", new_column_name="contacted_before"):
        count_999 = (self.df["pdays"] == 999).sum()
        total_rows = len(self.df)
        percentage_999 = (count_999 / total_rows) * 100

        if self.verbose:
            print(f"Found {count_999} rows with pdays=999 ({percentage_999:.2f}%)")

        self.df[new_column_name] = (self.df["pdays"] != 999).astype(int)
        if self.verbose:
            print(f"Created binary column '{new_column_name}' (1=contacted before, 0=not contacted)")

        if replacement_value == "median":
            median_value = self.df[self.df["pdays"] != 999]["pdays"].median()
            self.df.loc[self.df["pdays"] == 999, "pdays"] = median_value
            if self.verbose:
                print(f"Replaced 999 values in 'pdays' with median: {median_value}")
        elif replacement_value == "mean":
            mean_value = self.df[self.df["pdays"] != 999]["pdays"].mean()
            self.df.loc[self.df["pdays"] == 999, "pdays"] = mean_value
            if self.verbose:
                print(f"Replaced 999 values in 'pdays' with mean: {mean_value:.2f}")
        elif isinstance(replacement_value, int):
            self.df.loc[self.df["pdays"] == 999, "pdays"] = replacement_value
            if self.verbose:
                print(f"Replaced 999 values in 'pdays' with: {replacement_value}")
        else:
            if self.verbose:
                print(f"Unknown replacement_value: {replacement_value}. Keeping 999 values unchanged.")

        if new_column_name not in self.numeric_columns:
            self.numeric_columns.append(new_column_name)

        return self

    def split_features_target(self, target_column="subscribed", exclude_columns=None):
        if exclude_columns is None:
            exclude_columns = []

        exclude_columns = exclude_columns + [target_column]
        X = self.df.drop(columns=exclude_columns)
        y = self.df[target_column]

        return X, y

    def train_val_test_split(
        self, X, y, test_size=0.1, val_size=0.1, random_state=None, stratify=True
    ):
        if random_state is None:
            random_state = self.random_seed
        stratify_param = y if stratify else None

        test_temp_size = test_size + val_size

        X_train, X_temp, y_train, y_temp = train_test_split(
            X,
            y,
            test_size=test_temp_size,
            random_state=random_state,
            stratify=stratify_param,
        )

        if val_size > 0:
            test_val_split = val_size / test_temp_size if test_temp_size > 0 else 0
            stratify_temp = y_temp if stratify else None
            X_val, X_test, y_val, y_test = train_test_split(
                X_temp,
                y_temp,
                test_size=test_val_split,
                random_state=random_state,
                stratify=stratify_temp,
            )

        else:
            X_val, y_val = None, None
            X_test, y_test = X_temp, y_temp

        if self.verbose:
            print(f"Train: {len(X_train)} ({len(X_train)/len(X)*100:.1f}%)")
            print(f"Val: {len(X_val) if X_val is not None else 0} ({(len(X_val)/len(X)*100 if X_val is not None else 0):.1f}%")
            print(f"Test: {len(X_test)} ({len(X_test)/len(X)*100:.1f}%)")

        return X_train, X_val, X_test, y_train, y_val, y_test

    def scale_features(
        self, X_train, X_val=None, X_test=None, method="standard", numeric_cols=None
    ):
        if numeric_cols is None:
            existing_numeric = [
                col for col in self.numeric_columns if col in X_train.columns
            ]
        else:
            existing_numeric = [col for col in numeric_cols if col in X_train.columns]

        X_train_scaled = X_train.copy()
        X_val_scaled = X_val.copy() if X_val is not None else None
        X_test_scaled = X_test.copy() if X_test is not None else None

        if method == "standard":
            self.std_scaler = StandardScaler()
            X_train_scaled[existing_numeric] = self.std_scaler.fit_transform(
                X_train_scaled[existing_numeric]
            )

            if X_val is not None and len(X_val) > 0:
                X_val_scaled[existing_numeric] = self.std_scaler.transform(
                    X_val_scaled[existing_numeric]
                )
            if X_test is not None and len(X_test) > 0:
                X_test_scaled[existing_numeric] = self.std_scaler.transform(
                    X_test_scaled[existing_numeric]
                )

        elif method == "minmax":
            self.mm_scaler = MinMaxScaler()
            X_train_scaled[existing_numeric] = self.mm_scaler.fit_transform(
                X_train_scaled[existing_numeric]
            )

            if X_val is not None and len(X_val) > 0:
                X_val_scaled[existing_numeric] = self.mm_scaler.transform(
                    X_val_scaled[existing_numeric]
                )
            if X_test is not None and len(X_test) > 0:
                X_test_scaled[existing_numeric] = self.mm_scaler.transform(
                    X_test_scaled[existing_numeric]
                )

        if self.verbose:
            print(f"Scaled {len(existing_numeric)} numeric columns using {method} scaling")

        return X_train_scaled, X_val_scaled, X_test_scaled

    def reset_dataframe(self):
        self.df = self.original_df.copy()
        if self.verbose:
            print("Dataframe has been reset to original state.")
        return self

    def create_dataset_variant(
        self,
        remove_unrealistic=True,
        outlier_method=None,  # None, 'remove', or 'clip'
        outlier_columns=["age", "duration", "campaign", "pdays", "previous"],
        handle_missing=True,
        remove_unknown=False,
        handle_pdays=False,
        pdays_replacement="median",
        encode_binary=True,
        encode_one_hot=True,
        remove_duration=True,
        rules=None,
        drop_additional_columns=[]
    ):
        self.reset_dataframe()

        if self.verbose:
            print(f"Creating dataset variant with following configuration:")
            print(f"- Remove unrealistic values: {remove_unrealistic}")
            print(f"- Outlier handling: {outlier_method}")
            print(f"- Handle missing values: {handle_missing}")
            print(f"- Remove unknown values: {remove_unknown}")
            print(f"- Handle pdays 999 values: {handle_pdays}")
            if handle_pdays:
                print(f"- Pdays replacement method: {pdays_replacement}")
            print(f"- Binary encoding: {encode_binary}")
            print(f"- One-hot encoding: {encode_one_hot}")
            print(f"- Remove duration: {remove_duration}")
            print()

        if remove_unrealistic:
            self.remove_unrealistic_values(rules=rules)

        if outlier_method:
            self.remove_outliers(method=outlier_method, columns=outlier_columns)

        if handle_missing:
            self.handle_missing_values()

        if remove_unknown:
            self.remove_unknown_values()

        if handle_pdays:
            self.handle_pdays_999(replacement_value=pdays_replacement)

        if encode_binary:
            self.encode_categorical_binary()

        if encode_one_hot:
            self.encode_categorical_one_hot()

        if remove_duration:
            self.remove_column("duration")

        for col in drop_additional_columns:
            self.remove_column(col)


        if self.verbose:
            print(f"Final dataset shape: {self.df.shape}")
            print()

        return self.df.copy()

    def get_processed_data_splits(
        self,
        remove_unrealistic=True,
        outlier_method="clip",
        outlier_columns=["age", "duration", "campaign", "previous"],
        handle_missing=True,
        remove_unknown=False,
        handle_pdays=False,
        pdays_replacement="median",
        encode_binary=True,
        encode_one_hot=True,
        remove_duration=True,
        target_column="subscribed",
        scale_method="standard",
        rules=None,
        drop_additional_columns=[],
        val_size=0.1,
        test_size=0.1
    ):

        processed_df = self.create_dataset_variant(
            remove_unrealistic=remove_unrealistic,
            outlier_method=outlier_method,
            outlier_columns=outlier_columns,
            handle_missing=handle_missing,
            remove_unknown=remove_unknown,
            handle_pdays=handle_pdays,
            pdays_replacement=pdays_replacement,
            encode_binary=encode_binary,
            encode_one_hot=encode_one_hot,
            remove_duration=remove_duration,
            rules=rules,
            drop_additional_columns=drop_additional_columns
        )

        X, y = self.split_features_target(target_column=target_column)

        X_train, X_val, X_test, y_train, y_val, y_test = self.train_val_test_split(X, y, val_size=val_size, test_size=test_size)

        X_train_scaled, X_val_scaled, X_test_scaled = self.scale_features(
            X_train, X_val, X_test, method=scale_method
        )

        return {
            "X_train": X_train_scaled,
            "X_val": X_val_scaled,
            "X_test": X_test_scaled,
            "y_train": y_train,
            "y_val": y_val,
            "y_test": y_test,
            "feature_names": X_train.columns.tolist(),
        }
