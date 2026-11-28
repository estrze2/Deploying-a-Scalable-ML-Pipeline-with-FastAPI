import numpy as np
from sklearn.preprocessing import LabelBinarizer, OneHotEncoder


def process_data(
    X,
    categorical_features=[],
    label=None,
    training=True,
    encoder=None,
    lb=None
):
    """Process the data used in the machine learning pipeline.

    Processes the data using one-hot encoding for categorical features
    and a label binarizer for the labels. This can be used in either
    training or inference/validation.

    Note: Depending on the type of model used, you may want to add
    functionality that scales the continuous data.

    Inputs
    ------
    X : pd.DataFrame
        Dataframe containing the features and label.
    categorical_features : list[str]
        List containing the names of categorical features.
    label : str
        Name of the label column in X. If None, an empty array
        will be returned for y.
    training : bool
        Indicates whether training or inference/validation mode is used.
    encoder : sklearn.preprocessing.OneHotEncoder
        Trained OneHotEncoder, only used if training=False.
    lb : sklearn.preprocessing.LabelBinarizer
        Trained LabelBinarizer, only used if training=False.

    Returns
    -------
    X : np.array
        Processed data.
    y : np.array
        Processed labels if a label is provided, otherwise an empty array.
    encoder : sklearn.preprocessing.OneHotEncoder
        Trained OneHotEncoder if training is True, otherwise returns
        the encoder passed in.
    lb : sklearn.preprocessing.LabelBinarizer
        Trained LabelBinarizer if training is True, otherwise returns
        the binarizer passed in.
    """

    if label is not None:
        y = X[label]
        X = X.drop([label], axis=1)
    else:
        y = np.array([])

    X_categorical = X[categorical_features].values
    X_continuous = X.drop(*[categorical_features], axis=1)

    if training is True:
        encoder = OneHotEncoder(
            sparse_output=False,
            handle_unknown="ignore"
        )
        lb = LabelBinarizer()
        X_categorical = encoder.fit_transform(X_categorical)
        y = lb.fit_transform(y.values).ravel()
    else:
        X_categorical = encoder.transform(X_categorical)
        try:
            y = lb.transform(y.values).ravel()
        except AttributeError:
            pass

    X = np.concatenate([X_continuous, X_categorical], axis=1)
    return X, y, encoder, lb


def apply_label(inference):
    """Convert the binary inference label into a string output."""
    if inference[0] == 1:
        return ">50K"
    elif inference[0] == 0:
        return "<=50K"
