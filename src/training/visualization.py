import matplotlib.pyplot as plt
import seaborn as sns

def plot_class_distribution(df):

    plt.figure(figsize=(10,5))
    df["label"].value_counts().plot(kind="bar")
    plt.title("Class Distribution")
    plt.xlabel("Class")
    plt.ylabel("Count")
    plt.show()


def plot_feature_example(df):

    plt.figure()
    sns.histplot(df.iloc[:, 0], kde=True)
    plt.title("Feature Distribution Example")
    plt.show()