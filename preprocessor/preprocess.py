import re
import pandas as pd


class TextPreprocessor:
    """
    Handles loading and preprocessing of the spam dataset.
    """

    def __init__(self):
        pass

    @staticmethod
    def clean_text(text: str) -> str:
        """
        Clean text by removing URLs, punctuation, digits and extra spaces.
        """

        text = text.lower()

        text = re.sub(r"http\S+", "", text)

        text = re.sub(r"www\S+", "", text)

        text = re.sub(r"[^a-zA-Z\s]", " ", text)

        text = re.sub(r"\s+", " ", text)

        return text.strip()

    def load_dataset(self, file_path: str) -> pd.DataFrame:
        """
        Load spam dataset.
        """

        df = pd.read_csv(file_path, encoding="latin-1")

        # Keep only first two columns
        df = df.iloc[:, :2]

        df.columns = ["label", "message"]

        df["label"] = df["label"].map(
            {
                "ham": 0,
                "spam": 1,
            }
        )

        df.dropna(inplace=True)

        df.drop_duplicates(inplace=True)

        df["clean_message"] = df["message"].apply(
            self.clean_text
        )

        return df