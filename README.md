CPSC 322 - Data Science Algorithms

This project uses nutritional and ingredient information to classify 1,000 candy products into four categories: Caramel, Chewing Gum, Chocolate, and Gummy.

We compare the performance of KNN, Naive Bayes, Decision Tree, and Random Forest classifiers.

Repository Structure

- `cleaning/` - Dataset and data cleaning scripts
- `mysklearn/` - Classifier implementations and utility functions
- `results/` - Classification results
- `project.ipynb` - Technical report and analysis

Running the Project

If the cleaned dataset is already provided, open `project.ipynb` and run all cells.

To recreate the dataset from scratch, run the following commands:

cd cleaning
python get_candy_data.py
python candy_data_cleaning.py

Data Source

[Open Food Facts](https://huggingface.co/datasets/openfoodfacts/product-database)