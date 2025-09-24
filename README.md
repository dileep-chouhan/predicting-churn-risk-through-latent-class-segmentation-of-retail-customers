# Predicting Churn Risk through Latent Class Segmentation of Retail Customers

## Overview

This project analyzes retail customer data to identify segments with a high risk of churn.  Using latent class segmentation, we model customer purchasing behavior and demographics to uncover distinct groups with varying propensity to churn. This allows for the development of targeted retention strategies focused on high-risk segments. The analysis involves data preprocessing, model training, and visualization of key findings.

## Technologies Used

* Python 3.x
* Pandas
* NumPy
* Scikit-learn
* Matplotlib
* Seaborn

## How to Run

1. **Install Dependencies:**  Navigate to the project directory in your terminal and install the required Python libraries using pip:

   ```bash
   pip install -r requirements.txt
   ```

2. **Run the Script:** Execute the main script using:

   ```bash
   python main.py
   ```

## Example Output

The script will print key analysis results to the console, including details about the identified latent classes, their characteristics (e.g., average purchase frequency, customer demographics), and their predicted churn probabilities.  Additionally, the script generates several visualization files (e.g., plots showing the distribution of key features across different segments, churn probability by segment) in the `output` directory.  These visualizations aid in understanding the identified customer segments and their churn risk.  Examples include: `output/segment_characteristics.png`, `output/churn_probability_by_segment.png`.