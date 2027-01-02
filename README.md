# 🏡 Bengaluru EstateIQ – House Price Prediction

Bengaluru EstateIQ is a Machine Learning-powered web application designed to estimate residential property prices across different localities in Bengaluru.
The application helps users explore property prices based on location and property features, making real estate price estimation easier and more accessible.

## ✨ Features

- **Locality-Based Prediction:** Select a Bengaluru locality to estimate property prices.
- **BHK Selection:** Choose the number of bedrooms.
- **Area Input:** Enter the property area in square feet.
- **Property Details:** Include bathrooms and other property characteristics supported by the model.
- **Price Estimation:** Generate estimated property prices using a trained Machine Learning model.
- **Locality Analytics:** Explore price trends across Bengaluru localities.
- **Price Comparison:** Compare property prices across locations.
- **Interactive Visualisations:** Explore housing market insights and property listings.

## 🛠️ Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Streamlit
- Joblib
- Matplotlib
- Plotly
- Hugging Face Hub

## 📂 Project Structure

```text
Bengaluru-EstateIQ/
│
├── app.py
├── bengaluru_cleaned_data.csv
├── requirements.txt
├── README.md
└── .gitignore
```

**Note:** The trained model file (`bengaluru_house_price_model.pkl`) is hosted separately on Hugging Face to avoid GitHub file-size limitations.

## ⚙️ Installation and Setup

1. Clone the repository:

```bash
git clone https://github.com/namrathaBuilds/Bengaluru-EstateIQ.git
```

2. Navigate to the project folder:

```bash
cd Bengaluru-EstateIQ
```

3. Install dependencies:

```bash
pip install -r requirements.txt
```

4. Run the application:

```bash
streamlit run app.py
```

## 🤖 Machine Learning

The project uses a trained Machine Learning model to estimate residential property prices based on property characteristics and locality information.

- The model is trained using a cleaned Bengaluru housing dataset.
- The trained model is hosted on Hugging Face.
- The application downloads the model using Hugging Face Hub when required.
- Predictions are generated using the selected property details.

## 🎯 Project Objective

To develop an accessible and interactive house price prediction system that helps users understand property price variations across Bengaluru localities.

## 👩‍💻 Developed By

**PVV Namratha**  
B.Tech – Computer Science and Engineering (AI)

*Bengaluru EstateIQ – Making property price estimation smarter with Machine Learning.*

## ⚠️ Disclaimer

Bengaluru EstateIQ provides property price estimates based on available housing data and trained Machine Learning models. The project is continuously evolving, with scope for future improvements in prediction accuracy, dataset coverage, features and real-world applicability. Actual property prices may vary depending on market conditions and other factors.
