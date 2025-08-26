

# Fraud Detection Web Application

A modern web interface for the AI-powered fraud detection system using machine learning. This application provides a user-friendly interface to input transaction data and receive real-time fraud predictions.

## Features

- **Modern Web Interface**: Clean, responsive design with intuitive form inputs
- **Real-time Predictions**: Instant fraud detection results with probability scores
- **Machine Learning Model**: Uses Random Forest Classifier trained on transaction data
- **Input Validation**: Comprehensive form validation and error handling
- **Responsive Design**: Works seamlessly on desktop and mobile devices
- **Sample Data**: Built-in sample data for testing the system

## Dataset

- The dataset used to train this model was sourced from Kaggle (Credit Card/Financial Fraud Transactions dataset). The raw dataset is NOT included in this repository to keep the repo lightweight and respect data distribution practices.
- Please download the dataset directly from Kaggle and place it in the project root as `AIML Dataset.csv`.

## Screenshots

The application features:
- Beautiful gradient background with modern card-based design
- Intuitive form inputs with helpful tooltips
- Real-time results display with visual probability bars
- Responsive layout that adapts to different screen sizes

## Prerequisites

- Python 3.8 or higher
- The `AIML Dataset.csv` file in the project directory (downloaded from Kaggle)

## Installation

1. **Clone or download the project files** to your local machine

2. **Install Python dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Ensure your dataset is available**:
   - Download from Kaggle and save as `AIML Dataset.csv` in the project root
   - The application will automatically train a new model if none exists

## Usage

1. **Start the application**:
   ```bash
   python app.py
   ```

2. **Open your web browser** and navigate to:
   ```
   http://localhost:5000
   ```

3. **Fill in the transaction details**:
   - Transaction Step (1-744)
   - Transaction Type (PAYMENT, TRANSFER, CASH_OUT, CASH_IN, DEBIT)
   - Transaction Amount
   - Sender's old and new balances
   - Recipient's old and new balances
   - Fraud flag indicator

4. **Click "Detect Fraud"** to get instant results

5. **View the results**:
   - Fraud/Legitimate prediction
   - Probability scores for both outcomes
   - Visual probability bars
   - Model confidence level

## Input Fields Explained

- **Transaction Step**: Time step of the transaction (1-744)
- **Transaction Type**: Type of financial transaction
- **Amount**: Money amount involved in the transaction
- **Sender Balances**: Origin account balance before and after
- **Recipient Balances**: Destination account balance before and after
- **Fraud Flag**: Whether the transaction was flagged by the system

## Model Information

- **Algorithm**: Random Forest Classifier
- **Features**: 8 numerical and categorical features
- **Training**: Uses imbalanced data handling with RandomUnderSampler
- **Performance**: High accuracy with balanced precision/recall

## API Endpoints

- `GET /`: Main web interface
- `POST /predict`: Fraud prediction API
- `GET /health`: Health check endpoint

## Testing

Use the "Fill Sample Data" button (bottom-right corner) to populate the form with sample transaction data for testing purposes.

## Troubleshooting

1. **Model Training Issues**:
   - Ensure `AIML Dataset.csv` is present and accessible (downloaded from Kaggle)
   - Check that the dataset has the expected column structure

2. **Port Conflicts**:
   - If port 5000 is busy, modify the port in `app.py`
   - Change `app.run(port=5000)` to your preferred port

3. **Dependency Issues**:
   - Update pip: `python -m pip install --upgrade pip`
   - Install dependencies individually if needed

## File Structure

```
fraud-detection/
├── app.py                 # Flask application
├── templates/
│   └── index.html        # Web interface template
├── requirements.txt       # Python dependencies
├── README.md             # This file
├── fraud_detection.ipynb # Original Jupyter notebook
└── AIML Dataset.csv      # Training dataset (not included in repo)
```

## Technical Details

- **Backend**: Flask web framework
- **Frontend**: HTML5, CSS3, JavaScript (ES6+)
- **ML Framework**: scikit-learn
- **Data Processing**: pandas, numpy
- **Styling**: Custom CSS with Font Awesome icons

## Contributing

Feel free to submit issues, feature requests, or pull requests to improve the application.

## License

This project is open source and available under the MIT License.

## Support

For technical support or questions, please check the troubleshooting section or create an issue in the project repository.
=======
# Fraud-Transaction-Detection

=======
# Fraud-Transaction-Detection

