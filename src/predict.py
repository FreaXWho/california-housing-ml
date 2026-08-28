import joblib
import pandas as pd

def predict_single_house(data_dict):
    model_path = 'models/california_rf_pipeline.joblib'
    pipeline = joblib.load(model_path)
    df = pd.DataFrame([data_dict])
    df['bedroom_ratio'] = df['AveBedrms'] / df['AveRooms']
    df['rooms_per_occupant'] = df['AveRooms'] / df['AveOccup']
    return pipeline.predict(df)[0] * 100000

if __name__ == '__main__':
    sample = {
        'MedInc': 8.3252, 'HouseAge': 41.0, 'AveRooms': 6.984127,
        'AveBedrms': 1.023810, 'Population': 322.0, 'AveOccup': 2.555556,
        'Latitude': 37.88, 'Longitude': -122.23
    }
    print(f'\nTahmini Konut Değeri: ${predict_single_house(sample):,.2f}\n')