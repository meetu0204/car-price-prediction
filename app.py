from flask import Flask, request, render_template
import pickle
import pandas as pd
import json

app = Flask(__name__)

MODEL_PATH = 'random_forest_model.pkl'
COLUMNS_PATH = 'model_columns.pkl'
DATA_PATH = 'CarPrice_DataSet.csv'

with open(MODEL_PATH, 'rb') as f:
    model = pickle.load(f)

with open(COLUMNS_PATH, 'rb') as f:
    model_columns = pickle.load(f)

raw_df = pd.read_csv(DATA_PATH)
raw_df = raw_df.drop_duplicates(subset=['CarName'])
raw_df['company'] = raw_df['CarName'].apply(lambda x: x.split()[0] if isinstance(x, str) and x.strip() else '')
raw_df['model_name'] = raw_df['CarName'].apply(lambda x: ' '.join(x.split()[1:]) if isinstance(x, str) and len(x.split()) > 1 else '')
company_model_map = {}
for _, row in raw_df.iterrows():
    company = row['company']
    model_name = row['model_name']
    company_model_map.setdefault(company, []).append(model_name)
company_model_map = {k: sorted(set(v)) for k, v in company_model_map.items()}
companies = sorted(company_model_map.keys())
company_model_map_json = json.dumps(company_model_map)

@app.route('/')
def index():
    return render_template('index.html', companies=companies, company_model_map=company_model_map_json, form={}, prediction=None)

@app.route('/predict', methods=['POST'])
def predict():
    form_data = request.form.to_dict()
    input_data = {col: 0 for col in model_columns}

    numeric_fields = [
        'symboling', 'wheelbase', 'carlength', 'carwidth', 'carheight',
        'curbweight', 'enginesize', 'boreratio', 'stroke',
        'compressionratio', 'horsepower', 'peakrpm', 'citympg', 'highwaympg'
    ]

    for field in numeric_fields:
        if field in form_data:
            try:
                input_data[field] = float(form_data[field])
            except ValueError:
                input_data[field] = 0.0

    categorical_fields = {
        'fueltype': ['fueltype_diesel', 'fueltype_gas'],
        'aspiration': ['aspiration_std', 'aspiration_turbo'],
        'doornumber': ['doornumber_four', 'doornumber_two'],
        'carbody': ['carbody_convertible', 'carbody_hardtop', 'carbody_hatchback', 'carbody_sedan', 'carbody_wagon'],
        'drivewheel': ['drivewheel_4wd', 'drivewheel_fwd', 'drivewheel_rwd'],
        'enginelocation': ['enginelocation_front', 'enginelocation_rear'],
        'enginetype': ['enginetype_dohc', 'enginetype_l', 'enginetype_ohc', 'enginetype_ohcf', 'enginetype_ohcv', 'enginetype_rotor', 'enginetype_dohcv'],
        'cylindernumber': ['cylindernumber_eight', 'cylindernumber_five', 'cylindernumber_four', 'cylindernumber_six', 'cylindernumber_three', 'cylindernumber_twelve', 'cylindernumber_two'],
        'fuelsystem': ['fuelsystem_1bbl', 'fuelsystem_2bbl', 'fuelsystem_4bbl', 'fuelsystem_idi', 'fuelsystem_mfi', 'fuelsystem_mpfi', 'fuelsystem_spdi', 'fuelsystem_spfi']
    }

    for field, cols in categorical_fields.items():
        value = form_data.get(field, '')
        for col in cols:
            input_data[col] = 1.0 if value and col.endswith(value) else 0.0

    input_df = pd.DataFrame([input_data], columns=model_columns)
    prediction = model.predict(input_df)[0]

    return render_template('index.html', prediction=round(prediction, 2), form=form_data, companies=companies, company_model_map=company_model_map_json)

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
